//! V2b: timeline semaphores and frames in flight.
//!
//! The D3D12 host waits on `ID3D12Fence` values per frame; [`Frames`] is the
//! Vulkan equivalent: N command pools, one timeline semaphore, and a value per
//! submission. Waiting for a value before resetting a slot's pool is the only
//! synchronization the frame loop needs.

use anyhow::Result;
use ash::vk;

/// A bare timeline semaphore whose counter starts at `initial`.
///
/// [`Timeline`] wraps one for the frame ring; `VkHost` fences use them
/// directly, because a caller owns a fence's value sequence.
pub fn timeline_semaphore(
    device: &ash::Device,
    initial: u64,
) -> std::result::Result<vk::Semaphore, vk::Result> {
    let mut info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(initial);
    unsafe {
        device.create_semaphore(
            &vk::SemaphoreCreateInfo::default().push_next(&mut info),
            None,
        )
    }
}

/// A timeline semaphore plus the last value it was signalled with.
pub struct Timeline {
    semaphore: vk::Semaphore,
    value: u64,
}

impl Timeline {
    pub fn new(device: &ash::Device) -> Result<Self> {
        let semaphore = timeline_semaphore(device, 0)?;
        Ok(Self {
            semaphore,
            value: 0,
        })
    }

    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// Last value handed to a submission.
    pub fn value(&self) -> u64 {
        self.value
    }

    /// Value the next submission will signal. Not committed until that
    /// submission succeeds.
    pub fn next(&self) -> u64 {
        self.value + 1
    }

    /// Record a value whose submission succeeded.
    pub fn commit(&mut self, value: u64) {
        debug_assert_eq!(value, self.value + 1, "timeline values must be contiguous");
        self.value = value;
    }

    /// Block until `value` completes.
    pub fn wait(&self, device: &ash::Device, value: u64) -> Result<()> {
        if value > self.value {
            anyhow::bail!(
                "wait for timeline value {value}, last signalled is {}",
                self.value
            );
        }
        let semaphores = [self.semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe { device.wait_semaphores(&info, u64::MAX)? };
        Ok(())
    }

    /// Value the GPU has completed, without blocking.
    pub fn completed(&self, device: &ash::Device) -> Result<u64> {
        Ok(unsafe { device.get_semaphore_counter_value(self.semaphore)? })
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe { device.destroy_semaphore(self.semaphore, None) };
    }
}

/// One slot: a command pool, the command buffer allocated from it, and the
/// timeline value of its last submission (0 before the first).
pub struct Frame {
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    pub value: u64,
}

/// A ring of [`Frame`]s recording into one timeline semaphore.
pub struct Frames {
    timeline: Timeline,
    frames: Vec<Frame>,
    next: usize,
}

impl Frames {
    pub fn new(device: &ash::Device, family: u32, count: usize) -> Result<Self> {
        let count = count.max(1);
        // Create the timeline first: a failure after the pools exist would
        // leak them, since `Frame` has no destructor.
        let timeline = Timeline::new(device)?;
        let mut frames: Vec<Frame> = Vec::with_capacity(count);
        for _ in 0..count {
            let pool = match unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            } {
                Ok(pool) => pool,
                Err(error) => {
                    for frame in &frames {
                        unsafe { device.destroy_command_pool(frame.pool, None) };
                    }
                    timeline.destroy(device);
                    return Err(error.into());
                }
            };
            let buffers = match unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            } {
                Ok(buffers) => buffers,
                Err(error) => {
                    unsafe { device.destroy_command_pool(pool, None) };
                    for frame in &frames {
                        unsafe { device.destroy_command_pool(frame.pool, None) };
                    }
                    timeline.destroy(device);
                    return Err(error.into());
                }
            };
            frames.push(Frame {
                pool,
                cmd: buffers[0],
                value: 0,
            });
        }
        Ok(Self {
            timeline,
            frames,
            next: 0,
        })
    }

    pub fn timeline(&self) -> &Timeline {
        &self.timeline
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Value this slot last submitted, waiting for it if it is still in flight,
    /// then reset the pool and start recording.
    pub fn begin(&mut self, device: &ash::Device) -> Result<&Frame> {
        let index = self.next;
        let pending = self.frames[index].value;
        if pending > 0 {
            self.timeline.wait(device, pending)?;
        }
        let frame = &mut self.frames[index];
        unsafe {
            device.reset_command_pool(frame.pool, vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                frame.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(frame)
    }

    /// End the slot's command buffer and submit it with `waits` and `signals`,
    /// adding the timeline signal. Returns the new timeline value.
    pub fn submit(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        waits: &[vk::SemaphoreSubmitInfo],
        signals: &[vk::SemaphoreSubmitInfo],
    ) -> Result<u64> {
        let cmd = self.frames[self.next].cmd;
        unsafe { device.end_command_buffer(cmd)? };
        self.submit_ended(device, queue, waits, signals)
    }

    /// Submit the slot's command buffer after the caller has already ended
    /// it, with `waits` and `signals` plus the timeline signal. Returns the
    /// new timeline value.
    ///
    /// When a previous submission on this timeline exists, this waits on it at
    /// `ALL_COMMANDS` so back-to-back submissions that reuse cached allocator
    /// `VkDeviceMemory` blocks remain ordered in the queue domain (avoiding
    /// `SYNC-HAZARD-*` validation errors after a host-only timeline wait).
    ///
    /// [`submit`](Self::submit) is the usual entry point; this exists for
    /// wrappers that own the recording lifetime and call
    /// `end_command_buffer` themselves.
    pub fn submit_ended(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        waits: &[vk::SemaphoreSubmitInfo],
        signals: &[vk::SemaphoreSubmitInfo],
    ) -> Result<u64> {
        let index = self.next;
        let cmd = self.frames[index].cmd;

        // The value is only committed after the submit succeeds; otherwise a
        // later wait for it would never be signalled.
        let prev = self.timeline.value();
        let value = self.timeline.next();
        let mut all_waits = waits.to_vec();
        if prev > 0
            && !all_waits
                .iter()
                .any(|w| w.semaphore == self.timeline.semaphore && w.value >= prev)
        {
            all_waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.timeline.semaphore)
                    .value(prev)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let mut all_signals = signals.to_vec();
        all_signals.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline.semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .wait_semaphore_infos(&all_waits)
            .signal_semaphore_infos(&all_signals);
        unsafe { device.queue_submit2(queue, &[submit], vk::Fence::null())? };
        self.timeline.commit(value);

        self.frames[index].value = value;
        self.next = (index + 1) % self.frames.len();
        Ok(value)
    }

    /// Wait for every submitted value, then release the pools and semaphore.
    pub fn destroy(self, device: &ash::Device) {
        let last = self.timeline.value();
        if last > 0 {
            let _ = self.timeline.wait(device, last);
        }
        let _ = unsafe { device.device_wait_idle() };
        for frame in &self.frames {
            unsafe { device.destroy_command_pool(frame.pool, None) };
        }
        self.timeline.destroy(device);
    }
}

/// Barrier record for `cmd_pipeline_barrier2`.
pub fn barrier(
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
}

/// Image layout transition for `cmd_pipeline_barrier2`.
#[allow(clippy::too_many_arguments)]
pub fn image_barrier(
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        )
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
}
