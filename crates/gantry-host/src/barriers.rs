//! V3b: D3D12 resource states to Vulkan barriers.
//!
//! A console command list writes `ResourceBarrier` records with a
//! `D3D12_RESOURCE_STATES` before and after; Vulkan wants a stage, an access
//! mask and an image layout per transition. [`Barriers`] maps states, merges
//! repeated transitions of one resource (A->B then B->C becomes A->C, as the
//! D3D12 runtime does), and records them as one
//! `vkCmdPipelineBarrier2`.
//!
//! Buffer transitions are recorded as memory barriers, which name no buffer.
//! Several buffers can share memory (placed buffers in one heap, imports of
//! one host range), and a shader reaches that memory by device address, so
//! which buffer an access belongs to is not defined. A buffer barrier would
//! order only the accesses made through the buffer it names.
//!
//! Layout tracking lives on the image. A queued transition records the
//! layout the image will be in, but the stored layout is updated only when the
//! batch is recorded, so an abandoned batch leaves it where the device is.
//!
//! V5 (#157): [`Barriers::transition_window`] is the D3D12 form `VkHost`
//! uses: a window of mips and layers whose old layout is the caller's
//! `before` state, with nothing stored on the image.

use ash::vk;
use std::sync::{Arc, Mutex};

use crate::resources::Image;

/// Mips and layers of one image, counted as a Vulkan subresource range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageWindow {
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

impl ImageWindow {
    /// Mip 0 of layer 0: all a one-level image has.
    pub const FIRST: Self = Self {
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };

    /// Whether the two windows share a subresource.
    pub fn overlaps(&self, other: &Self) -> bool {
        let meet = |a: u32, a_len: u32, b: u32, b_len: u32| {
            a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
        };
        meet(
            self.base_mip,
            self.mip_count,
            other.base_mip,
            other.mip_count,
        ) && meet(
            self.base_layer,
            self.layer_count,
            other.base_layer,
            other.layer_count,
        )
    }
}

/// The `D3D12_RESOURCE_STATES` values a command list actually uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResourceState {
    Common,
    Present,
    RenderTarget,
    DepthWrite,
    DepthRead,
    PixelShaderResource,
    NonPixelShaderResource,
    UnorderedAccess,
    CopyDest,
    CopySource,
    ResolveDest,
    ResolveSource,
    VertexAndConstantBuffer,
    IndexBuffer,
    VertexBuffer,
    IndirectArgument,
    Predication,
    StreamOut,
    /// Depth-stencil attachment sampled as a shader resource (read-only depth layout).
    DepthShaderResource,
    /// Concurrent read-only depth-stencil attachment + shader resource sampling.
    DepthReadSampled,
}

#[derive(Clone, Copy, Debug)]
struct Usage {
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
}

impl ResourceState {
    fn usage(self) -> Usage {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        match self {
            ResourceState::Common => Usage {
                stage: S::ALL_COMMANDS,
                access: A::empty(),
            },
            ResourceState::Present => Usage {
                stage: S::ALL_COMMANDS,
                access: A::empty(),
            },
            ResourceState::RenderTarget => Usage {
                stage: S::COLOR_ATTACHMENT_OUTPUT,
                access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            },
            ResourceState::DepthWrite => Usage {
                stage: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                access: A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            },
            ResourceState::DepthRead => Usage {
                stage: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                access: A::DEPTH_STENCIL_ATTACHMENT_READ,
            },
            ResourceState::DepthShaderResource => Usage {
                stage: S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                access: A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            },
            ResourceState::DepthReadSampled => Usage {
                stage: S::EARLY_FRAGMENT_TESTS
                    | S::LATE_FRAGMENT_TESTS
                    | S::COMPUTE_SHADER
                    | S::ALL_GRAPHICS,
                access: A::DEPTH_STENCIL_ATTACHMENT_READ
                    | A::SHADER_SAMPLED_READ
                    | A::SHADER_STORAGE_READ,
            },
            ResourceState::PixelShaderResource => Usage {
                stage: S::FRAGMENT_SHADER,
                access: A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            },
            ResourceState::NonPixelShaderResource => Usage {
                // ALL_GRAPHICS expands to the supported graphics stages.
                stage: S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                access: A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            },
            ResourceState::UnorderedAccess => Usage {
                stage: S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                access: A::SHADER_READ | A::SHADER_WRITE,
            },
            ResourceState::CopyDest | ResourceState::ResolveDest => Usage {
                stage: S::TRANSFER,
                access: A::TRANSFER_WRITE,
            },
            ResourceState::CopySource | ResourceState::ResolveSource => Usage {
                stage: S::TRANSFER,
                access: A::TRANSFER_READ,
            },
            ResourceState::VertexAndConstantBuffer => Usage {
                stage: S::VERTEX_ATTRIBUTE_INPUT | S::ALL_GRAPHICS | S::COMPUTE_SHADER,
                // Translated shaders read constant buffers through
                // `PhysicalStorageBuffer` addresses (`SHADER_STORAGE_READ`, RFC 0004).
                access: A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ | A::SHADER_STORAGE_READ,
            },
            ResourceState::IndexBuffer => Usage {
                stage: S::VERTEX_INPUT,
                access: A::INDEX_READ,
            },
            ResourceState::VertexBuffer => Usage {
                stage: S::VERTEX_INPUT,
                access: A::VERTEX_ATTRIBUTE_READ,
            },
            ResourceState::IndirectArgument => Usage {
                stage: S::DRAW_INDIRECT,
                access: A::INDIRECT_COMMAND_READ,
            },
            ResourceState::Predication => Usage {
                stage: S::CONDITIONAL_RENDERING_EXT,
                access: A::CONDITIONAL_RENDERING_READ_EXT,
            },
            ResourceState::StreamOut => Usage {
                stage: S::TRANSFORM_FEEDBACK_EXT,
                access: A::TRANSFORM_FEEDBACK_WRITE_EXT,
            },
        }
    }

    /// Layout the image must be in for this state.
    fn layout(self, aspect: vk::ImageAspectFlags, depth_stencil: bool) -> vk::ImageLayout {
        match self {
            ResourceState::Common | ResourceState::UnorderedAccess => vk::ImageLayout::GENERAL,
            ResourceState::Present => vk::ImageLayout::PRESENT_SRC_KHR,
            ResourceState::RenderTarget => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            ResourceState::DepthWrite => {
                if depth_stencil {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                }
            }
            ResourceState::DepthRead => {
                if depth_stencil {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                }
            }
            ResourceState::DepthShaderResource | ResourceState::DepthReadSampled => {
                if depth_stencil {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                }
            }
            ResourceState::PixelShaderResource | ResourceState::NonPixelShaderResource => {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            }
            ResourceState::CopyDest | ResourceState::ResolveDest => {
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            }
            ResourceState::CopySource | ResourceState::ResolveSource => {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            }
            // Buffer-only states; an image in one of them is treated as general.
            _ => vk::ImageLayout::GENERAL,
        }
    }
}

struct ImagePending {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    window: ImageWindow,
    /// The image's stored layout, updated when the batch is recorded; `None`
    /// when the caller states the old layout instead.
    layout: Option<Arc<Mutex<vk::ImageLayout>>>,

    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
}

struct BufferPending {
    /// Only tells the transitions of one buffer apart, to merge them.
    buffer: vk::Buffer,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
}

/// Maximum image or memory barriers formatted on the stack inside
/// [`Barriers::record`] without allocating.
const INLINE_RECORD_BARRIERS: usize = 16;

/// Whether a global memory barrier with the given scopes orders all prior
/// color and depth-stencil attachment writes before all subsequent color and
/// depth-stencil attachment reads and writes.
pub fn covers_attachment_sync(
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> bool {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let stages_cover = |mask: S| {
        if mask.contains(S::ALL_COMMANDS) || mask.contains(S::ALL_GRAPHICS) {
            return true;
        }
        mask.contains(S::COLOR_ATTACHMENT_OUTPUT)
            && mask.contains(S::EARLY_FRAGMENT_TESTS)
            && mask.contains(S::LATE_FRAGMENT_TESTS)
    };
    let src_writes = src_access.contains(A::MEMORY_WRITE)
        || (src_access.contains(A::COLOR_ATTACHMENT_WRITE)
            && src_access.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE));
    let dst_color_r =
        dst_access.contains(A::MEMORY_READ) || dst_access.contains(A::COLOR_ATTACHMENT_READ);
    let dst_color_w =
        dst_access.contains(A::MEMORY_WRITE) || dst_access.contains(A::COLOR_ATTACHMENT_WRITE);
    let dst_ds_r = dst_access.contains(A::MEMORY_READ)
        || dst_access.contains(A::DEPTH_STENCIL_ATTACHMENT_READ);
    let dst_ds_w = dst_access.contains(A::MEMORY_WRITE)
        || dst_access.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    stages_cover(src_stage)
        && stages_cover(dst_stage)
        && src_writes
        && dst_color_r
        && dst_color_w
        && dst_ds_r
        && dst_ds_w
}

fn push_unique_memory_barrier(
    barriers: &mut [vk::MemoryBarrier2<'static>],
    len: &mut usize,
    p: &BufferPending,
) {
    let held = barriers[..*len].iter().any(|b| {
        b.src_stage_mask == p.src_stage
            && b.src_access_mask == p.src_access
            && b.dst_stage_mask == p.dst_stage
            && b.dst_access_mask == p.dst_access
    });
    if !held {
        barriers[*len] = vk::MemoryBarrier2::default()
            .src_stage_mask(p.src_stage)
            .src_access_mask(p.src_access)
            .dst_stage_mask(p.dst_stage)
            .dst_access_mask(p.dst_access);
        *len += 1;
    }
}

/// One memory barrier for each distinct pair of scopes among `pending`. Each
/// orders what a buffer barrier with its scopes would, on all memory, and no
/// stage or access is added to any scope.
#[cfg(test)]
fn memory_barriers(pending: &[BufferPending]) -> Vec<vk::MemoryBarrier2<'static>> {
    let mut barriers: Vec<vk::MemoryBarrier2<'static>> = Vec::new();
    for p in pending {
        let held = barriers.iter().any(|b| {
            b.src_stage_mask == p.src_stage
                && b.src_access_mask == p.src_access
                && b.dst_stage_mask == p.dst_stage
                && b.dst_access_mask == p.dst_access
        });
        if !held {
            barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(p.src_stage)
                    .src_access_mask(p.src_access)
                    .dst_stage_mask(p.dst_stage)
                    .dst_access_mask(p.dst_access),
            );
        }
    }
    barriers
}

/// Accumulates transitions and records them as one barrier batch.
#[derive(Default)]
pub struct Barriers {
    images: Vec<ImagePending>,
    buffers: Vec<BufferPending>,
}

impl Barriers {
    pub fn new() -> Self {
        Self::default()
    }

    /// A->B for an image. A second transition of the same image before
    /// [`record`](Self::record) extends the first instead of adding a barrier.
    pub fn transition_image(&mut self, image: &Image, before: ResourceState, after: ResourceState) {
        let depth_stencil = image.aspect.contains(vk::ImageAspectFlags::DEPTH)
            || image.aspect.contains(vk::ImageAspectFlags::STENCIL);
        let old_layout = *image.layout.lock().expect("image layout");
        let new_layout = after.layout(image.aspect, depth_stencil);
        let src = before.usage();
        let dst = after.usage();

        if let Some(pending) = self
            .images
            .iter_mut()
            .find(|pending| pending.image == image.image)
        {
            pending.new_layout = new_layout;
            pending.dst_stage = dst.stage;
            pending.dst_access = dst.access;
        } else {
            self.images.push(ImagePending {
                image: image.image,
                aspect: image.aspect,
                window: ImageWindow::FIRST,
                layout: Some(Arc::clone(&image.layout)),

                old_layout,
                new_layout,
                src_stage: src.stage,
                src_access: src.access,
                dst_stage: dst.stage,
                dst_access: dst.access,
            });
        }
    }

    /// A->B for `window` of an image whose layout the caller states, as a
    /// D3D12 barrier does: the old layout is `before`'s, or `UNDEFINED`
    /// (contents discarded, earlier writes still finished first) when it is
    /// `None`, and no layout is stored. A second transition of the same window
    /// extends the first. One that [`overlaps_pending`](Self::overlaps_pending)
    /// must wait for [`record`](Self::record): the barriers of one batch are
    /// not ordered with each other.
    pub fn transition_window(
        &mut self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        window: ImageWindow,
        before: Option<ResourceState>,
        after: ResourceState,
    ) {
        let depth_stencil =
            aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let new_layout = after.layout(aspect, depth_stencil);
        let dst = after.usage();
        if let Some(pending) = self.images.iter_mut().find(|pending| {
            pending.image == image && pending.aspect == aspect && pending.window == window
        }) {
            pending.new_layout = new_layout;
            pending.dst_stage = dst.stage;
            pending.dst_access = dst.access;
            return;
        }
        let (old_layout, src) = match before {
            Some(state) => (state.layout(aspect, depth_stencil), state.usage()),
            None => (
                vk::ImageLayout::UNDEFINED,
                Usage {
                    stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    access: vk::AccessFlags2::MEMORY_WRITE,
                },
            ),
        };
        self.images.push(ImagePending {
            image,
            aspect,
            window,
            layout: None,
            old_layout,
            new_layout,
            src_stage: src.stage,
            src_access: src.access,
            dst_stage: dst.stage,
            dst_access: dst.access,
        });
    }

    /// Whether `window` shares a subresource with a different window of
    /// `image` that is already queued.
    pub fn overlaps_pending(&self, image: vk::Image, window: ImageWindow) -> bool {
        self.images.iter().any(|pending| {
            pending.image == image && pending.window != window && pending.window.overlaps(&window)
        })
    }

    /// Whether `(aspect, window)` shares a subresource plane with a different
    /// queued transition of `image`. Disjoint aspects (e.g. `DEPTH` vs
    /// `STENCIL` under `separateDepthStencilLayouts`) do not overlap and stay
    /// in one barrier batch.
    pub fn overlaps_pending_aspect(
        &self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        window: ImageWindow,
    ) -> bool {
        self.images.iter().any(|pending| {
            pending.image == image
                && (pending.window != window || pending.aspect != aspect)
                && pending.window.overlaps(&window)
                && pending.aspect.intersects(aspect)
        })
    }

    /// A->B for a buffer. Buffers have no layout, only stage and access.
    pub fn transition_buffer(
        &mut self,
        buffer: vk::Buffer,
        before: ResourceState,
        after: ResourceState,
    ) {
        let src = before.usage();
        let dst = after.usage();
        if let Some(pending) = self
            .buffers
            .iter_mut()
            .find(|pending| pending.buffer == buffer)
        {
            pending.dst_stage = dst.stage;
            pending.dst_access = dst.access;
        } else {
            self.buffers.push(BufferPending {
                buffer,
                src_stage: src.stage,
                src_access: src.access,
                dst_stage: dst.stage,
                dst_access: dst.access,
            });
        }
    }

    pub fn pending(&self) -> usize {
        self.images.len() + self.buffers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.buffers.is_empty()
    }

    /// Discard any queued transitions without recording them (keeping buffer
    /// capacity for reuse).
    pub fn clear(&mut self) {
        self.images.clear();
        self.buffers.clear();
    }

    /// Whether any pending buffer (global memory) transition in this batch
    /// satisfies [`covers_attachment_sync`].
    pub fn buffers_cover_attachment_sync(&self) -> bool {
        self.buffers
            .iter()
            .any(|p| covers_attachment_sync(p.src_stage, p.src_access, p.dst_stage, p.dst_access))
    }

    /// Record and clear the batch. A same-state transition still orders work
    /// in the requested stage and access scopes, including consecutive writes.
    pub fn record(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.is_empty() {
            return;
        }
        // Commit the queued layouts only now: an abandoned batch must leave
        // every image in the layout the device is actually in.
        // Read the shared layout now: another batch may have recorded since
        // this transition was queued.
        for pending in &mut self.images {
            if let Some(layout) = &pending.layout {
                pending.old_layout = *layout.lock().expect("image layout");
            }
        }
        let build_image = |pending: ImagePending| {
            let window = pending.window;
            let barrier = vk::ImageMemoryBarrier2::default()
                .image(pending.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(pending.aspect)
                        .base_mip_level(window.base_mip)
                        .level_count(window.mip_count)
                        .base_array_layer(window.base_layer)
                        .layer_count(window.layer_count),
                )
                .old_layout(pending.old_layout)
                .new_layout(pending.new_layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(pending.src_stage)
                .src_access_mask(pending.src_access)
                .dst_stage_mask(pending.dst_stage)
                .dst_access_mask(pending.dst_access);
            if let Some(layout) = &pending.layout {
                *layout.lock().expect("image layout") = pending.new_layout;
            }
            barrier
        };
        let mut img_stack = [vk::ImageMemoryBarrier2::default(); INLINE_RECORD_BARRIERS];
        let mut img_heap: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        let img_slice: &[vk::ImageMemoryBarrier2<'static>] =
            if self.images.len() <= INLINE_RECORD_BARRIERS {
                let mut len = 0;
                for pending in self.images.drain(..) {
                    img_stack[len] = build_image(pending);
                    len += 1;
                }
                &img_stack[..len]
            } else {
                img_heap.reserve(self.images.len());
                for pending in self.images.drain(..) {
                    img_heap.push(build_image(pending));
                }
                img_heap.as_slice()
            };
        let mut mem_stack = [vk::MemoryBarrier2::default(); INLINE_RECORD_BARRIERS];
        let mut mem_heap: Vec<vk::MemoryBarrier2<'static>> = Vec::new();
        let mem_slice: &[vk::MemoryBarrier2<'static>] =
            if self.buffers.len() <= INLINE_RECORD_BARRIERS {
                let mut len = 0;
                for p in &self.buffers {
                    push_unique_memory_barrier(&mut mem_stack, &mut len, p);
                }
                &mem_stack[..len]
            } else {
                for p in &self.buffers {
                    let held = mem_heap.iter().any(|b| {
                        b.src_stage_mask == p.src_stage
                            && b.src_access_mask == p.src_access
                            && b.dst_stage_mask == p.dst_stage
                            && b.dst_access_mask == p.dst_access
                    });
                    if !held {
                        mem_heap.push(
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(p.src_stage)
                                .src_access_mask(p.src_access)
                                .dst_stage_mask(p.dst_stage)
                                .dst_access_mask(p.dst_access),
                        );
                    }
                }
                mem_heap.as_slice()
            };
        self.buffers.clear();
        let dependency = vk::DependencyInfo::default()
            .image_memory_barriers(img_slice)
            .memory_barriers(mem_slice);
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn image(layout: vk::ImageLayout) -> Image {
        image_with_handle(layout, 1)
    }

    fn image_with_handle(layout: vk::ImageLayout, handle: u64) -> Image {
        Image {
            image: unsafe { std::mem::transmute::<u64, vk::Image>(handle) },
            view: vk::ImageView::null(),
            allocation: crate::resources::Allocation {
                block: 0,
                offset: 0,
                size: 1,
                memory: vk::DeviceMemory::null(),
                mapped: None,
            },
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            aspect: vk::ImageAspectFlags::COLOR,
            layout: Arc::new(Mutex::new(layout)),
        }
    }

    #[test]
    fn merges_repeated_transitions() {
        let image = image(vk::ImageLayout::UNDEFINED);
        let mut barriers = Barriers::new();
        barriers.transition_image(
            &image,
            ResourceState::CopyDest,
            ResourceState::PixelShaderResource,
        );
        barriers.transition_image(
            &image,
            ResourceState::PixelShaderResource,
            ResourceState::CopySource,
        );
        assert_eq!(barriers.pending(), 1);
        assert_eq!(
            *image.layout.lock().expect("layout"),
            vk::ImageLayout::UNDEFINED,
            "queuing a transition must not move the stored layout"
        );
        let pending = &barriers.images[0];
        assert_eq!(pending.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(pending.new_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(
            pending.src_stage,
            vk::PipelineStageFlags2::TRANSFER,
            "the first transition's source stage is kept"
        );
        // `record` commits TRANSFER_SRC_OPTIMAL; recording needs a device,
        // which the demos cover.
    }

    #[test]
    fn images_and_buffers_do_not_merge() {
        let image = self::image(vk::ImageLayout::UNDEFINED);
        let mut barriers = Barriers::new();
        barriers.transition_image(&image, ResourceState::CopyDest, ResourceState::CopySource);
        barriers.transition_buffer(
            vk::Buffer::null(),
            ResourceState::CopyDest,
            ResourceState::CopySource,
        );
        assert_eq!(barriers.pending(), 2);
    }

    #[test]
    fn uav_uses_general_layout() {
        assert_eq!(
            ResourceState::UnorderedAccess.layout(vk::ImageAspectFlags::COLOR, false),
            vk::ImageLayout::GENERAL
        );
        assert_eq!(
            ResourceState::RenderTarget.layout(vk::ImageAspectFlags::COLOR, false),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            ResourceState::PixelShaderResource.layout(vk::ImageAspectFlags::COLOR, false),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        // A swapchain image's `Present` (#165) is the presentable layout.
        assert_eq!(
            ResourceState::Present.layout(vk::ImageAspectFlags::COLOR, false),
            vk::ImageLayout::PRESENT_SRC_KHR
        );
    }

    #[test]
    fn depth_layouts_follow_aspect() {
        let color = vk::ImageAspectFlags::COLOR;
        let depth = vk::ImageAspectFlags::DEPTH;
        assert_eq!(
            ResourceState::DepthWrite.layout(depth, false),
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            ResourceState::DepthWrite.layout(depth, true),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            ResourceState::DepthRead.layout(depth, false),
            vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            ResourceState::DepthShaderResource.layout(depth, true),
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            ResourceState::DepthReadSampled.layout(depth, true),
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            ResourceState::RenderTarget.layout(color, false),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
    }

    #[test]
    fn buffer_transitions_merge_without_layouts() {
        let mut barriers = Barriers::new();
        barriers.transition_buffer(
            vk::Buffer::null(),
            ResourceState::CopyDest,
            ResourceState::VertexAndConstantBuffer,
        );
        barriers.transition_buffer(
            vk::Buffer::null(),
            ResourceState::VertexAndConstantBuffer,
            ResourceState::IndexBuffer,
        );
        assert_eq!(barriers.pending(), 1);
        assert_eq!(barriers.buffers[0].dst_access, vk::AccessFlags2::INDEX_READ);
    }

    #[test]
    fn vertex_and_constant_buffer_includes_shader_storage_read() {
        let mut barriers = Barriers::new();
        barriers.transition_buffer(
            vk::Buffer::null(),
            ResourceState::CopyDest,
            ResourceState::VertexAndConstantBuffer,
        );
        let pending = &barriers.buffers[0];
        assert!(
            pending
                .dst_access
                .contains(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ),
            "VertexAndConstantBuffer must include VERTEX_ATTRIBUTE_READ"
        );
        assert!(
            pending.dst_access.contains(vk::AccessFlags2::UNIFORM_READ),
            "VertexAndConstantBuffer must include UNIFORM_READ"
        );
        assert!(
            pending
                .dst_access
                .contains(vk::AccessFlags2::SHADER_STORAGE_READ),
            "VertexAndConstantBuffer must include SHADER_STORAGE_READ for PhysicalStorageBuffer CBV reads"
        );
        assert!(pending
            .dst_stage
            .contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(pending
            .dst_stage
            .contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(pending
            .dst_stage
            .contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT));
    }

    #[test]
    fn shader_read_states_include_storage_read() {
        let states = [
            ResourceState::VertexAndConstantBuffer,
            ResourceState::PixelShaderResource,
            ResourceState::NonPixelShaderResource,
            ResourceState::DepthShaderResource,
            ResourceState::DepthReadSampled,
            ResourceState::UnorderedAccess,
        ];
        for state in states {
            let mut barriers = Barriers::new();
            barriers.transition_buffer(vk::Buffer::null(), ResourceState::CopyDest, state);
            let access = barriers.buffers[0].dst_access;
            assert!(
                access.contains(vk::AccessFlags2::SHADER_STORAGE_READ)
                    || access.contains(vk::AccessFlags2::SHADER_READ),
                "{state:?} must cover PhysicalStorageBuffer reads (got {access:?})"
            );
        }
    }

    #[test]
    fn buffer_transitions_record_as_memory_barriers_of_their_scopes() {
        use ash::vk::Handle as _;
        let buffer = vk::Buffer::from_raw;
        let mut barriers = Barriers::new();
        // Two buffers with the same transition, and a third with another.
        for handle in [1, 2] {
            barriers.transition_buffer(
                buffer(handle),
                ResourceState::CopyDest,
                ResourceState::CopySource,
            );
        }
        barriers.transition_buffer(
            buffer(3),
            ResourceState::UnorderedAccess,
            ResourceState::IndirectArgument,
        );
        let recorded = memory_barriers(&barriers.buffers);
        let scopes: Vec<_> = recorded
            .iter()
            .map(|b| {
                (
                    b.src_stage_mask,
                    b.src_access_mask,
                    b.dst_stage_mask,
                    b.dst_access_mask,
                )
            })
            .collect();
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        assert_eq!(
            scopes,
            [
                (
                    S::TRANSFER,
                    A::TRANSFER_WRITE,
                    S::TRANSFER,
                    A::TRANSFER_READ
                ),
                (
                    S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                    A::SHADER_READ | A::SHADER_WRITE,
                    S::DRAW_INDIRECT,
                    A::INDIRECT_COMMAND_READ,
                ),
            ]
        );
        assert!(memory_barriers(&[]).is_empty());
    }

    #[test]
    fn covers_attachment_sync_checks_stages_and_accesses() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let att_stages =
            S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        let att_writes = A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let att_rw = A::COLOR_ATTACHMENT_READ
            | A::COLOR_ATTACHMENT_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE;

        assert!(covers_attachment_sync(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
        ));
        assert!(covers_attachment_sync(
            S::ALL_GRAPHICS,
            att_writes,
            S::ALL_GRAPHICS,
            att_rw,
        ));
        assert!(covers_attachment_sync(
            att_stages, att_writes, att_stages, att_rw,
        ));
        // Missing depth-stencil stages.
        assert!(!covers_attachment_sync(
            S::COLOR_ATTACHMENT_OUTPUT,
            att_writes,
            att_stages,
            att_rw,
        ));
        // Missing dst read access.
        assert!(!covers_attachment_sync(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
        ));
        // Compute-only or transfer-only barriers must not clear attachment dirtiness.
        assert!(!covers_attachment_sync(
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ | A::SHADER_WRITE,
        ));
        assert!(!covers_attachment_sync(
            S::ALL_COMMANDS,
            A::empty(),
            S::TRANSFER,
            A::TRANSFER_WRITE,
        ));

        let mut batch = Barriers::new();
        batch.transition_buffer(
            vk::Buffer::null(),
            ResourceState::Common,
            ResourceState::CopyDest,
        );
        assert!(!batch.buffers_cover_attachment_sync());
        batch.clear();
        assert!(batch.is_empty());
    }
}
