//! V5 (#159): the Vulkan objects behind `VkHost`'s root signatures and
//! pipelines.
//!
//! - [`TextureSet`] is RFC 0005's fixed set on the selected backend: the one
//!   set layout every pipeline whose module declares set 0 is built with, and
//!   the sampler slots static samplers take (RFC 0008 section 5). It exists
//!   only on a device with RFC 0005's features on either the descriptor-buffer
//!   or legacy update-after-bind path (RFC 0023). (#168) It
//!   also writes the image/storage-image slots of views and the sampler slots callers hold
//!   ([`TextureSlots`] keeps who holds what), and a draw or dispatch whose
//!   pipeline declares set 0 binds its backend's set 0 first.
//! - A pipeline layout is the signature's push range, bytes
//!   `[0, 4 * max(size, 1))` for every stage (RFC 0008 section 2.2), plus the
//!   texture set's layout when a module declares set 0; such a pipeline is
//!   created for descriptor buffers when that backend is selected (RFC 0005
//!   section 4.5, RFC 0023).
//! - A graphics pipeline renders dynamically: its attachment formats are in
//!   `VkPipelineRenderingCreateInfo`, and the viewports, scissors and (when
//!   the pipeline reads a vertex binding, #174) vertex strides are dynamic,
//!   so the list's draw state supplies them (#161).

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

use ash::vk;
use gantry_host_api::descriptor::{
    AddressMode, Filter, SamplerBorder, SamplerDesc, SamplerDescEx, SamplerReduction,
};
use gantry_host_api::device::A8Path;
use gantry_host_api::pipeline::DepthBias;
use gantry_host_api::{DescriptorHeapId, GpuError, GpuResult};

use super::binary_pipelines::PipelineMaker;
use super::draws::Outputs;
use super::pipeline_content::LayoutShape;
use super::rect_list::RectListStage;
use super::roots::{ClearedSlot, CustomBorders, SetSlot, TextureSlots};
use super::scrub::{HeapMemory, HeapScrubView, Scrub, ScrubBatch};
use super::shaders::{compare_op, GraphicsState, VulkanBlend};
use super::vk_error;
use crate::context::{Context, SubgroupSizePlan};
use crate::descriptors::{DescriptorBuffer, FixedSetBackend, FixedTextureSet};
use crate::resources::{Allocator, Buffer, Image, MemoryKind, MemoryLedger};
use crate::sync::image_barrier;
use crate::texture;
use gfx10_spv::spirv::TextureReflection;

/// The slot counts asked of the texture set (RFC 0013 OD-1's proposal, 16,384
/// images, 2,049 samplers, 16,384 storage images); `texture::layout_counts`
/// lowers each to what the device's limits and descriptor-buffer ranges hold.
const TEXTURE_SLOTS: texture::SlotCounts = texture::SlotCounts::BINDLESS;

/// A pipeline, the layout it owns, and what a draw or dispatch checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VkPipeline {
    /// The pipeline a bind records: the first variant of a graphics pipeline,
    /// which is the all-native one whenever it is allowed.
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    /// Whether the layout holds RFC 0005's set 0, which a draw or dispatch
    /// binds to the host's [`TextureSet`] (#168).
    pub(crate) texture_set: bool,
    /// A graphics pipeline's attachments, samples and vertex reads.
    pub(crate) outputs: Option<Outputs>,
    /// (RFC 0011 section 6.5) A graphics pipeline's variants, one per allowed
    /// combination of per-attachment `A8Unorm` paths. `pipeline` is the first
    /// of them; a draw binds the one its open pass matches. Empty for a
    /// compute pipeline.
    pub(crate) variants: Vec<Variant>,
    /// Whether each colour target blends, which a draw checks against a
    /// pass's fallback attachments (`"a8 blending"`).
    pub(crate) blends: Vec<bool>,
    /// (RFC 0014 section 7.3) Whether this is a mesh pipeline: a vertex draw
    /// on it, and a mesh draw on any other, is refused by name.
    pub(crate) mesh: bool,
    /// Whether this is a graphics pipeline with a stencil test, so a draw
    /// records the list's stencil reference first (it is dynamic state on
    /// exactly these pipelines, see [`graphics_dynamic_states`]).
    pub(crate) stencil: bool,
    /// Whether this is a graphics pipeline with a depth bounds test, so a
    /// draw records the list's depth bounds range first (dynamic state on
    /// exactly these pipelines).
    pub(crate) depth_bounds: bool,
    /// Whether this pipeline blends with a constant blend factor
    /// (`VK_DYNAMIC_STATE_BLEND_CONSTANTS`), so draws record `blend_factor`.
    pub(crate) blend_constants: bool,
}

/// One pipeline variant: the path of each colour attachment it renders to,
/// its Vulkan pipeline, and the fragment module it was built from when that
/// is not the shader's own (RFC 0011 section 7.3's export wrapper).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Variant {
    pub(crate) paths: Vec<Option<A8Path>>,
    pub(crate) pipeline: vk::Pipeline,
    /// The wrapped fragment module, or `None` for the module as given.
    pub(crate) fragment: Option<Vec<u32>>,
}

/// What [`create_graphics`] builds one variant from.
pub(crate) struct VariantSpec<'a> {
    pub(crate) paths: Vec<Option<A8Path>>,
    pub(crate) state: GraphicsState,
    pub(crate) fragment: &'a [u32],
    /// Whether `fragment` is a wrapped module rather than the shader's own.
    pub(crate) wrapped: bool,
}

impl VkPipeline {
    /// Every Vulkan pipeline this object owns, to destroy with its layout.
    pub(crate) fn pipelines(&self) -> impl Iterator<Item = vk::Pipeline> + '_ {
        std::iter::once(self.pipeline)
            .chain(self.variants.iter().skip(1).map(|variant| variant.pipeline))
    }
}

/// A signature's static samplers: the S# table it owns and the sampler slots
/// it holds, one per entry, in order.
#[derive(Debug)]
pub(crate) struct StaticSamplers {
    pub(crate) table: Buffer,
    pub(crate) slots: Vec<u32>,
}

/// Immutable, lock-free handle for binding RFC 0005's set 0 on any command
/// buffer concurrently across worker threads (RFC 0023: either the
/// descriptor-buffer heap or the legacy update-after-bind set handle).
pub(crate) struct TextureSetBinder {
    backend: TextureSetBinderBackend,
}

enum TextureSetBinderBackend {
    DescriptorBuffer {
        loader: DescriptorBuffer,
        address: u64,
        usage: vk::BufferUsageFlags,
        offset: u64,
    },
    Legacy {
        set: vk::DescriptorSet,
    },
}

impl TextureSetBinder {
    pub(crate) fn bind_cached(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        descriptor_buffer_bound: &mut bool,
    ) {
        match &self.backend {
            TextureSetBinderBackend::DescriptorBuffer {
                loader,
                address,
                usage,
                offset,
            } => {
                if !*descriptor_buffer_bound {
                    loader.bind(cmd, *address, *usage);
                    *descriptor_buffer_bound = true;
                }
                let set = TextureReflection::SET;
                loader.set_offsets(cmd, bind_point, layout, set, 0, &[*offset]);
            }
            TextureSetBinderBackend::Legacy { set } => unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    bind_point,
                    layout,
                    TextureReflection::SET,
                    &[*set],
                    &[],
                );
            },
        }
    }
}

/// RFC 0005's fixed set: its layout, backend storage (descriptor buffer or
/// update-after-bind descriptor set), and the image and sampler slots.
pub(crate) struct TextureSet {
    pub(crate) fixed: FixedTextureSet,
    slots: TextureSlots<vk::Sampler>,
    /// What each array holds on this device (RFC 0013 section 8.3).
    counts: texture::SlotCounts,
    /// (RFC 0013 VH2) Which heap records name which image slot, so a slot's
    /// release scrubs them.
    scrub: Scrub,
    /// (RFC 0013 VH1) The images and the sampler of slot 0 of each array: what
    /// a zero T# or S# read from a heap names (RFC 0013 section 7.3). They are
    /// never handed out as slots.
    sentinels: Sentinels,
    /// Whether comparison samplers (`compareEnable = VK_TRUE`) may exist:
    /// `VK_KHR_portability_subset::mutableComparisonSamplers` when that
    /// extension is advertised, always otherwise.
    mutable_comparison_samplers: bool,
    /// (RFC 0012 section 14.2) The samplers this set created with a custom
    /// border colour and has not destroyed. A slot let go is retired against
    /// a submission and its `VkSampler` is destroyed only once that
    /// completes, so this counts what the device counts
    /// (`VUID-VkSamplerCreateInfo-None-04012`), not only what a slot holds.
    ///
    /// The limit is `Features::max_custom_border_colors`: 0 where the host
    /// reports no custom border colours.
    custom: RefCell<CustomBorders<vk::Sampler>>,
    ledger: Arc<MemoryLedger>,
}

impl TextureSet {
    /// The set, when the device has a usable RFC 0005 backend; `None`
    /// otherwise.
    pub(crate) fn new(context: &Context, allocator: &Allocator) -> anyhow::Result<Option<Self>> {
        if texture::check_features(context).is_err() {
            return Ok(None);
        }
        let device = &context.device;
        let ledger = Arc::clone(allocator.ledger());
        let mut fixed = FixedTextureSet::new(
            context,
            allocator,
            TEXTURE_SLOTS,
            context.features.pipeline_stages(),
        )?;
        let counts = fixed.counts();
        // RFC 0013 section 7.3: slot 0 of each array holds the null
        // descriptor a zero record names, written before any shader can read
        // it.
        let sentinels = match Sentinels::write(context, allocator, &ledger, &mut fixed) {
            Ok(sentinels) => sentinels,
            Err(error) => {
                fixed.destroy(device, allocator);
                return Err(error);
            }
        };
        Ok(Some(Self {
            fixed,
            slots: TextureSlots::with_counts(counts.images, counts.samplers, counts.storage_images),
            counts,
            scrub: Scrub::default(),
            sentinels,
            mutable_comparison_samplers: context
                .features
                .portability_subset
                .allows_mutable_comparison_samplers(),
            // Section 13.2: the device's number, capped at the slot count.
            custom: RefCell::new(CustomBorders::new(
                if context.features.sampler_custom_border_colors() {
                    context
                        .features
                        .max_custom_border_color_samplers
                        .min(counts.samplers)
                } else {
                    0
                },
            )),
            ledger,
        }))
    }

    /// (RFC 0012 section 13.2) The most live samplers with a custom border
    /// colour: the device's `maxCustomBorderColorSamplers` capped at the slot
    /// count, or 0 where the device does not prove the capability.
    pub(crate) fn max_custom_border_colors(&self) -> u32 {
        self.custom.borrow().max()
    }

    /// How many samplers with a custom border colour exist (created and not
    /// yet destroyed), which section 14.2 counts against the device's number.
    pub(crate) fn custom_border_samplers(&self) -> usize {
        self.custom.borrow().live()
    }

    /// A static sampler's slot for `desc`, shared with every equal one.
    /// Slots retired at or below `completed` are cleared, scrubbed, and their
    /// samplers destroyed before the array is asked for a free one.
    pub(crate) fn acquire_sampler(
        &mut self,
        device: &ash::Device,
        desc: &SamplerDescEx,
        completed: u64,
    ) -> GpuResult<u32> {
        self.due(device, completed);
        let (fixed, slots) = (&mut self.fixed, &mut self.slots);
        let custom = &self.custom;
        let ledger = &self.ledger;
        let mutable_comparison_samplers = self.mutable_comparison_samplers;
        slots.acquire_sampler(
            desc,
            completed,
            |sampler| destroy_sampler(device, custom, ledger, sampler),
            |slot| {
                write_sampler(
                    device,
                    fixed,
                    custom,
                    ledger,
                    desc,
                    slot,
                    mutable_comparison_samplers,
                )
            },
        )
    }

    /// (#168) A caller's hold on the slot of a sampler for `desc`, shared
    /// with every equal one, static samplers included. Slots retired at or
    /// below `completed` are cleared, scrubbed, and their samplers destroyed
    /// before the array is asked for a free one, so a fence wait makes them
    /// reusable and a failed creation cannot leak them or leave dead
    /// descriptors behind.
    pub(crate) fn hold_sampler(
        &mut self,
        device: &ash::Device,
        desc: &SamplerDescEx,
        completed: u64,
    ) -> GpuResult<u32> {
        self.due(device, completed);
        let (fixed, slots) = (&mut self.fixed, &mut self.slots);
        let custom = &self.custom;
        let ledger = &self.ledger;
        let mutable_comparison_samplers = self.mutable_comparison_samplers;
        slots.hold_sampler(
            desc,
            completed,
            |sampler| destroy_sampler(device, custom, ledger, sampler),
            |slot| {
                write_sampler(
                    device,
                    fixed,
                    custom,
                    ledger,
                    desc,
                    slot,
                    mutable_comparison_samplers,
                )
            },
        )
    }

    /// (#168) A free image slot holding `view` in the layout of the
    /// `ShaderResource` state, which a draw reading it expects. Slots retired
    /// at or below `completed` are collected first, so a fence wait makes them
    /// reusable.
    pub(crate) fn write_image(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
        layout: vk::ImageLayout,
        completed: u64,
    ) -> GpuResult<u32> {
        // (RFC 0013 section 8.4) A slot the GPU has finished with is released
        // and scrubbed before it can be described again, so no record that
        // named it can read the view that takes it.
        self.due(device, completed);
        let (fixed, slots) = (&mut self.fixed, &mut self.slots);
        let custom = &self.custom;
        let ledger = &self.ledger;
        slots.acquire_image(
            completed,
            |sampler| destroy_sampler(device, custom, ledger, sampler),
            |slot| {
                fixed
                    .write_sampled_image(device, slot, view, layout)
                    // The slot is inside the array, so only a write the host
                    // cannot perform fails here.
                    .map_err(|_| GpuError::Unsupported("image slots exhausted"))
            },
        )
    }

    /// (#210) A free storage-image slot holding `view` in `GENERAL` layout
    /// (binding 2), which an `UnorderedAccess` barrier moves the texture into.
    /// Slots retired at or below `completed` are collected first, so a fence
    /// wait makes them reusable.
    pub(crate) fn write_storage_image(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
        completed: u64,
    ) -> GpuResult<u32> {
        self.due(device, completed);
        let (fixed, slots) = (&mut self.fixed, &mut self.slots);
        let custom = &self.custom;
        let ledger = &self.ledger;
        slots.acquire_storage_image(
            completed,
            |sampler| destroy_sampler(device, custom, ledger, sampler),
            |slot| {
                let layout = vk::ImageLayout::GENERAL;
                fixed
                    .write_storage_image(device, slot, view, layout)
                    .map_err(|_| GpuError::Unsupported("storage slots exhausted"))
            },
        )
    }

    /// Let a static sampler's `slot` go, overwriting the slot with the
    /// harmless sentinel sampler before destroying its `VkSampler` when
    /// nothing else shares it. The caller has waited for every submission
    /// that could read it (or is rolling back an unsubmitted allocation).
    pub(crate) fn release_sampler(&mut self, device: &ash::Device, slot: u32) {
        if let Some(sampler) = self.slots.release_sampler(slot) {
            self.fixed.clear_sampler(device, slot);
            destroy_sampler(device, &self.custom, &self.ledger, sampler);
        }
    }

    /// Immediately roll back a freshly allocated image `slot` that was never
    /// exposed to any submission, restoring its harmless descriptor.
    pub(crate) fn release_image_now(&mut self, device: &ash::Device, slot: u32) {
        if self.slots.release_image(slot) {
            self.fixed.clear_sampled_image(device, slot);
        }
    }

    /// Immediately roll back a freshly allocated storage-image `slot` that was
    /// never exposed to any submission, restoring its harmless descriptor.
    pub(crate) fn release_storage_image_now(&mut self, device: &ash::Device, slot: u32) {
        if self.slots.release_storage_image(slot) {
            self.fixed.clear_storage_image(device, slot);
        }
    }

    /// Overwrite every currently occupied non-zero slot across all three
    /// bindings with its harmless descriptor, used on host teardown once the
    /// device is idle and before views, images, and samplers are destroyed.
    pub(crate) fn clear_occupied(&mut self, device: &ash::Device) {
        for slot in self.slots.occupied_slots() {
            self.clear_slot(device, slot);
        }
    }

    /// (#177) One more heap record names the sampler in `slot`: a copied S#
    /// keeps its source's slot. Its heap lets the use go with
    /// [`SetSlot::Record`]. False when the slot holds no sampler, which a
    /// copy of a live record never meets.
    pub(crate) fn share_sampler(&mut self, slot: u32) -> bool {
        self.slots.share_sampler(slot)
    }

    /// (#168) Record `slots` as retired at host-timeline `value` without
    /// destroying Vulkan samplers yet; the caller collects due slots and runs
    /// scrubbing via [`Self::collect_due_and_scrub`] or [`Self::due`].
    pub(crate) fn defer_retire(&mut self, slots: impl IntoIterator<Item = SetSlot>, value: u64) {
        for slot in slots {
            self.slots.retire(value, slot);
        }
    }

    /// (#168) Let `slot` go once the host timeline reaches `value`, then
    /// release whatever is due by `completed`.
    pub(crate) fn retire(
        &mut self,
        device: &ash::Device,
        slots: impl IntoIterator<Item = SetSlot>,
        value: u64,
        completed: u64,
    ) {
        self.defer_retire(slots, value);
        self.due(device, completed);
    }

    pub(crate) fn has_retired(&self) -> bool {
        self.slots.has_retired()
    }

    /// Free every slot retired at or below `completed`, overwrite every freed
    /// binding slot with its harmless descriptor, scrub every heap record
    /// naming a freed image/storage slot in memory immediately, and return the
    /// `VkSampler`s whose last user that was so the caller can destroy them
    /// outside `submission` and then call [`Self::finish_destroyed_samplers`].
    pub(crate) fn collect_due_and_scrub(
        &mut self,
        device: &ash::Device,
        completed: u64,
    ) -> Vec<vk::Sampler> {
        let samplers = self.slots.due(completed);
        self.clear_freed_descriptors(device);
        self.scrub_freed();
        samplers
    }

    /// Update custom-border-colour accounting after `vkDestroySampler` has run
    /// on samplers returned by [`Self::collect_due_and_scrub`].
    pub(crate) fn finish_destroyed_samplers(
        &mut self,
        samplers: impl IntoIterator<Item = vk::Sampler>,
    ) {
        let mut custom = self.custom.borrow_mut();
        for sampler in samplers {
            custom.destroyed(sampler);
        }
    }

    /// Free the slots retired at or below `completed`, overwriting every freed
    /// slot with its harmless descriptor and scrubbing heap records before
    /// destroying each sampler whose last user that was.
    pub(crate) fn due(&mut self, device: &ash::Device, completed: u64) {
        let samplers = self.collect_due_and_scrub(device, completed);
        for sampler in samplers {
            destroy_sampler(device, &self.custom, &self.ledger, sampler);
        }
    }

    fn clear_slot(&mut self, device: &ash::Device, slot: ClearedSlot) {
        match slot {
            ClearedSlot::Image(index) => self.fixed.clear_sampled_image(device, index),
            ClearedSlot::StorageImage(index) => self.fixed.clear_storage_image(device, index),
            ClearedSlot::Sampler(index) => self.fixed.clear_sampler(device, index),
        }
    }

    fn clear_freed_descriptors(&mut self, device: &ash::Device) {
        for slot in self.slots.take_cleared() {
            self.clear_slot(device, slot);
        }
    }

    /// (RFC 0013 section 8.4) Scrub every heap record that names an image or
    /// storage-image slot released since the last call.
    fn scrub_freed(&mut self) {
        let freed = self.slots.take_freed();
        self.scrub.scrub(freed);
    }

    /// (RFC 0013 VH2) What each array of the set holds on this device.
    pub(crate) fn counts(&self) -> texture::SlotCounts {
        self.counts
    }

    /// Occupied `(image, storage_image)` slot counts, including slot 0.
    #[cfg(test)]
    pub(crate) fn used_slots(&self) -> (usize, usize) {
        self.slots.used_slots()
    }

    /// (RFC 0013 VH2) Begin a batch of record updates for `heap`, registering
    /// `memory` once for the batch.
    pub(crate) fn begin_heap_records(
        &mut self,
        heap: DescriptorHeapId,
        memory: Option<HeapMemory>,
    ) -> ScrubBatch<'_> {
        self.scrub.begin_heap(heap, memory)
    }

    /// (RFC 0013 VH2) Borrow a read view of `heap`'s indexed records for
    /// repeated `slot_of` queries without rehashing `heap`.
    pub(crate) fn heap_records(&self, heap: DescriptorHeapId) -> HeapScrubView<'_> {
        self.scrub.heap_view(heap)
    }

    /// The slot a heap record names, if the scrub still knows it.
    #[cfg(test)]
    pub(crate) fn record_slot(&self, heap: DescriptorHeapId, record: u32) -> Option<SetSlot> {
        self.scrub.slot_of(heap, record)
    }

    /// `heap` is being destroyed: its records leave the index before its
    /// memory can go.
    pub(crate) fn forget_heap(&mut self, heap: DescriptorHeapId) {
        self.scrub.forget_heap(heap);
    }

    /// The host's teardown: no heap memory is written after this.
    pub(crate) fn forget_heaps(&mut self) {
        self.scrub.clear();
    }

    /// (#168) Bind the set for the pipeline `layout` at `bind_point` on the
    /// selected backend (RFC 0023). A pipeline on another signature has an
    /// incompatible layout, so each draw or dispatch that reads the set
    /// records the bind.
    pub(crate) fn binder(&self, context: &Context) -> anyhow::Result<TextureSetBinder> {
        let backend = match &self.fixed.backend {
            FixedSetBackend::DescriptorBuffer { heap, offset, .. } => {
                let (address, usage) = heap.binding_info();
                TextureSetBinderBackend::DescriptorBuffer {
                    loader: DescriptorBuffer::new(context)?,
                    address,
                    usage,
                    offset: *offset,
                }
            }
            FixedSetBackend::Legacy { set, .. } => TextureSetBinderBackend::Legacy { set: *set },
        };
        Ok(TextureSetBinder { backend })
    }

    pub(crate) fn layout_handle(&self) -> vk::DescriptorSetLayout {
        self.fixed.layout_handle()
    }

    pub(crate) fn path(&self) -> texture::TextureBindingPath {
        self.fixed.path()
    }

    pub(crate) fn destroy(mut self, device: &ash::Device, allocator: &Allocator) {
        // Destroy the descriptor buffer/pool first so no descriptor storage
        // outlives its sentinels or remaining samplers.
        self.fixed.destroy(device, allocator);
        for sampler in self.slots.drain() {
            destroy_sampler(device, &self.custom, &self.ledger, sampler);
        }
        self.sentinels.destroy(device, allocator, &self.ledger);
    }
}

/// (RFC 0013 VH1, RFC 0005 section 4.2) The null descriptors of slot 0:
/// a 1x1 `R8G8B8A8_UNORM` image cleared to zero for the sampled-image array
/// (read-only layout) and another for the storage-image array (`GENERAL`),
/// and a point/clamp sampler. A zero T# reads the first, a zero S# the third;
/// a shader never writes slot 0 (`image_store` is guarded on `slot != 0`).
/// The sentinel is a 2D view: the arrays are aliased across dimensions, so a
/// 1D, 3D or cube access of slot 0 is outside RFC 0013's claim (its section
/// 15.3 records it).
struct Sentinels {
    sampled: Image,
    storage: Image,
    sampler: vk::Sampler,
}

/// The format of both sentinel images: a mandatory sampled, storage and
/// transfer-destination format.
const SENTINEL_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

impl Sentinels {
    /// Create and clear both images, write slot 0 of each array and the
    /// sampler, and wait for the one submission that cleared them. Nothing is
    /// left behind on an error.
    fn write(
        context: &Context,
        allocator: &Allocator,
        ledger: &MemoryLedger,
        fixed: &mut FixedTextureSet,
    ) -> anyhow::Result<Self> {
        let device = &context.device;
        let extent = vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        };
        let sampled = allocator.create_image(
            extent,
            SENTINEL_FORMAT,
            vk::ImageUsageFlags::SAMPLED,
            MemoryKind::Device,
        )?;
        let storage = match allocator.create_image(
            extent,
            SENTINEL_FORMAT,
            vk::ImageUsageFlags::STORAGE,
            MemoryKind::Device,
        ) {
            Ok(image) => image,
            Err(error) => {
                allocator.destroy_image(sampled);
                return Err(error);
            }
        };
        let filled = Self::clear(context, &sampled, &storage).and_then(|()| {
            let sampler = Self::sampler(device)?;
            let written = fixed
                .write_sampled_image(
                    device,
                    0,
                    sampled.view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .and_then(|()| {
                    fixed.write_storage_image(device, 0, storage.view, vk::ImageLayout::GENERAL)
                })
                .and_then(|()| fixed.write_sampler(device, 0, sampler))
                .and_then(|()| {
                    fixed.init_harmless(
                        device,
                        context.features.null_descriptor,
                        sampled.view,
                        sampler,
                        storage.view,
                    )
                });
            match written {
                Ok(()) => Ok(sampler),
                Err(error) => {
                    unsafe { device.destroy_sampler(sampler, None) };
                    Err(error)
                }
            }
        });
        match filled {
            Ok(sampler) => {
                ledger.record_samplers_created(1);
                Ok(Self {
                    sampled,
                    storage,
                    sampler,
                })
            }
            Err(error) => {
                allocator.destroy_image(storage);
                allocator.destroy_image(sampled);
                Err(error)
            }
        }
    }

    /// The point/clamp sampler of slot 0 (RFC 0005 section 4.2).
    fn sampler(device: &ash::Device) -> anyhow::Result<vk::Sampler> {
        let desc = SamplerDescEx::from_legacy(&SamplerDesc {
            filter: Filter::Nearest,
            mip_filter: Filter::Nearest,
            address_u: AddressMode::Clamp,
            address_v: AddressMode::Clamp,
            address_w: AddressMode::Clamp,
            ..SamplerDesc::default()
        });
        let info = sampler_info(&desc).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        Ok(unsafe { device.create_sampler(&info, None) }?)
    }

    /// Clear both images to zero and move them to the layouts their
    /// descriptors name, in one submission that is waited on.
    fn clear(context: &Context, sampled: &Image, storage: &Image) -> anyhow::Result<()> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let device = &context.device;
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(context.family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        let recorded = (|| -> anyhow::Result<()> {
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0];
            unsafe {
                device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let to_clear: Vec<_> = [sampled, storage]
                    .iter()
                    .map(|image| {
                        image_barrier(
                            image.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            S::NONE,
                            A::NONE,
                            S::CLEAR,
                            A::TRANSFER_WRITE,
                        )
                    })
                    .collect();
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_clear),
                );
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1);
                for image in [sampled, storage] {
                    device.cmd_clear_color_image(
                        cmd,
                        image.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [0.0; 4] },
                        &[range],
                    );
                }
                let to_use = [
                    image_barrier(
                        sampled.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        S::CLEAR,
                        A::TRANSFER_WRITE,
                        S::ALL_COMMANDS,
                        A::MEMORY_READ,
                    ),
                    image_barrier(
                        storage.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        S::CLEAR,
                        A::TRANSFER_WRITE,
                        S::ALL_COMMANDS,
                        A::MEMORY_READ | A::MEMORY_WRITE,
                    ),
                ];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_use),
                );
                device.end_command_buffer(cmd)?;
                let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = vk::SubmitInfo2::default().command_buffer_infos(&buffers);
                device.queue_submit2(context.queue, &[submit], vk::Fence::null())?;
                device.queue_wait_idle(context.queue)?;
            }
            Ok(())
        })();
        unsafe { device.destroy_command_pool(pool, None) };
        recorded
    }

    fn destroy(self, device: &ash::Device, allocator: &Allocator, ledger: &MemoryLedger) {
        ledger.record_samplers_destroyed(1);
        unsafe { device.destroy_sampler(self.sampler, None) };
        allocator.destroy_image(self.storage);
        allocator.destroy_image(self.sampled);
    }
}

/// Destroy `sampler`, and stop counting it against the device's number of
/// custom-border-colour samplers when it was one (RFC 0012 section 14.2).
fn destroy_sampler(
    device: &ash::Device,
    custom: &RefCell<CustomBorders<vk::Sampler>>,
    ledger: &MemoryLedger,
    sampler: vk::Sampler,
) {
    custom.borrow_mut().destroyed(sampler);
    ledger.record_samplers_destroyed(1);
    unsafe { device.destroy_sampler(sampler, None) };
}

/// A sampler for `desc` written into sampler `slot` of the heap; nothing is
/// left behind when the write fails. `custom` counts the set's live
/// custom-colour samplers against their limit: a description whose border is a
/// custom colour (after canonicalisation) that would pass it is refused with
/// `Unsupported("custom border colour samplers exhausted")` before anything is
/// created (RFC 0012 section 14.2, P5). The caller has collected the
/// retirements that are due by then.
#[allow(clippy::too_many_arguments)]
fn write_sampler(
    device: &ash::Device,
    fixed: &mut FixedTextureSet,
    custom: &RefCell<CustomBorders<vk::Sampler>>,
    ledger: &MemoryLedger,
    desc: &SamplerDescEx,
    slot: u32,
    mutable_comparison_samplers: bool,
) -> GpuResult<vk::Sampler> {
    if desc.compare.is_some() && !mutable_comparison_samplers {
        return Err(GpuError::Unsupported("mutable comparison samplers"));
    }
    let is_custom = custom_border_info(desc).is_some();
    if is_custom {
        custom.borrow().admit()?;
    }
    let mut reduction = reduction_info(desc)?;
    let mut border = custom_border_info(desc);
    let mut info = sampler_info(desc)?;
    if let Some(reduction) = reduction.as_mut() {
        info = info.push_next(reduction);
    }
    if let Some(border) = border.as_mut() {
        info = info.push_next(border);
    }
    let sampler = unsafe { device.create_sampler(&info, None) }.map_err(vk_error)?;
    if fixed.write_sampler(device, slot, sampler).is_err() {
        unsafe { device.destroy_sampler(sampler, None) };
        return Err(GpuError::Unsupported("sampler slots exhausted"));
    }
    if is_custom {
        custom.borrow_mut().created(sampler);
    }
    ledger.record_samplers_created(1);
    Ok(sampler)
}

fn filter_mode(filter: Filter) -> vk::Filter {
    match filter {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

fn mipmap_mode(filter: Filter) -> vk::SamplerMipmapMode {
    match filter {
        Filter::Nearest => vk::SamplerMipmapMode::NEAREST,
        Filter::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

/// The Vulkan border colour of `border` after canonicalisation: a built-in
/// colour, or `FLOAT_CUSTOM_EXT` whose value [`custom_border_info`] chains.
/// A border this host does not know is refused by the name `check_sampler`
/// uses, so that no path can build a sampler with a colour it cannot name.
fn border_color(border: SamplerBorder) -> GpuResult<vk::BorderColor> {
    match border.canonical() {
        SamplerBorder::TransparentBlack => Ok(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
        SamplerBorder::OpaqueBlack => Ok(vk::BorderColor::FLOAT_OPAQUE_BLACK),
        SamplerBorder::OpaqueWhite => Ok(vk::BorderColor::FLOAT_OPAQUE_WHITE),
        SamplerBorder::CustomFloat(_) => Ok(vk::BorderColor::FLOAT_CUSTOM_EXT),
        _ => Err(GpuError::Unsupported("sampler custom border colour")),
    }
}

/// The `pNext` struct of a custom border colour (RFC 0012 section 16), which
/// `sampler_info` leaves off: `None` for a built-in colour (including a
/// custom one equal to a built-in by value, which `canonical` replaces),
/// otherwise the value with `VK_FORMAT_UNDEFINED`, because a sampler meets its
/// image at run time (`customBorderColorWithoutFormat`). The caller chains it
/// onto the create info it owns.
pub(crate) fn custom_border_info(
    desc: &SamplerDescEx,
) -> Option<vk::SamplerCustomBorderColorCreateInfoEXT<'static>> {
    match desc.border.canonical() {
        SamplerBorder::CustomFloat(bits) => {
            let float32 = bits.map(f32::from_bits);
            Some(
                vk::SamplerCustomBorderColorCreateInfoEXT::default()
                    .custom_border_color(vk::ClearColorValue { float32 })
                    .format(vk::Format::UNDEFINED),
            )
        }
        _ => None,
    }
}

fn address_mode(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
        AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        // `samplerMirrorClampToEdge` (#274): `check_sampler` refuses the mode
        // before a sampler is made on a device without the feature.
        AddressMode::MirrorOnce => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
    }
}

/// The Vulkan reduction mode of a neutral one (RFC 0012 section 16). The
/// `check_sampler` row P3 refuses `Min`/`Max` on a device without
/// `Features::sampler_reduction` before a sampler is made; a mode this host
/// does not know is refused here by the same name.
fn reduction_mode(reduction: SamplerReduction) -> GpuResult<vk::SamplerReductionMode> {
    match reduction {
        SamplerReduction::WeightedAverage => Ok(vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        SamplerReduction::Min => Ok(vk::SamplerReductionMode::MIN),
        SamplerReduction::Max => Ok(vk::SamplerReductionMode::MAX),
        _ => Err(GpuError::Unsupported("sampler reduction")),
    }
}

/// The `pNext` struct of a sampler's reduction mode, which `sampler_info`
/// leaves off: `None` for the default weighted average (the chain is then
/// empty), otherwise the struct the caller chains onto the create info it
/// owns (an ash `push_next` borrows it).
pub(crate) fn reduction_info(
    desc: &SamplerDescEx,
) -> GpuResult<Option<vk::SamplerReductionModeCreateInfo<'static>>> {
    Ok(match reduction_mode(desc.reduction)? {
        vk::SamplerReductionMode::WEIGHTED_AVERAGE => None,
        mode => Some(vk::SamplerReductionModeCreateInfo::default().reduction_mode(mode)),
    })
}

/// The `VkSampler` of a description `check_sampler` accepted: `min_filter`
/// and `mag_filter` for minification and magnification, `mip_filter` for
/// mipmaps, optional anisotropy, optional comparison, and the built-in
/// border colour (`FLOAT_CUSTOM_EXT` for a custom one). The reduction mode
/// and the custom colour's value are not in this struct's chain: see
/// [`reduction_info`] and [`custom_border_info`].
pub(crate) fn sampler_info(desc: &SamplerDescEx) -> GpuResult<vk::SamplerCreateInfo<'static>> {
    let (compare_enable, compare) = match desc.compare {
        Some(op) => (true, compare_op(op)),
        None => (false, vk::CompareOp::NEVER),
    };
    Ok(vk::SamplerCreateInfo::default()
        .mag_filter(filter_mode(desc.mag_filter))
        .min_filter(filter_mode(desc.min_filter))
        .mipmap_mode(mipmap_mode(desc.mip_filter))
        .address_mode_u(address_mode(desc.address_u))
        .address_mode_v(address_mode(desc.address_v))
        .address_mode_w(address_mode(desc.address_w))
        .mip_lod_bias(desc.mip_lod_bias)
        .anisotropy_enable(desc.max_anisotropy > 1)
        .max_anisotropy(desc.max_anisotropy as f32)
        .compare_enable(compare_enable)
        .compare_op(compare)
        .min_lod(desc.min_lod)
        .max_lod(desc.max_lod)
        .border_color(border_color(desc.border)?))
}

/// One shader module and its entry point. The module lives as long as this,
/// which is to the end of the pipeline creation that reads it.
struct Stage<'a> {
    /// `None` where the SPIR-V is chained into the stage instead.
    module: Option<ScopedShaderModule<'a>>,
    words: &'a [u32],
    name: CString,
}

impl<'a> Stage<'a> {
    fn module(&self) -> vk::ShaderModule {
        self.module
            .as_ref()
            .map_or(vk::ShaderModule::null(), ScopedShaderModule::handle)
    }

    /// What to chain into the stage where there is no module.
    fn code(&self) -> Option<vk::ShaderModuleCreateInfo<'a>> {
        self.module
            .is_none()
            .then(|| vk::ShaderModuleCreateInfo::default().code(self.words))
    }
}

use super::metrics::{MetricStage, PipelineKind, PipelineMetrics, ScopedShaderModule};

fn stage<'a>(
    device: &'a ash::Device,
    words: &'a [u32],
    entry_point: &str,
    metric_stage: MetricStage,
    metrics: Option<&PipelineMetrics>,
    maker: &PipelineMaker,
) -> GpuResult<Stage<'a>> {
    let name =
        CString::new(entry_point).map_err(|_| GpuError::InvalidArgument("shader entry point"))?;
    let module = if maker.inline_shaders() {
        None
    } else {
        maker.module_created();
        Some(ScopedShaderModule::create(
            device,
            words,
            metric_stage,
            metrics,
        )?)
    };
    Ok(Stage {
        module,
        words,
        name,
    })
}

/// A layout whose push range serves `stages`: the device's
/// [`Features::pipeline_stages`](crate::context::Features::pipeline_stages),
/// every `ShaderStage` this host builds, so one push serves a whole pipeline
/// (RFC 0008 section 2.2; the mesh stage joins where the device enabled it,
/// RFC 0014 section 7.2).
fn pipeline_layout(
    device: &ash::Device,
    cache: &PipelineLayoutCache,
    stages: vk::ShaderStageFlags,
    push_bytes: u32,
    set: Option<vk::DescriptorSetLayout>,
    metrics: Option<&PipelineMetrics>,
) -> GpuResult<vk::PipelineLayout> {
    // Lock-scope note: `PipelineLayoutCache` is held across
    // `vkCreatePipelineLayout` on a cache miss only, so distinct first-time
    // layouts serialize briefly against each other. The lock is always released
    // before returning and never spans any `vkCreate*Pipelines` call.
    let mut layouts = cache.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(&layout) = layouts.get(&(stages, push_bytes, set)) {
        return Ok(layout);
    }
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(stages)
        .offset(0)
        .size(push_bytes)];
    let sets: Vec<_> = set.into_iter().collect();
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&sets)
        .push_constant_ranges(&ranges);
    let started = metrics.map(PipelineMetrics::start_timer);
    let layout = unsafe { device.create_pipeline_layout(&info, None) }.map_err(vk_error)?;
    if let (Some(metrics), Some(started)) = (metrics, started) {
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        metrics.record_pipeline_layout_create(elapsed_ns);
    }
    layouts.insert((stages, push_bytes, set), layout);
    Ok(layout)
}

/// The key of a shared pipeline layout: its push range's stages and size, and
/// the texture set's layout when a module declares set 0.
pub(crate) type PipelineLayoutKey = (vk::ShaderStageFlags, u32, Option<vk::DescriptorSetLayout>);

/// Pipeline layouts shared by every pipeline of the same key (a leaf lock).
/// On a cache miss, the mutex stays held across `vkCreatePipelineLayout` so
/// distinct first-time layouts serialize briefly against each other, but it is
/// released before any `vkCreate*Pipelines` call. A layout outlives the
/// pipelines made with it: it is destroyed once, by [`drain_pipeline_layouts`],
/// when the host drops.
pub(crate) type PipelineLayoutCache = Mutex<HashMap<PipelineLayoutKey, vk::PipelineLayout>>;

/// Destroy every cached layout. The caller has released every pipeline.
pub(crate) fn drain_pipeline_layouts(cache: &mut PipelineLayoutCache, device: &ash::Device) {
    let layouts = cache.get_mut().unwrap_or_else(|poison| poison.into_inner());
    for (_, layout) in layouts.drain() {
        unsafe { device.destroy_pipeline_layout(layout, None) };
    }
}

fn flags(descriptor_buffer: bool) -> vk::PipelineCreateFlags {
    if descriptor_buffer {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// The `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` to chain for
/// `plan`: `Some(width)` for an explicit plan (`SubgroupSizeMode::Explicit`)
/// and `None` for default-width fallback (RFC 0024), so every pipeline creator
/// selects the chain from the same pure decision.
pub(crate) fn required_size_info(
    plan: SubgroupSizePlan,
) -> Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>> {
    plan.required_size_width().map(|width| {
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(width)
    })
}

/// The stage flags for a graphics pipeline's first stage. Only a mesh stage
/// with a requested subgroup width sets `REQUIRE_FULL_SUBGROUPS`, in both
/// explicit and default-width fallback modes (RFC 0024); vertex never sets it
/// (`VUID-VkPipelineShaderStageCreateInfo-flags-08988`), and the fragment
/// stage never calls this helper.
pub(crate) fn subgroup_stage_flags(
    is_mesh: bool,
    plan: Option<SubgroupSizePlan>,
) -> vk::PipelineShaderStageCreateFlags {
    if is_mesh && plan.is_some() {
        vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
    } else {
        vk::PipelineShaderStageCreateFlags::empty()
    }
}

/// A compute pipeline over `words` with a layout of `push_bytes` and, when
/// the module declares it, the texture set's layout `set`. When
/// `subgroup_plan` is explicit, chains
/// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` without setting
/// `REQUIRE_FULL_SUBGROUPS_BIT`; in default-width fallback (RFC 0024) the
/// structure is omitted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_compute(
    device: &ash::Device,
    maker: &PipelineMaker,
    layouts: &PipelineLayoutCache,
    stages: vk::ShaderStageFlags,
    words: &[u32],
    entry_point: &str,
    push_bytes: u32,
    set: Option<vk::DescriptorSetLayout>,
    descriptor_buffer: bool,
    subgroup_plan: Option<SubgroupSizePlan>,
    metrics: Option<&PipelineMetrics>,
    on_device_lost: &dyn Fn(),
) -> GpuResult<VkPipeline> {
    let shader = stage(
        device,
        words,
        entry_point,
        MetricStage::Compute,
        metrics,
        maker,
    )?;
    let layout =
        pipeline_layout(device, layouts, stages, push_bytes, set, metrics).map_err(|err| {
            if err == GpuError::DeviceLost {
                on_device_lost();
            }
            err
        })?;
    maker.note_layout(
        layout,
        LayoutShape {
            stages,
            push_bytes,
            texture_set: set.is_some(),
        },
    );
    let mut required_size = subgroup_plan.and_then(required_size_info);
    let mut code = shader.code();
    let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader.module())
        .name(&shader.name);
    if let Some(required_size) = required_size.as_mut() {
        stage_info = stage_info.push_next(required_size);
    }
    if let Some(code) = code.as_mut() {
        stage_info = stage_info.push_next(code);
    }
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut feedback_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let mut info = vk::ComputePipelineCreateInfo::default()
        .flags(flags(descriptor_buffer))
        .stage(stage_info)
        .layout(layout);
    if metrics.is_some() {
        info = info.push_next(&mut feedback_info);
    }
    // No host or cache lock is held across `vkCreateComputePipelines`.
    let guard = metrics.map(|m| m.begin_vk_create(PipelineKind::Compute));
    let created = maker.create(device, &info);
    // End the guard immediately after the driver call returns, before feedback processing.
    if let Some(guard) = guard {
        guard.finish(created.is_ok());
    }
    if let Some(metrics) = metrics {
        if created.is_ok() {
            metrics.record_pipeline_feedback(PipelineKind::Compute, &feedback);
        }
    }
    if let Err(vk::Result::ERROR_DEVICE_LOST) = &created {
        on_device_lost();
    }
    drop(shader);
    match created {
        Ok(pipeline) => Ok(VkPipeline {
            pipeline,
            layout,
            texture_set: set.is_some(),
            outputs: None,
            variants: Vec::new(),
            blends: Vec::new(),
            mesh: false,
            stencil: false,
            depth_bounds: false,
            blend_constants: false,
        }),
        Err(result) => Err(vk_error(result)),
    }
}

/// A graphics pipeline's dynamic state: viewports/scissors always, plus vertex
/// strides when reading bindings, stencil reference, depth bounds, and blend
/// constants only when the pipeline uses them.
pub(crate) fn graphics_dynamic_states(state: &GraphicsState) -> Vec<vk::DynamicState> {
    let mut states = vec![
        vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR_WITH_COUNT,
    ];
    if !state.bindings.is_empty() {
        states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    if state.stencil.is_some() {
        states.push(vk::DynamicState::STENCIL_REFERENCE);
    }
    if state.depth_bounds_test {
        states.push(vk::DynamicState::DEPTH_BOUNDS);
    }
    if state.uses_blend_constants {
        states.push(vk::DynamicState::BLEND_CONSTANTS);
    }
    states
}

/// The first programmable stage of a graphics pipeline: the vertex stage, or
/// (RFC 0014 section 7.3) the mesh stage in its place.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FirstStage<'a> {
    /// The vertex stage. When `subgroup_size` is `Some(plan)` an explicit plan
    /// chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` without
    /// `REQUIRE_FULL_SUBGROUPS`
    /// (`VUID-VkPipelineShaderStageCreateInfo-flags-08988`); a
    /// default-width fallback plan omits the structure.
    Vertex {
        words: &'a [u32],
        entry_point: &'a str,
        subgroup_size: Option<SubgroupSizePlan>,
    },
    /// The mesh stage has no vertex input or input assembly. When
    /// `subgroup_size` is `Some(plan)` the stage carries
    /// `REQUIRE_FULL_SUBGROUPS` (both explicit and default-width fallback) and
    /// an explicit plan chains a required subgroup size of `plan.width`
    /// (section 7.3 row 8, already checked by [`super::mesh`]).
    Mesh {
        words: &'a [u32],
        entry_point: &'a str,
        subgroup_size: Option<SubgroupSizePlan>,
    },
}

/// A graphics pipeline for dynamic rendering, one Vulkan pipeline per
/// `variants` entry (RFC 0011 section 6.5) over one layout, with the first
/// stage's words and entry point and the fragment stage's entry point (each
/// variant has its own words); its draws are checked against `outputs`.
/// `variants` is not empty.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_graphics(
    device: &ash::Device,
    maker: &PipelineMaker,
    layouts: &PipelineLayoutCache,
    stages: vk::ShaderStageFlags,
    variants: &[VariantSpec<'_>],
    first: FirstStage<'_>,
    geometry: Option<&RectListStage>,
    fragment_entry: &str,
    fragment_subgroup_size: Option<SubgroupSizePlan>,
    push_bytes: u32,
    set: Option<vk::DescriptorSetLayout>,
    descriptor_buffer: bool,
    outputs: Outputs,
    blends: Vec<bool>,
    metrics: Option<&PipelineMetrics>,
    on_device_lost: &dyn Fn(),
) -> GpuResult<VkPipeline> {
    let (words, entry_point, head_metric_stage) = match first {
        FirstStage::Vertex {
            words, entry_point, ..
        } => (words, entry_point, MetricStage::Vertex),
        FirstStage::Mesh {
            words, entry_point, ..
        } => (words, entry_point, MetricStage::Mesh),
    };
    let head = stage(
        device,
        words,
        entry_point,
        head_metric_stage,
        metrics,
        maker,
    )?;
    let layout =
        pipeline_layout(device, layouts, stages, push_bytes, set, metrics).map_err(|err| {
            if err == GpuError::DeviceLost {
                on_device_lost();
            }
            err
        })?;
    maker.note_layout(
        layout,
        LayoutShape {
            stages,
            push_bytes,
            texture_set: set.is_some(),
        },
    );
    let mut created: Vec<Variant> = Vec::with_capacity(variants.len());
    let mut failed = None;
    for variant in variants {
        match create_variant(
            device,
            maker,
            variant,
            &head,
            first,
            geometry,
            fragment_entry,
            fragment_subgroup_size,
            layout,
            descriptor_buffer,
            metrics,
            on_device_lost,
        ) {
            Ok(pipeline) => created.push(Variant {
                paths: variant.paths.clone(),
                pipeline,
                fragment: variant.wrapped.then(|| variant.fragment.to_vec()),
            }),
            Err(error) => {
                if error == GpuError::DeviceLost {
                    on_device_lost();
                }
                failed = Some(error);
                break;
            }
        }
    }
    drop(head);
    if let Some(error) = failed {
        for variant in created {
            unsafe { device.destroy_pipeline(variant.pipeline, None) };
        }
        return Err(error);
    }
    Ok(VkPipeline {
        pipeline: created[0].pipeline,
        layout,
        texture_set: set.is_some(),
        outputs: Some(outputs),
        variants: created,
        blends,
        mesh: matches!(first, FirstStage::Mesh { .. }),
        // Every variant of one description has the same stencil state.
        stencil: variants[0].state.stencil.is_some(),
        // And the same depth bounds test.
        depth_bounds: variants[0].state.depth_bounds_test,
        blend_constants: variants[0].state.uses_blend_constants,
    })
}

/// Translate one attachment's optional [`VulkanBlend`] and its write mask
/// into a Vulkan colour-blend attachment state with separate colour and
/// alpha equations. An empty `write_mask` is allowed: the attachment is
/// written by nothing.
pub(crate) fn color_blend_attachment(
    blend: Option<VulkanBlend>,
    write_mask: vk::ColorComponentFlags,
) -> vk::PipelineColorBlendAttachmentState {
    let attachment = vk::PipelineColorBlendAttachmentState::default().color_write_mask(write_mask);
    match blend {
        Some(blend) => attachment
            .blend_enable(true)
            .src_color_blend_factor(blend.src_color)
            .dst_color_blend_factor(blend.dst_color)
            .color_blend_op(blend.color_op)
            .src_alpha_blend_factor(blend.src_alpha)
            .dst_alpha_blend_factor(blend.dst_alpha)
            .alpha_blend_op(blend.alpha_op),
        None => attachment,
    }
}

/// `state`'s depth and stencil test. The reference of both faces is dynamic
/// (a draw sets it, RFC 0009's `set_stencil_reference`), so one pipeline
/// serves every reference; a state with no stencil test leaves
/// `stencilTestEnable` false and both faces zeroed, as before. The depth
/// bounds range is dynamic the same way (`set_depth_bounds`), so the static
/// range here is the whole `[0.0, 1.0]` a draw records until it sets its
/// own, and a state with no bounds test leaves `depthBoundsTestEnable`
/// false.
pub(crate) fn depth_stencil_info(
    state: &GraphicsState,
) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(state.depth_test)
        .depth_write_enable(state.depth_write)
        .depth_compare_op(state.depth_compare)
        .depth_bounds_test_enable(state.depth_bounds_test)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    match &state.stencil {
        Some(stencil) => depth
            .stencil_test_enable(true)
            .front(stencil.op_state(stencil.front))
            .back(stencil.op_state(stencil.back)),
        None => depth,
    }
}

/// `state`'s conservative rasterization, chained to the rasterization
/// state: overestimate mode with no extra size past the device's base
/// `primitiveOverestimationSize`, or `None` for the exact rules (a pipeline
/// with no such struct is created exactly as before the extension was
/// enabled).
pub(crate) fn conservative_info(
    state: &GraphicsState,
) -> Option<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static>> {
    state.conservative_overestimate.then(|| {
        vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
            .extra_primitive_overestimation_size(0.0)
    })
}

/// One variant's Vulkan pipeline: its own fragment module over the shared
/// first stage (`head`, built from `first`) and layout.
#[allow(clippy::too_many_arguments)]
fn create_variant(
    device: &ash::Device,
    maker: &PipelineMaker,
    variant: &VariantSpec<'_>,
    head: &Stage<'_>,
    first: FirstStage<'_>,
    geometry: Option<&RectListStage>,
    fragment_entry: &str,
    fragment_subgroup_size: Option<SubgroupSizePlan>,
    layout: vk::PipelineLayout,
    descriptor_buffer: bool,
    metrics: Option<&PipelineMetrics>,
    on_device_lost: &dyn Fn(),
) -> GpuResult<vk::Pipeline> {
    let state = &variant.state;
    let frag_stage = if variant.wrapped {
        MetricStage::FragmentA8Wrapper
    } else {
        MetricStage::Fragment
    };
    let fragment = stage(
        device,
        variant.fragment,
        fragment_entry,
        frag_stage,
        metrics,
        maker,
    )?;
    let head_plan = match first {
        FirstStage::Vertex { subgroup_size, .. } | FirstStage::Mesh { subgroup_size, .. } => {
            subgroup_size
        }
    };
    let mut head_req_size = head_plan.and_then(required_size_info);
    // RFC 0024: REQUIRE_FULL_SUBGROUPS is set whenever a mesh width is
    // requested, in explicit mode and in default-width fallback (where
    // VUID-...-flags-02759 requires X to be a multiple of the default width).
    let head_flags = subgroup_stage_flags(matches!(first, FirstStage::Mesh { .. }), head_plan);
    let head_stage = match first {
        FirstStage::Vertex { .. } => vk::ShaderStageFlags::VERTEX,
        FirstStage::Mesh { .. } => vk::ShaderStageFlags::MESH_EXT,
    };
    let mut head_code = head.code();
    let mut head_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(head_stage)
        .module(head.module())
        .name(&head.name)
        .flags(head_flags);
    if let Some(req) = head_req_size.as_mut() {
        head_info = head_info.push_next(req);
    }
    if let Some(code) = head_code.as_mut() {
        head_info = head_info.push_next(code);
    }

    let mut frag_req_size = fragment_subgroup_size.and_then(required_size_info);
    // VUID-VkPipelineShaderStageCreateInfo-flags-08988:
    // NEVER set REQUIRE_FULL_SUBGROUPS on FRAGMENT.
    let mut frag_code = fragment.code();
    let mut frag_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::FRAGMENT)
        .module(fragment.module())
        .name(&fragment.name);
    if let Some(req) = frag_req_size.as_mut() {
        frag_info = frag_info.push_next(req);
    }
    if let Some(code) = frag_code.as_mut() {
        frag_info = frag_info.push_next(code);
    }
    let mut geometry_code = match geometry {
        Some(RectListStage::Code(words)) => Some(vk::ShaderModuleCreateInfo::default().code(words)),
        _ => None,
    };
    let mut stages = Vec::with_capacity(if geometry.is_some() { 3 } else { 2 });
    stages.push(head_info);
    if let Some(geometry) = geometry {
        let mut info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::GEOMETRY)
            .name(c"main");
        if let RectListStage::Module(module) = geometry {
            info = info.module(*module);
        }
        if let Some(code) = geometry_code.as_mut() {
            info = info.push_next(code);
        }
        stages.push(info);
    }
    stages.push(frag_info);
    // The stride is dynamic state, so the description's 0 is never used.
    let bindings: Vec<_> = state
        .bindings
        .iter()
        .zip(&state.binding_rates)
        .map(
            |(&binding, &input_rate)| vk::VertexInputBindingDescription {
                binding,
                stride: 0,
                input_rate,
            },
        )
        .collect();
    let attributes: Vec<_> = state
        .attributes
        .iter()
        .map(|attribute| vk::VertexInputAttributeDescription {
            location: attribute.location,
            binding: attribute.binding,
            format: attribute.format,
            offset: attribute.offset,
        })
        .collect();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(state.topology);
    // Counts and rectangles come with `*_WITH_COUNT` dynamic state.
    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(state.depth_clamp)
        .polygon_mode(state.polygon_mode)
        .cull_mode(state.cull_mode)
        .front_face(state.front_face)
        .depth_bias_enable(state.depth_bias != DepthBias::NONE)
        .depth_bias_constant_factor(state.depth_bias.constant_factor)
        .depth_bias_clamp(state.depth_bias.clamp)
        .depth_bias_slope_factor(state.depth_bias.slope_factor)
        .line_width(1.0);
    // Conservative rasterization is chained to the rasterization state, and
    // only on a pipeline that asks for it: every other pipeline is created
    // exactly as without the extension.
    let mut conservative = conservative_info(state);
    if let Some(conservative) = conservative.as_mut() {
        raster = raster.push_next(conservative);
    }
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(state.samples);
    let depth = depth_stencil_info(state);
    let blends: Vec<_> = state
        .targets
        .iter()
        .map(|target| color_blend_attachment(target.blend, target.write_mask))
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
    let dynamic_states = graphics_dynamic_states(state);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let formats: Vec<_> = state.targets.iter().map(|target| target.format).collect();
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(state.depth_format)
        .stencil_attachment_format(state.stencil_format);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags(descriptor_buffer))
        .stages(&stages);
    // A mesh pipeline has no vertex input or input assembly: neither is
    // given.
    if matches!(first, FirstStage::Vertex { .. }) {
        info = info
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly);
    }
    let mut info = info
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut feedback_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    if metrics.is_some() {
        info = info.push_next(&mut feedback_info);
    }
    let is_mesh = matches!(first, FirstStage::Mesh { .. });
    let kind = if is_mesh {
        PipelineKind::Mesh
    } else {
        PipelineKind::Graphics
    };
    // No host or cache lock is held across `vkCreateGraphicsPipelines`.
    let guard = metrics.map(|m| m.begin_vk_create(kind));
    let created = maker.create(device, &info);
    // End the guard immediately after the driver call returns, before feedback processing.
    if let Some(guard) = guard {
        guard.finish(created.is_ok());
    }
    if let Some(metrics) = metrics {
        if created.is_ok() {
            metrics.record_pipeline_feedback(kind, &feedback);
        }
    }
    if let Err(vk::Result::ERROR_DEVICE_LOST) = &created {
        on_device_lost();
    }
    drop(fragment);
    created.map_err(vk_error)
}

#[cfg(target_endian = "little")]
fn with_le_bytes<R>(words: &[u32], f: impl FnOnce(&[u8]) -> R) -> R {
    // SAFETY: `words` is a valid slice of `u32`, `u8` has alignment 1 and no
    // invalid bit patterns, and on little-endian targets each `u32`'s
    // in-memory representation equals `to_le_bytes()`.
    let bytes = unsafe {
        std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
    };
    f(bytes)
}

#[cfg(not(target_endian = "little"))]
fn with_le_bytes<R>(words: &[u32], f: impl FnOnce(&[u8]) -> R) -> R {
    const STACK_WORDS: usize = 64;
    if words.len() <= STACK_WORDS {
        let mut buf = [0u8; STACK_WORDS * 4];
        for (dst, &word) in buf.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        f(&buf[..words.len() * 4])
    } else {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        f(&bytes)
    }
}

/// Push `words`, the shadow's dwords from `first`, through `layout`.
pub(crate) fn push(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    first: usize,
    words: &[u32],
) {
    if words.is_empty() {
        return;
    }
    with_le_bytes(words, |bytes| unsafe {
        device.cmd_push_constants(cmd, layout, stages, 4 * first as u32, bytes);
    });
}

/// Host-owned compute pipeline that copies `[0..min(*count_addr, max_count))`
/// from `src_addr` (stride `stride`) into tightly packed 12-byte records in
/// `dst_addr` and writes `(0, 0, 0)` for trailing slots `[eff..max_count)` so the
/// caller's argument buffer is never mutated.
pub(crate) struct ClampDispatchPipeline {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
}

impl ClampDispatchPipeline {
    /// Make the clamp compute pipeline.
    pub(crate) fn create(
        device: &ash::Device,
        maker: &PipelineMaker,
        descriptor_buffer: bool,
        metrics: Option<&PipelineMetrics>,
        on_device_lost: &dyn Fn(),
    ) -> GpuResult<Self> {
        let words = clamp_dispatch_spirv();
        let shader = stage(
            device,
            &words,
            "main",
            MetricStage::Internal,
            metrics,
            maker,
        )?;
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let layout =
            unsafe { device.create_pipeline_layout(&layout_info, None) }.map_err(|err| {
                if err == vk::Result::ERROR_DEVICE_LOST {
                    on_device_lost();
                }
                vk_error(err)
            })?;
        maker.note_layout(
            layout,
            LayoutShape {
                stages: vk::ShaderStageFlags::COMPUTE,
                push_bytes: 32,
                texture_set: false,
            },
        );
        let mut code = shader.code();
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader.module())
            .name(&shader.name);
        if let Some(code) = code.as_mut() {
            stage_info = stage_info.push_next(code);
        }
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback);
        let mut info = vk::ComputePipelineCreateInfo::default()
            .flags(flags(descriptor_buffer))
            .stage(stage_info)
            .layout(layout);
        if metrics.is_some() {
            info = info.push_next(&mut feedback_info);
        }
        // Internal clamp dispatch pipeline counts under `PipelineKind::Compute`.
        // Lock scope: the caller in `record_draw.rs` holds the leaf
        // `clamp_dispatch` mutex across this one-time lazy init (so concurrent
        // first-time indirect draws initialize it once). No `roots`,
        // `module_cache` or `pipeline_layouts` lock is
        // held here.
        let guard = metrics.map(|m| m.begin_vk_create(PipelineKind::Compute));
        let created = maker.create(device, &info);
        // End the guard immediately after the driver call returns, before feedback processing.
        if let Some(guard) = guard {
            guard.finish(created.is_ok());
        }
        if let Some(metrics) = metrics {
            if created.is_ok() {
                metrics.record_pipeline_feedback(PipelineKind::Compute, &feedback);
            }
        }
        if let Err(vk::Result::ERROR_DEVICE_LOST) = &created {
            on_device_lost();
        }
        drop(shader);
        match created {
            Ok(pipeline) => Ok(Self { pipeline, layout }),
            Err(result) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                Err(vk_error(result))
            }
        }
    }

    /// Record the clamp pass reading `src_address` and writing tightly packed
    /// 12-byte commands to `dst_address` for `max_count` slots (`LocalSize = 64`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        count_address: u64,
        src_address: u64,
        dst_address: u64,
        stride: u32,
        max_count: u32,
    ) {
        let params: [u32; 8] = [
            count_address as u32,
            (count_address >> 32) as u32,
            src_address as u32,
            (src_address >> 32) as u32,
            dst_address as u32,
            (dst_address >> 32) as u32,
            stride,
            max_count,
        ];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            push(
                device,
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &params,
            );
            device.cmd_dispatch(cmd, max_count.div_ceil(64), 1, 1);
        }
    }

    pub(crate) fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Pure 32-bit SPIR-V 1.5 compute shader (`PhysicalStorageBufferAddresses`,
/// `LocalSize 64 1 1`) that copies `[0..min(*count, max))` from `src_addr`
/// (`stride`) to tightly packed 12-byte commands at `dst_addr`, zeroing the rest.
pub(crate) fn clamp_dispatch_spirv() -> Vec<u32> {
    fn inst(w: &mut Vec<u32>, op: u32, args: &[u32]) {
        w.push((((args.len() + 1) as u32) << 16) | op);
        w.extend_from_slice(args);
    }
    fn pack_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    #[allow(clippy::too_many_arguments)]
    fn emit_offset_cmd_ptr(
        w: &mut Vec<u32>,
        next_id: &mut u32,
        u32_ty: u32,
        uvec2_ty: u32,
        pair_ty: u32,
        ptr_cmd_ty: u32,
        base_uv2: u32,
        index: u32,
        stride: u32,
    ) -> u32 {
        let mut id = || {
            let v = *next_id;
            *next_id += 1;
            v
        };
        let (mul, m_lo, m_hi, b_lo, b_hi, add, a_lo, carry, hi1, a_hi, uv2, ptr) = (
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
            id(),
        );
        inst(w, 151, &[pair_ty, mul, index, stride]); // OpUMulExtended
        inst(w, 81, &[u32_ty, m_lo, mul, 0]);
        inst(w, 81, &[u32_ty, m_hi, mul, 1]);
        inst(w, 81, &[u32_ty, b_lo, base_uv2, 0]);
        inst(w, 81, &[u32_ty, b_hi, base_uv2, 1]);
        inst(w, 149, &[pair_ty, add, b_lo, m_lo]); // OpIAddCarry
        inst(w, 81, &[u32_ty, a_lo, add, 0]);
        inst(w, 81, &[u32_ty, carry, add, 1]);
        inst(w, 128, &[u32_ty, hi1, b_hi, m_hi]); // OpIAdd
        inst(w, 128, &[u32_ty, a_hi, hi1, carry]);
        inst(w, 80, &[uvec2_ty, uv2, a_lo, a_hi]); // OpCompositeConstruct
        inst(w, 124, &[ptr_cmd_ty, ptr, uv2]); // OpBitcast
        ptr
    }

    let name_words = pack_str("main");
    let mut w = Vec::with_capacity(256);
    // SPIR-V 1.5 header (placeholder bound updated at end)
    w.extend_from_slice(&[0x0723_0203, 0x0001_0500, 0, 0, 0]);
    inst(&mut w, 17, &[1]); // Shader
    inst(&mut w, 17, &[5347]); // PhysicalStorageBufferAddresses
    inst(&mut w, 14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
    let mut ep = vec![5, 2];
    ep.extend_from_slice(&name_words);
    ep.extend_from_slice(&[3, 4]);
    inst(&mut w, 15, &ep);
    inst(&mut w, 16, &[2, 17, 64, 1, 1]); // LocalSize 64 1 1
    inst(&mut w, 71, &[3, 11, 28]); // BuiltIn GlobalInvocationId
                                    // push_struct: { uvec2 count_addr(0), uvec2 src_addr(8), uvec2 dst_addr(16), u32 stride(24), u32 max_count(28) }
    inst(&mut w, 71, &[10, 2]);
    inst(&mut w, 72, &[10, 0, 35, 0]);
    inst(&mut w, 72, &[10, 1, 35, 8]);
    inst(&mut w, 72, &[10, 2, 35, 16]);
    inst(&mut w, 72, &[10, 3, 35, 24]);
    inst(&mut w, 72, &[10, 4, 35, 28]);
    // cmd_struct: { u32 x(0), u32 y(4), u32 z(8) }
    inst(&mut w, 71, &[11, 2]);
    inst(&mut w, 72, &[11, 0, 35, 0]);
    inst(&mut w, 72, &[11, 1, 35, 4]);
    inst(&mut w, 72, &[11, 2, 35, 8]);
    // Types
    inst(&mut w, 19, &[12]); // void
    inst(&mut w, 33, &[13, 12]); // fn() -> void
    inst(&mut w, 20, &[14]); // bool
    inst(&mut w, 21, &[15, 32, 0]); // u32
    inst(&mut w, 23, &[17, 15, 2]); // uvec2
    inst(&mut w, 23, &[18, 15, 3]); // uvec3
    inst(&mut w, 30, &[19, 15, 15]); // pair
    inst(&mut w, 30, &[10, 17, 17, 17, 15, 15]); // push_struct
    inst(&mut w, 30, &[11, 15, 15, 15]); // cmd_struct
                                         // Pointers
    inst(&mut w, 32, &[20, 1, 18]); // Input uvec3
    inst(&mut w, 32, &[21, 1, 15]); // Input u32
    inst(&mut w, 32, &[22, 9, 10]); // PushConstant push_struct
    inst(&mut w, 32, &[23, 9, 17]); // PushConstant uvec2
    inst(&mut w, 32, &[24, 9, 15]); // PushConstant u32
    inst(&mut w, 32, &[25, 5349, 15]); // PSB u32
    inst(&mut w, 32, &[26, 5349, 11]); // PSB cmd_struct
                                       // Constants
    inst(&mut w, 43, &[15, 27, 0]); // 0
    inst(&mut w, 43, &[15, 28, 1]); // 1
    inst(&mut w, 43, &[15, 29, 2]); // 2
    inst(&mut w, 43, &[15, 30, 3]); // 3
    inst(&mut w, 43, &[15, 31, 4]); // 4
    inst(&mut w, 43, &[15, 32, 12]); // 12 (packed DispatchIndirectCommand size)
                                     // Variables
    inst(&mut w, 59, &[20, 3, 1]); // gid_var
    inst(&mut w, 59, &[22, 4, 9]); // push_var

    let mut next_id = 33u32;
    let id = |next: &mut u32| {
        let v = *next;
        *next += 1;
        v
    };
    let entry_lbl = id(&mut next_id);
    let p_gid = id(&mut next_id);
    let gid_x = id(&mut next_id);
    let p_max = id(&mut next_id);
    let max_count = id(&mut next_id);
    let in_bounds = id(&mut next_id);
    let bounds_lbl = id(&mut next_id);
    let merge_end = id(&mut next_id);
    let p_cnt_addr = id(&mut next_id);
    let cnt_addr = id(&mut next_id);
    let p_cnt_psb = id(&mut next_id);
    let raw_count = id(&mut next_id);
    let lt_max = id(&mut next_id);
    let eff_count = id(&mut next_id);
    let p_dst_addr = id(&mut next_id);
    let dst_addr = id(&mut next_id);
    let copy_lbl = id(&mut next_id);
    let zero_lbl = id(&mut next_id);
    let merge_branch = id(&mut next_id);
    let in_range = id(&mut next_id);

    inst(&mut w, 54, &[12, 2, 0, 13]);
    inst(&mut w, 248, &[entry_lbl]);
    inst(&mut w, 65, &[21, p_gid, 3, 27]);
    inst(&mut w, 61, &[15, gid_x, p_gid]);
    inst(&mut w, 65, &[24, p_max, 4, 31]); // max_count = member 4
    inst(&mut w, 61, &[15, max_count, p_max]);
    inst(&mut w, 176, &[14, in_bounds, gid_x, max_count]);
    inst(&mut w, 247, &[merge_end, 0]);
    inst(&mut w, 250, &[in_bounds, bounds_lbl, merge_end]);

    inst(&mut w, 248, &[bounds_lbl]);
    inst(&mut w, 65, &[23, p_cnt_addr, 4, 27]); // count_addr = member 0
    inst(&mut w, 61, &[17, cnt_addr, p_cnt_addr]);
    inst(&mut w, 124, &[25, p_cnt_psb, cnt_addr]);
    inst(&mut w, 61, &[15, raw_count, p_cnt_psb, 2, 4]);
    inst(&mut w, 176, &[14, lt_max, raw_count, max_count]);
    inst(&mut w, 169, &[15, eff_count, lt_max, raw_count, max_count]);
    inst(&mut w, 65, &[23, p_dst_addr, 4, 29]); // dst_addr = member 2
    inst(&mut w, 61, &[17, dst_addr, p_dst_addr]);
    let dst_cmd = emit_offset_cmd_ptr(
        &mut w,
        &mut next_id,
        15,
        17,
        19,
        26,
        dst_addr,
        gid_x,
        32, // stride = 12
    );
    inst(&mut w, 176, &[14, in_range, gid_x, eff_count]);
    inst(&mut w, 247, &[merge_branch, 0]);
    inst(&mut w, 250, &[in_range, copy_lbl, zero_lbl]);

    // Copy branch: read from src_addr + gid.x * stride -> write dst_cmd
    inst(&mut w, 248, &[copy_lbl]);
    let (p_src_addr, src_addr, p_stride, stride) = (
        id(&mut next_id),
        id(&mut next_id),
        id(&mut next_id),
        id(&mut next_id),
    );
    inst(&mut w, 65, &[23, p_src_addr, 4, 28]); // src_addr = member 1
    inst(&mut w, 61, &[17, src_addr, p_src_addr]);
    inst(&mut w, 65, &[24, p_stride, 4, 30]); // stride = member 3
    inst(&mut w, 61, &[15, stride, p_stride]);
    let src_cmd = emit_offset_cmd_ptr(
        &mut w,
        &mut next_id,
        15,
        17,
        19,
        26,
        src_addr,
        gid_x,
        stride,
    );
    for member in [27, 28, 29] {
        let p_in = id(&mut next_id);
        let val = id(&mut next_id);
        let p_out = id(&mut next_id);
        inst(&mut w, 65, &[25, p_in, src_cmd, member]);
        inst(&mut w, 61, &[15, val, p_in, 2, 4]);
        inst(&mut w, 65, &[25, p_out, dst_cmd, member]);
        inst(&mut w, 62, &[p_out, val, 2, 4]);
    }
    inst(&mut w, 249, &[merge_branch]);

    // Zero branch: store (0, 0, 0) into dst_cmd
    inst(&mut w, 248, &[zero_lbl]);
    for member in [27, 28, 29] {
        let p_out = id(&mut next_id);
        inst(&mut w, 65, &[25, p_out, dst_cmd, member]);
        inst(&mut w, 62, &[p_out, 27, 2, 4]);
    }
    inst(&mut w, 249, &[merge_branch]);

    inst(&mut w, 248, &[merge_branch]);
    inst(&mut w, 249, &[merge_end]);
    inst(&mut w, 248, &[merge_end]);
    inst(&mut w, 253, &[]);
    inst(&mut w, 56, &[]);
    w[3] = next_id;
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::SubgroupSizeMode;

    #[test]
    fn with_le_bytes_matches_to_le_bytes() {
        let cases: &[&[u32]] = &[
            &[],
            &[0x0102_0304],
            &[0, 1, u32::MAX, 0xdead_beef, 0x1234_5678],
        ];
        for &words in cases {
            let expected: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            with_le_bytes(words, |actual| assert_eq!(actual, expected.as_slice()));
        }
        let large: Vec<u32> = (0..80).map(|i| i * 0x0101_0103).collect();
        let expected: Vec<u8> = large.iter().flat_map(|w| w.to_le_bytes()).collect();
        with_le_bytes(&large, |actual| assert_eq!(actual, expected.as_slice()));
    }

    #[test]
    fn required_size_info_chains_only_explicit_plans() {
        // The one helper every compute/vertex/fragment/mesh creator uses
        // selects the required-size structure from the plan's mode (RFC 0024).
        for (width, mode, chained) in [
            (32, SubgroupSizeMode::Explicit, Some(32)),
            (64, SubgroupSizeMode::Explicit, Some(64)),
            (32, SubgroupSizeMode::DefaultWidthFallback, None),
            (64, SubgroupSizeMode::DefaultWidthFallback, None),
        ] {
            let plan = SubgroupSizePlan { width, mode };
            let info = required_size_info(plan);
            assert_eq!(
                info.as_ref().map(|info| info.required_subgroup_size),
                chained,
                "{width} {mode:?}"
            );
            assert_eq!(plan.required_size_width(), chained, "{width} {mode:?}");
        }
    }

    #[test]
    fn subgroup_stage_flags_keep_full_subgroups_only_for_mesh_with_a_width() {
        let explicit = Some(SubgroupSizePlan {
            width: 64,
            mode: SubgroupSizeMode::Explicit,
        });
        let fallback = Some(SubgroupSizePlan {
            width: 32,
            mode: SubgroupSizeMode::DefaultWidthFallback,
        });
        let full = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
        let none = vk::PipelineShaderStageCreateFlags::empty();
        // Mesh keeps REQUIRE_FULL_SUBGROUPS in both modes (02759 for fallback).
        assert_eq!(subgroup_stage_flags(true, explicit), full);
        assert_eq!(subgroup_stage_flags(true, fallback), full);
        assert_eq!(subgroup_stage_flags(true, None), none);
        // Vertex never sets it, with or without a width.
        assert_eq!(subgroup_stage_flags(false, explicit), none);
        assert_eq!(subgroup_stage_flags(false, fallback), none);
        assert_eq!(subgroup_stage_flags(false, None), none);
    }

    #[test]
    fn clamp_dispatch_spirv_has_valid_header_and_passes_spirv_val_if_installed() {
        let words = clamp_dispatch_spirv();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1], 0x0001_0500);
        assert!(words.len() > 5);

        let tool = std::env::var_os("VULKAN_SDK")
            .map(|sdk| {
                std::path::PathBuf::from(sdk)
                    .join("Bin")
                    .join("spirv-val.exe")
            })
            .filter(|p| p.exists())
            .or_else(|| {
                let name = if cfg!(windows) {
                    "spirv-val.exe"
                } else {
                    "spirv-val"
                };
                std::env::var_os("PATH").and_then(|paths| {
                    std::env::split_paths(&paths)
                        .map(|dir| dir.join(name))
                        .find(|p| p.exists())
                })
            });
        if let Some(validator) = tool {
            let path = std::env::temp_dir().join("gantry_clamp_dispatch_test.spv");
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, &bytes).unwrap();
            let output = std::process::Command::new(validator)
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&path);
            assert!(
                output.status.success(),
                "spirv-val failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
