//! V3a: descriptor buffers (`VK_EXT_descriptor_buffer`).
//!
//! On the console a descriptor is memory: a 32-byte T#/V#, a 16-byte S#, and a
//! table is a GPU address the shader dereferences. Descriptor buffers keep that
//! model on the host — descriptors live in a buffer at a device address, and a
//! command binds `(buffer, offset)` instead of a set handle. Descriptor sets
//! would force every translated shader to agree on a binding ABI.
//!
//! A heap is one buffer holding `sets` copies of a layout. Each set starts at
//! `set_stride` (layout size rounded up to the driver's alignment), and each
//! binding at the offset the driver reports for that layout.

use anyhow::{anyhow, ensure, Result};
use ash::ext::descriptor_buffer;
use ash::vk;

use crate::context::Context;
use crate::pipeline::{BindingKind, DescriptorLayout, DescriptorPool};
use crate::resources::{Allocator, Buffer, MemoryKind};
use crate::texture::{self, SlotCounts, TextureBindingPath};
use gfx10_spv::spirv::TextureReflection;

/// Usage bit for buffer and image descriptors.
pub const DESCRIPTOR_BUFFER_USAGE: vk::BufferUsageFlags =
    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT;

/// Per-type descriptor byte sizes and heap alignment the driver reports.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorSizes {
    pub alignment: u64,
    pub storage_buffer: u64,
    pub uniform_buffer: u64,
    /// One `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` (RFC 0005's image array).
    pub sampled_image: u64,
    /// One `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` (RFC 0005's storage-image array).
    pub storage_image: u64,
    pub combined_image_sampler: u64,
    pub sampler: u64,
    pub max_bindings: u32,
    /// Largest resource/sampler descriptor-buffer range the device allows. A
    /// binding's `count * size` must fit inside it.
    pub max_resource_range: u64,
    pub max_sampler_range: u64,
}

impl DescriptorSizes {
    fn size_of(self, kind: BindingKind) -> u64 {
        match kind {
            BindingKind::StorageBuffer => self.storage_buffer,
            BindingKind::UniformBuffer => self.uniform_buffer,
            BindingKind::SampledImage => self.sampled_image,
            BindingKind::StorageImage => self.storage_image,
            BindingKind::CombinedImageSampler => self.combined_image_sampler,
            BindingKind::Sampler => self.sampler,
        }
    }
}

/// Device support for descriptor buffers plus the extension entry points.
pub struct DescriptorBuffer {
    loader: descriptor_buffer::Device,
    sizes: DescriptorSizes,
    combined_image_sampler_single_array: bool,
}

impl DescriptorBuffer {
    /// Fails when the extension is not enabled on the device.
    pub fn new(context: &Context) -> Result<Self> {
        ensure!(
            context.features.descriptor_buffer,
            "descriptor buffers were not enabled on this device"
        );
        let mut properties = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        unsafe {
            context
                .instance
                .get_physical_device_properties2(context.pd, &mut props2)
        };
        let (storage_buffer, uniform_buffer) = if context.features.robust_buffer_access {
            (
                properties.robust_storage_buffer_descriptor_size,
                properties.robust_uniform_buffer_descriptor_size,
            )
        } else {
            (
                properties.storage_buffer_descriptor_size,
                properties.uniform_buffer_descriptor_size,
            )
        };

        let sizes = DescriptorSizes {
            alignment: properties.descriptor_buffer_offset_alignment.max(1),
            storage_buffer: storage_buffer as u64,
            uniform_buffer: uniform_buffer as u64,
            sampled_image: properties.sampled_image_descriptor_size as u64,
            storage_image: properties.storage_image_descriptor_size as u64,
            combined_image_sampler: properties.combined_image_sampler_descriptor_size as u64,
            sampler: properties.sampler_descriptor_size as u64,
            max_bindings: properties.max_descriptor_buffer_bindings,
            max_resource_range: properties.max_resource_descriptor_buffer_range,
            max_sampler_range: properties.max_sampler_descriptor_buffer_range,
        };
        if sizes.storage_buffer == 0 {
            return Err(anyhow!(
                "descriptor buffer reports a zero storage-buffer descriptor size"
            ));
        }
        Ok(Self {
            loader: descriptor_buffer::Device::new(&context.instance, &context.device),
            sizes,
            combined_image_sampler_single_array: properties
                .combined_image_sampler_descriptor_single_array
                == vk::TRUE,
        })
    }

    pub fn sizes(&self) -> DescriptorSizes {
        self.sizes
    }

    /// The largest span of the bound buffer a binding of `kind` may cover.
    fn range_of(&self, kind: BindingKind) -> u64 {
        match kind {
            BindingKind::Sampler => self.sizes.max_sampler_range,
            _ => self.sizes.max_resource_range,
        }
    }

    pub fn layout_size(&self, layout: vk::DescriptorSetLayout) -> u64 {
        unsafe { self.loader.get_descriptor_set_layout_size(layout) }
    }

    pub fn binding_offset(&self, layout: vk::DescriptorSetLayout, binding: u32) -> u64 {
        unsafe {
            self.loader
                .get_descriptor_set_layout_binding_offset(layout, binding)
        }
    }

    /// Encode one descriptor into `out` (exactly its type's byte size).
    fn encode(&self, info: &vk::DescriptorGetInfoEXT, out: &mut [u8]) {
        unsafe { self.loader.get_descriptor(info, out) };
    }

    /// Encode one descriptor of `kind` into a newly allocated byte vector of
    /// the driver's reported descriptor size for `kind`.
    fn encode_bytes(&self, kind: BindingKind, data: vk::DescriptorDataEXT) -> Result<Vec<u8>> {
        let len = self.sizes.size_of(kind);
        ensure!(len > 0, "descriptor size for {kind:?} is zero");
        let len = usize::try_from(len)?;
        let mut bytes = vec![0u8; len];
        let info = vk::DescriptorGetInfoEXT {
            ty: kind.descriptor_type(),
            data,
            ..Default::default()
        };
        self.encode(&info, &mut bytes);
        Ok(bytes)
    }

    /// Encode a `SAMPLED_IMAGE` descriptor. `view` may be `None`
    /// (`VK_NULL_HANDLE`) only when `nullDescriptor` is enabled on the device.
    pub(crate) fn encode_sampled_image_bytes(
        &self,
        view: Option<vk::ImageView>,
        image_layout: vk::ImageLayout,
    ) -> Result<Vec<u8>> {
        let info = vk::DescriptorImageInfo::default()
            .image_view(view.unwrap_or(vk::ImageView::null()))
            .image_layout(image_layout);
        self.encode_bytes(
            BindingKind::SampledImage,
            vk::DescriptorDataEXT {
                p_sampled_image: &info,
            },
        )
    }

    /// Encode a `STORAGE_IMAGE` descriptor. `view` may be `None`
    /// (`VK_NULL_HANDLE`) only when `nullDescriptor` is enabled on the device.
    pub(crate) fn encode_storage_image_bytes(
        &self,
        view: Option<vk::ImageView>,
        image_layout: vk::ImageLayout,
    ) -> Result<Vec<u8>> {
        let info = vk::DescriptorImageInfo::default()
            .image_view(view.unwrap_or(vk::ImageView::null()))
            .image_layout(image_layout);
        self.encode_bytes(
            BindingKind::StorageImage,
            vk::DescriptorDataEXT {
                p_storage_image: &info,
            },
        )
    }

    /// Encode a `SAMPLER` descriptor (`sampler` must be valid; samplers have
    /// no null descriptor).
    pub(crate) fn encode_sampler_bytes(&self, sampler: vk::Sampler) -> Result<Vec<u8>> {
        ensure!(
            sampler != vk::Sampler::null(),
            "sampler descriptor needs a sampler"
        );
        self.encode_bytes(
            BindingKind::Sampler,
            vk::DescriptorDataEXT {
                p_sampler: &sampler,
            },
        )
    }

    /// Encode a sampled or storage image descriptor for `view` using host-only
    /// `vkGetDescriptorEXT` (allowed on a lost device per Vulkan spec),
    /// returning the leading 32 bytes on the stack without heap allocation for
    /// descriptor sizes up to 256 bytes.
    pub(crate) fn encode_image_view(
        &self,
        view: vk::ImageView,
        image_layout: vk::ImageLayout,
        storage: bool,
    ) -> Option<[u8; 32]> {
        if view == vk::ImageView::null() {
            return None;
        }
        let (ty, len) = if storage {
            (vk::DescriptorType::STORAGE_IMAGE, self.sizes.storage_image)
        } else {
            (vk::DescriptorType::SAMPLED_IMAGE, self.sizes.sampled_image)
        };
        let len = usize::try_from(len).ok()?;
        if len < 32 {
            return None;
        }
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(image_layout);
        let data = if storage {
            vk::DescriptorDataEXT {
                p_storage_image: &image_info,
            }
        } else {
            vk::DescriptorDataEXT {
                p_sampled_image: &image_info,
            }
        };
        let info = vk::DescriptorGetInfoEXT {
            ty,
            data,
            ..Default::default()
        };
        let mut prefix = [0u8; 32];
        let mut stack = [0u8; 256];
        if len <= stack.len() {
            self.encode(&info, &mut stack[..len]);
            prefix.copy_from_slice(&stack[..32]);
        } else {
            let mut bytes = vec![0u8; len];
            self.encode(&info, &mut bytes);
            prefix.copy_from_slice(&bytes[..32]);
        }
        Some(prefix)
    }

    pub(crate) fn bind(
        &self,
        cmd: vk::CommandBuffer,
        address: vk::DeviceAddress,
        usage: vk::BufferUsageFlags,
    ) {
        let info = [vk::DescriptorBufferBindingInfoEXT::default()
            .address(address)
            .usage(usage)];
        unsafe { self.loader.cmd_bind_descriptor_buffers(cmd, &info) };
    }

    /// Raw `vkCmdSetDescriptorBufferOffsetsEXT`. This does no range checking:
    /// an offset at or past the bound buffer's end is invalid usage
    /// (`VUID-vkCmdSetDescriptorBufferOffsetsEXT-pOffsets-08063`). Prefer
    /// [`Heap::bind_set`], which checks the offset and its layout against the
    /// heap.
    pub fn set_offsets(
        &self,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        buffer_index: u32,
        offsets: &[vk::DeviceSize],
    ) {
        unsafe {
            self.loader.cmd_set_descriptor_buffer_offsets(
                cmd,
                bind_point,
                layout,
                first_set,
                &vec![buffer_index; offsets.len()],
                offsets,
            )
        };
    }
}

/// One buffer holding `sets` copies of a layout.
pub struct Heap {
    buffer: Buffer,
    usage: vk::BufferUsageFlags,
    bindings: Vec<HeapBinding>,
    layout_size: u64,
    set_stride: u64,
    sets: u32,
    alignment: u64,
}

struct HeapBinding {
    binding: u32,
    kind: BindingKind,
    offset: u64,
    count: u32,
}

impl Heap {
    pub fn new(
        descriptor_buffer: &DescriptorBuffer,
        allocator: &Allocator,
        layout: &DescriptorLayout,
        sets: u32,
    ) -> Result<Self> {
        ensure!(
            layout.uses_descriptor_buffer(),
            "descriptor heap needs a descriptor-buffer layout"
        );
        let sets = sets.max(1);
        let layout_size = descriptor_buffer.layout_size(layout.layout);
        let set_stride = align_up(layout_size, descriptor_buffer.sizes.alignment)
            .ok_or_else(|| anyhow!("descriptor set layout size overflow"))?;
        let total = set_stride
            .checked_mul(sets as u64)
            .ok_or_else(|| anyhow!("descriptor heap size overflow"))?;
        isize::try_from(total)
            .map_err(|_| anyhow!("descriptor heap exceeds the host address space"))?;
        let mut usage = vk::BufferUsageFlags::empty();
        let mut bindings = Vec::with_capacity(layout.bindings().len());
        for binding in layout.bindings() {
            ensure!(
                descriptor_buffer.sizes.size_of(binding.kind) > 0,
                "binding {} has no {:?} descriptor size on this device",
                binding.binding,
                binding.kind
            );
            // Sampled images and buffers live in the resource descriptor
            // buffer; samplers in the sampler one; a combined image sampler
            // spans both (VK_EXT_descriptor_buffer section 8).
            usage |= match binding.kind {
                BindingKind::Sampler => vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                BindingKind::CombinedImageSampler => {
                    DESCRIPTOR_BUFFER_USAGE | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                }
                BindingKind::StorageBuffer
                | BindingKind::UniformBuffer
                | BindingKind::SampledImage
                | BindingKind::StorageImage => DESCRIPTOR_BUFFER_USAGE,
            };
            ensure!(
                binding.kind != BindingKind::CombinedImageSampler
                    || binding.count == 1
                    || descriptor_buffer.combined_image_sampler_single_array,
                "split combined image sampler array at binding {} is unsupported",
                binding.binding
            );
            let binding_bytes = (binding.count as u64)
                .checked_mul(descriptor_buffer.sizes.size_of(binding.kind))
                .ok_or_else(|| anyhow!("binding {} size overflows", binding.binding))?;
            // A descriptor-buffer range is measured from the address the
            // buffer is bound at, so the last set's binding offset and the
            // array's bytes both count.
            let offset = descriptor_buffer.binding_offset(layout.layout, binding.binding);
            let end = binding_end(set_stride, sets, offset, binding_bytes)
                .ok_or_else(|| anyhow!("binding {} range overflows", binding.binding))?;
            ensure!(
                end <= descriptor_buffer.range_of(binding.kind),
                "binding {} ends at {end} bytes from the buffer base, past the device's {}-byte descriptor-buffer range",
                binding.binding,
                descriptor_buffer.range_of(binding.kind)
            );
            bindings.push(HeapBinding {
                binding: binding.binding,
                kind: binding.kind,
                offset,
                count: binding.count,
            });
        }
        let buffer = allocator.create_buffer(total, usage, MemoryKind::Upload)?;
        if let Some(base) = buffer.mapped() {
            // Zero the newly allocated descriptor buffer so padding bytes and
            // unwritten entries never contain stale upload-pool memory.
            // SAFETY: `buffer` is a newly created host-visible upload buffer of
            // `total` bytes (`isize::try_from(total)` succeeded above).
            unsafe { std::ptr::write_bytes(base, 0, total as usize) };
        }
        Ok(Self {
            buffer,
            usage,
            bindings,
            layout_size,
            set_stride,
            sets,
            alignment: descriptor_buffer.sizes.alignment,
        })
    }

    pub fn set_offset(&self, set: u32) -> Result<u64> {
        if set >= self.sets {
            return Err(anyhow!("descriptor set {set} is outside the heap"));
        }
        Ok(set as u64 * self.set_stride)
    }

    /// Bytes the heap buffer occupies.
    pub fn byte_size(&self) -> u64 {
        self.buffer.size
    }

    /// Check that `offset` is aligned and holds one whole layout inside the
    /// heap buffer.
    pub fn check_offset(&self, offset: u64) -> Result<()> {
        // The range check comes first: it is the same for every alignment the
        // driver reports.
        let end = offset
            .checked_add(self.layout_size)
            .ok_or_else(|| anyhow!("descriptor buffer offset {offset} overflows"))?;
        ensure!(
            end <= self.buffer.size,
            "descriptor set layout of {} bytes at offset {offset} does not fit in the {}-byte heap",
            self.layout_size,
            self.buffer.size
        );
        ensure!(
            offset % self.alignment == 0,
            "descriptor buffer offset {offset} is not aligned to {} bytes",
            self.alignment
        );
        Ok(())
    }

    /// Select the set at `offset`. The heap's buffer must already be bound
    /// with [`bind`](Self::bind).
    pub fn bind_set_at(
        &self,
        descriptor_buffer: &DescriptorBuffer,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        offset: u64,
    ) -> Result<()> {
        self.check_offset(offset)?;
        descriptor_buffer.set_offsets(cmd, bind_point, layout, first_set, 0, &[offset]);
        Ok(())
    }

    /// Select `set` from the heap.
    pub fn bind_set(
        &self,
        descriptor_buffer: &DescriptorBuffer,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        set: u32,
    ) -> Result<()> {
        let offset = self.set_offset(set)?;
        self.bind_set_at(
            descriptor_buffer,
            cmd,
            bind_point,
            layout,
            first_set,
            offset,
        )
    }

    /// Device address the buffer at `set` occupies, for `vkCmdBind`.
    pub fn set_address(&self, set: u32) -> Result<vk::DeviceAddress> {
        Ok(self.buffer.address + self.set_offset(set)?)
    }

    pub fn layout_size(&self) -> u64 {
        self.layout_size
    }

    pub fn bind(&self, descriptor_buffer: &DescriptorBuffer, cmd: vk::CommandBuffer) {
        descriptor_buffer.bind(cmd, self.buffer.address, self.usage);
    }

    /// Immutable `(device_address, buffer_usage)` needed to bind this heap
    /// without locking its descriptor mutation state.
    pub fn binding_info(&self) -> (u64, vk::BufferUsageFlags) {
        (self.buffer.address, self.usage)
    }

    pub fn destroy(self, allocator: &Allocator) {
        allocator.destroy_buffer(self.buffer);
    }

    /// Read the leading 32 bytes of already-written descriptor `(set, binding, slot)`
    /// from the host-visible descriptor heap onto the stack without making any
    /// Vulkan call or heap allocation.
    pub(crate) fn read_descriptor_prefix(
        &self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        slot: u32,
        kind: BindingKind,
    ) -> Option<[u8; 32]> {
        let len = descriptor_buffer.sizes.size_of(kind);
        if len < 32 {
            return None;
        }
        let set_offset = self.set_offset(set).ok()?;
        let binding_offset =
            checked_binding_offset(&self.bindings, binding, kind, len, self.layout_size, slot)
                .ok()?;
        let offset = usize::try_from(set_offset.checked_add(binding_offset)?).ok()?;
        let base = self.buffer.mapped()?;
        let mut prefix = [0u8; 32];
        // SAFETY: `set_offset` and `checked_binding_offset` guarantee
        // `offset..offset + len` (with `len >= 32`) lies inside the mapped heap.
        unsafe { std::ptr::copy_nonoverlapping(base.add(offset), prefix.as_mut_ptr(), 32) };
        Some(prefix)
    }

    fn write_descriptor(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        slot: u32,
        kind: BindingKind,
        data: vk::DescriptorDataEXT,
    ) -> Result<()> {
        let len = descriptor_buffer.sizes.size_of(kind);
        let set_offset = self.set_offset(set)?;
        let binding_offset =
            checked_binding_offset(&self.bindings, binding, kind, len, self.layout_size, slot)?;
        let offset = usize::try_from(set_offset + binding_offset)?;
        let base = self
            .buffer
            .mapped()
            .ok_or_else(|| anyhow!("descriptor heap is not host-visible"))?;
        let mut bytes = vec![0; usize::try_from(len)?];
        let info = vk::DescriptorGetInfoEXT {
            ty: kind.descriptor_type(),
            data,
            ..Default::default()
        };
        descriptor_buffer.encode(&info, &mut bytes);
        // The set and binding checks keep the copy within the heap's allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset), bytes.len()) };
        Ok(())
    }

    /// Overwrite one descriptor slot in `set` of `binding` with pre-encoded
    /// `bytes`, making no Vulkan call and no allocation.
    pub(crate) fn write_raw_slot(
        &mut self,
        set: u32,
        binding: u32,
        kind: BindingKind,
        slot: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let len = bytes.len() as u64;
        ensure!(len > 0, "descriptor bytes for binding {binding} are empty");
        let set_offset = self.set_offset(set)?;
        let binding_offset =
            checked_binding_offset(&self.bindings, binding, kind, len, self.layout_size, slot)?;
        let offset = usize::try_from(set_offset + binding_offset)?;
        let base = self
            .buffer
            .mapped()
            .ok_or_else(|| anyhow!("descriptor heap is not host-visible"))?;
        // SAFETY: `set_offset` and `checked_binding_offset` guarantee
        // `offset..offset + bytes.len()` lies inside the mapped heap buffer.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset), bytes.len()) };
        Ok(())
    }

    /// Fill slots `start_slot..count` in `set` of `binding` with pre-encoded
    /// `bytes`, making no Vulkan call and no allocation.
    pub(crate) fn fill_raw_slots(
        &mut self,
        set: u32,
        binding: u32,
        kind: BindingKind,
        start_slot: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let len = bytes.len() as u64;
        ensure!(len > 0, "descriptor bytes for binding {binding} are empty");
        let set_offset = self.set_offset(set)?;
        let entry = self
            .bindings
            .iter()
            .find(|entry| entry.binding == binding)
            .ok_or_else(|| anyhow!("descriptor heap has no binding {binding}"))?;
        ensure!(
            entry.kind == kind,
            "descriptor kind mismatch at binding {binding}"
        );
        if start_slot >= entry.count {
            return Ok(());
        }
        let last = entry.count - 1;
        let _ = checked_binding_offset(&self.bindings, binding, kind, len, self.layout_size, last)?;
        let first_offset = checked_binding_offset(
            &self.bindings,
            binding,
            kind,
            len,
            self.layout_size,
            start_slot,
        )?;
        let base = self
            .buffer
            .mapped()
            .ok_or_else(|| anyhow!("descriptor heap is not host-visible"))?;
        let stride = bytes.len();
        let mut dst = usize::try_from(set_offset + first_offset)?;
        for _ in start_slot..entry.count {
            // SAFETY: `set_offset`, `first_offset`, and the `last` check above
            // guarantee every `[dst, dst + stride)` lies inside the mapped heap.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(dst), stride) };
            dst += stride;
        }
        Ok(())
    }

    /// Read `len` raw descriptor bytes of `(set, binding, slot)` for
    /// device-free unit tests.
    #[cfg(test)]
    pub(crate) fn read_raw_slot(
        &self,
        set: u32,
        binding: u32,
        kind: BindingKind,
        slot: u32,
        len: usize,
    ) -> Result<Vec<u8>> {
        let set_offset = self.set_offset(set)?;
        let binding_offset = checked_binding_offset(
            &self.bindings,
            binding,
            kind,
            len as u64,
            self.layout_size,
            slot,
        )?;
        let offset = usize::try_from(set_offset + binding_offset)?;
        let base = self
            .buffer
            .mapped()
            .ok_or_else(|| anyhow!("descriptor heap is not host-visible"))?;
        let mut out = vec![0u8; len];
        // SAFETY: `set_offset` and `checked_binding_offset` guarantee
        // `offset..offset + len` lies inside the mapped heap buffer.
        unsafe { std::ptr::copy_nonoverlapping(base.add(offset), out.as_mut_ptr(), len) };
        Ok(out)
    }

    /// Build a one-set heap backed by caller-owned host memory for device-free
    /// unit tests covering the three fixed-set bindings.
    #[cfg(test)]
    pub(crate) fn test_fixed_heap(
        storage: &mut [u8],
        counts: SlotCounts,
        sampled_size: u64,
        sampler_size: u64,
        storage_size: u64,
    ) -> Self {
        let sampled_offset = 0u64;
        let sampler_offset = sampled_offset + u64::from(counts.images) * sampled_size;
        let storage_offset = sampler_offset + u64::from(counts.samplers) * sampler_size;
        let layout_size = storage_offset + u64::from(counts.storage_images) * storage_size;
        assert!(
            storage.len() as u64 >= layout_size,
            "test heap storage ({}) smaller than layout ({layout_size})",
            storage.len()
        );
        Self {
            buffer: Buffer {
                buffer: vk::Buffer::null(),
                allocation: crate::resources::Allocation {
                    block: 0,
                    offset: 0,
                    size: layout_size,
                    memory: vk::DeviceMemory::null(),
                    mapped: Some(storage.as_mut_ptr() as usize as u64),
                },
                size: layout_size,
                address: 0,
            },
            usage: DESCRIPTOR_BUFFER_USAGE | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
            bindings: vec![
                HeapBinding {
                    binding: TextureReflection::IMAGE_BINDING,
                    kind: BindingKind::SampledImage,
                    offset: sampled_offset,
                    count: counts.images,
                },
                HeapBinding {
                    binding: TextureReflection::SAMPLER_BINDING,
                    kind: BindingKind::Sampler,
                    offset: sampler_offset,
                    count: counts.samplers,
                },
                HeapBinding {
                    binding: TextureReflection::STORAGE_IMAGE_BINDING,
                    kind: BindingKind::StorageImage,
                    offset: storage_offset,
                    count: counts.storage_images,
                },
            ],
            layout_size,
            set_stride: layout_size,
            sets: 1,
            alignment: 1,
        }
    }

    /// Write a storage-buffer descriptor for `buffer.address`. The caller
    /// must wait for any outstanding GPU reads of this slot before updating it.
    pub fn write_storage_buffer(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        buffer: &Buffer,
        range: u64,
    ) -> Result<()> {
        let info = buffer_address(buffer, range)?;
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            0,
            BindingKind::StorageBuffer,
            vk::DescriptorDataEXT {
                p_storage_buffer: &info,
            },
        )
    }

    /// The caller must wait for outstanding GPU reads of this slot before updating it.
    pub fn write_uniform_buffer(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        buffer: &Buffer,
        range: u64,
    ) -> Result<()> {
        let info = buffer_address(buffer, range)?;
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            0,
            BindingKind::UniformBuffer,
            vk::DescriptorDataEXT {
                p_uniform_buffer: &info,
            },
        )
    }

    /// The caller must wait for outstanding GPU reads of this slot before updating it.
    #[allow(clippy::too_many_arguments)]
    pub fn write_combined_image_sampler(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .sampler(sampler)
            .image_layout(image_layout);
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            0,
            BindingKind::CombinedImageSampler,
            vk::DescriptorDataEXT {
                p_combined_image_sampler: &info,
            },
        )
    }

    /// RFC 0005: write one `SAMPLED_IMAGE` descriptor into array element
    /// `slot` of the fixed texture set. `slot` must be inside the binding's
    /// count; the caller must wait for outstanding GPU reads of that entry
    /// before updating it.
    pub fn write_sampled_image(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        slot: u32,
        view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        ensure!(
            view != vk::ImageView::null(),
            "sampled image slot {slot} needs an image view"
        );
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(image_layout);
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            slot,
            BindingKind::SampledImage,
            vk::DescriptorDataEXT {
                p_sampled_image: &info,
            },
        )
    }

    /// RFC 0005: write one `STORAGE_IMAGE` descriptor into array element
    /// `slot` of the fixed texture set. `slot` must be inside the binding's
    /// count; the caller must wait for outstanding GPU reads or writes of that
    /// entry before updating it.
    pub fn write_storage_image(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        slot: u32,
        view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        ensure!(
            view != vk::ImageView::null(),
            "storage image slot {slot} needs an image view"
        );
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(image_layout);
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            slot,
            BindingKind::StorageImage,
            vk::DescriptorDataEXT {
                p_storage_image: &info,
            },
        )
    }

    /// RFC 0005: write one `SAMPLER` descriptor into array element `slot` of
    /// the fixed texture set. `slot` must be inside the binding's count; the
    /// caller must wait for outstanding GPU reads of that entry before
    /// updating it.
    pub fn write_sampler(
        &mut self,
        descriptor_buffer: &DescriptorBuffer,
        set: u32,
        binding: u32,
        slot: u32,
        sampler: vk::Sampler,
    ) -> Result<()> {
        ensure!(
            sampler != vk::Sampler::null(),
            "sampler slot {slot} needs a sampler"
        );
        self.write_descriptor(
            descriptor_buffer,
            set,
            binding,
            slot,
            BindingKind::Sampler,
            vk::DescriptorDataEXT {
                p_sampler: &sampler,
            },
        )
    }
}

/// Pre-encoded harmless descriptor bytes cached once at set creation for the
/// descriptor-buffer backend so clearing a freed slot is a single small copy
/// with no Vulkan call.
pub(crate) struct HarmlessBytes {
    sampled_image: Vec<u8>,
    sampler: Vec<u8>,
    storage_image: Vec<u8>,
}

/// Harmless descriptor handles cached once at set creation for the legacy
/// update-after-bind backend.
#[derive(Clone, Copy)]
pub(crate) struct HarmlessLegacy {
    sampled_image: vk::ImageView,
    sampler: vk::Sampler,
    storage_image: vk::ImageView,
}

/// The selected storage of RFC 0005's fixed texture set (RFC 0023).
pub(crate) enum FixedSetBackend {
    DescriptorBuffer {
        loader: DescriptorBuffer,
        heap: Heap,
        offset: u64,
        harmless: Option<HarmlessBytes>,
    },
    Legacy {
        pool: DescriptorPool,
        set: vk::DescriptorSet,
        harmless: Option<HarmlessLegacy>,
    },
}

/// RFC 0005's fixed set built on whichever backend the device selects: the
/// existing `VK_EXT_descriptor_buffer` heap or an update-after-bind descriptor
/// set (RFC 0023). Shared by `VkHost` and the direct `texload`/`texsample`
/// paths.
pub struct FixedTextureSet {
    pub(crate) backend: FixedSetBackend,
    layout: DescriptorLayout,
    counts: SlotCounts,
    path: TextureBindingPath,
}

impl FixedTextureSet {
    /// Build the fixed set for `wanted` slots on `context`'s selected backend.
    pub fn new(
        context: &Context,
        allocator: &Allocator,
        wanted: SlotCounts,
        stages: vk::ShaderStageFlags,
    ) -> Result<Self> {
        let device = &context.device;
        let caps = texture::TextureBindingCaps::from_features(&context.features);
        let (path, fitted) =
            texture::select_binding(&caps, &context.limits, &context.update_after_bind, wanted)
                .map_err(|why| anyhow!("texture binding on {}: {why}", context.name))?;
        match path {
            TextureBindingPath::DescriptorBuffer => {
                let loader = DescriptorBuffer::new(context)?;
                let (counts, layout) =
                    texture::layout_counts(device, &loader, &context.limits, wanted, stages)?;
                let heap = match Heap::new(&loader, allocator, &layout, 1) {
                    Ok(heap) => heap,
                    Err(error) => {
                        layout.destroy(device);
                        return Err(error);
                    }
                };
                let offset = heap
                    .set_offset(0)
                    .and_then(|offset| heap.check_offset(offset).map(|()| offset));
                let offset = match offset {
                    Ok(offset) => offset,
                    Err(error) => {
                        heap.destroy(allocator);
                        layout.destroy(device);
                        return Err(error);
                    }
                };
                Ok(Self {
                    backend: FixedSetBackend::DescriptorBuffer {
                        loader,
                        heap,
                        offset,
                        harmless: None,
                    },
                    layout,
                    counts,
                    path,
                })
            }
            TextureBindingPath::LegacyUpdateAfterBind => {
                let counts = fitted;
                let layout = texture::fixed_layout_legacy(device, stages, counts)?;
                let pool = match DescriptorPool::new_update_after_bind(device, &layout, 1) {
                    Ok(pool) => pool,
                    Err(error) => {
                        layout.destroy(device);
                        return Err(error);
                    }
                };
                let set = match pool.allocate_raw(device, &layout) {
                    Ok(set) => set,
                    Err(error) => {
                        pool.destroy(device);
                        layout.destroy(device);
                        return Err(error);
                    }
                };
                Ok(Self {
                    backend: FixedSetBackend::Legacy {
                        pool,
                        set,
                        harmless: None,
                    },
                    layout,
                    counts,
                    path,
                })
            }
        }
    }

    pub fn counts(&self) -> SlotCounts {
        self.counts
    }

    pub fn layout_handle(&self) -> vk::DescriptorSetLayout {
        self.layout.layout
    }

    pub fn path(&self) -> TextureBindingPath {
        self.path
    }

    pub fn uses_descriptor_buffer(&self) -> bool {
        self.path == TextureBindingPath::DescriptorBuffer
    }

    /// Read the leading 32 bytes of `SAMPLED_IMAGE` descriptor `slot` from the
    /// descriptor-buffer heap onto the stack, or `None` on the legacy backend.
    pub(crate) fn read_sampled_image_prefix(&self, slot: u32) -> Option<[u8; 32]> {
        match &self.backend {
            FixedSetBackend::DescriptorBuffer { loader, heap, .. } => heap.read_descriptor_prefix(
                loader,
                0,
                TextureReflection::IMAGE_BINDING,
                slot,
                BindingKind::SampledImage,
            ),
            FixedSetBackend::Legacy { .. } => None,
        }
    }

    /// Read the leading 32 bytes of `STORAGE_IMAGE` descriptor `slot` from the
    /// descriptor-buffer heap onto the stack, or `None` on the legacy backend.
    pub(crate) fn read_storage_image_prefix(&self, slot: u32) -> Option<[u8; 32]> {
        match &self.backend {
            FixedSetBackend::DescriptorBuffer { loader, heap, .. } => heap.read_descriptor_prefix(
                loader,
                0,
                TextureReflection::STORAGE_IMAGE_BINDING,
                slot,
                BindingKind::StorageImage,
            ),
            FixedSetBackend::Legacy { .. } => None,
        }
    }

    /// Cache each binding's harmless descriptor once at creation and fill
    /// every usable slot (`1..count`) of bindings 0, 1, and 2 with it. Slot 0
    /// is left untouched (it keeps the sentinels).
    ///
    /// Image bindings (0 and 2) use a null image descriptor (`VK_NULL_HANDLE`)
    /// when `null_descriptor` is enabled on the device, otherwise the sentinel
    /// image view. Binding 1 (samplers) has no null descriptor and always uses
    /// `sentinel_sampler`.
    pub(crate) fn init_harmless(
        &mut self,
        device: &ash::Device,
        null_descriptor: bool,
        sentinel_sampled: vk::ImageView,
        sentinel_sampler: vk::Sampler,
        sentinel_storage: vk::ImageView,
    ) -> Result<()> {
        ensure!(
            sentinel_sampled != vk::ImageView::null(),
            "harmless sampled image needs a sentinel view"
        );
        ensure!(
            sentinel_storage != vk::ImageView::null(),
            "harmless storage image needs a sentinel view"
        );
        ensure!(
            sentinel_sampler != vk::Sampler::null(),
            "harmless sampler needs a sentinel sampler"
        );
        let sampled_view = if null_descriptor {
            None
        } else {
            Some(sentinel_sampled)
        };
        let storage_view = if null_descriptor {
            None
        } else {
            Some(sentinel_storage)
        };
        let counts = self.counts;
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer {
                loader,
                heap,
                harmless,
                ..
            } => {
                let sampled_bytes = loader.encode_sampled_image_bytes(
                    sampled_view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )?;
                let sampler_bytes = loader.encode_sampler_bytes(sentinel_sampler)?;
                let storage_bytes =
                    loader.encode_storage_image_bytes(storage_view, vk::ImageLayout::GENERAL)?;
                heap.fill_raw_slots(
                    0,
                    TextureReflection::IMAGE_BINDING,
                    BindingKind::SampledImage,
                    1,
                    &sampled_bytes,
                )?;
                heap.fill_raw_slots(
                    0,
                    TextureReflection::SAMPLER_BINDING,
                    BindingKind::Sampler,
                    1,
                    &sampler_bytes,
                )?;
                heap.fill_raw_slots(
                    0,
                    TextureReflection::STORAGE_IMAGE_BINDING,
                    BindingKind::StorageImage,
                    1,
                    &storage_bytes,
                )?;
                *harmless = Some(HarmlessBytes {
                    sampled_image: sampled_bytes,
                    sampler: sampler_bytes,
                    storage_image: storage_bytes,
                });
                Ok(())
            }
            FixedSetBackend::Legacy { set, harmless, .. } => {
                let sampled_handle = sampled_view.unwrap_or(vk::ImageView::null());
                let storage_handle = storage_view.unwrap_or(vk::ImageView::null());
                let sampled_infos = if counts.images > 1 {
                    vec![
                        vk::DescriptorImageInfo::default()
                            .image_view(sampled_handle)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                        (counts.images - 1) as usize
                    ]
                } else {
                    Vec::new()
                };
                let sampler_infos = if counts.samplers > 1 {
                    vec![
                        vk::DescriptorImageInfo::default().sampler(sentinel_sampler);
                        (counts.samplers - 1) as usize
                    ]
                } else {
                    Vec::new()
                };
                let storage_infos = if counts.storage_images > 1 {
                    vec![
                        vk::DescriptorImageInfo::default()
                            .image_view(storage_handle)
                            .image_layout(vk::ImageLayout::GENERAL);
                        (counts.storage_images - 1) as usize
                    ]
                } else {
                    Vec::new()
                };
                let mut writes = Vec::with_capacity(3);
                if !sampled_infos.is_empty() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(*set)
                            .dst_binding(TextureReflection::IMAGE_BINDING)
                            .dst_array_element(1)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&sampled_infos),
                    );
                }
                if !sampler_infos.is_empty() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(*set)
                            .dst_binding(TextureReflection::SAMPLER_BINDING)
                            .dst_array_element(1)
                            .descriptor_type(vk::DescriptorType::SAMPLER)
                            .image_info(&sampler_infos),
                    );
                }
                if !storage_infos.is_empty() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(*set)
                            .dst_binding(TextureReflection::STORAGE_IMAGE_BINDING)
                            .dst_array_element(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&storage_infos),
                    );
                }
                if !writes.is_empty() {
                    unsafe { device.update_descriptor_sets(&writes, &[]) };
                }
                *harmless = Some(HarmlessLegacy {
                    sampled_image: sampled_handle,
                    sampler: sentinel_sampler,
                    storage_image: storage_handle,
                });
                Ok(())
            }
        }
    }

    /// Overwrite sampled-image `slot` (non-zero) with the cached harmless
    /// descriptor: one small memcpy on descriptor buffers (no Vulkan call) or
    /// one `vkUpdateDescriptorSets` on the legacy set.
    pub(crate) fn clear_sampled_image(&mut self, device: &ash::Device, slot: u32) {
        if slot == 0 || slot >= self.counts.images {
            return;
        }
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { heap, harmless, .. } => {
                if let Some(harmless) = harmless.as_ref() {
                    let _ = heap.write_raw_slot(
                        0,
                        TextureReflection::IMAGE_BINDING,
                        BindingKind::SampledImage,
                        slot,
                        &harmless.sampled_image,
                    );
                }
            }
            FixedSetBackend::Legacy { set, harmless, .. } => {
                if let Some(harmless) = harmless {
                    write_legacy_image(
                        device,
                        *set,
                        TextureReflection::IMAGE_BINDING,
                        slot,
                        vk::DescriptorType::SAMPLED_IMAGE,
                        harmless.sampled_image,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                }
            }
        }
    }

    /// Overwrite storage-image `slot` (non-zero) with the cached harmless
    /// descriptor.
    pub(crate) fn clear_storage_image(&mut self, device: &ash::Device, slot: u32) {
        if slot == 0 || slot >= self.counts.storage_images {
            return;
        }
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { heap, harmless, .. } => {
                if let Some(harmless) = harmless.as_ref() {
                    let _ = heap.write_raw_slot(
                        0,
                        TextureReflection::STORAGE_IMAGE_BINDING,
                        BindingKind::StorageImage,
                        slot,
                        &harmless.storage_image,
                    );
                }
            }
            FixedSetBackend::Legacy { set, harmless, .. } => {
                if let Some(harmless) = harmless {
                    write_legacy_image(
                        device,
                        *set,
                        TextureReflection::STORAGE_IMAGE_BINDING,
                        slot,
                        vk::DescriptorType::STORAGE_IMAGE,
                        harmless.storage_image,
                        vk::ImageLayout::GENERAL,
                    );
                }
            }
        }
    }

    /// Overwrite sampler `slot` (non-zero) with the cached harmless sentinel
    /// sampler descriptor.
    pub(crate) fn clear_sampler(&mut self, device: &ash::Device, slot: u32) {
        if slot == 0 || slot >= self.counts.samplers {
            return;
        }
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { heap, harmless, .. } => {
                if let Some(harmless) = harmless.as_ref() {
                    let _ = heap.write_raw_slot(
                        0,
                        TextureReflection::SAMPLER_BINDING,
                        BindingKind::Sampler,
                        slot,
                        &harmless.sampler,
                    );
                }
            }
            FixedSetBackend::Legacy { set, harmless, .. } => {
                if let Some(harmless) = harmless {
                    let info = [vk::DescriptorImageInfo::default().sampler(harmless.sampler)];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(TextureReflection::SAMPLER_BINDING)
                        .dst_array_element(slot)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&info);
                    unsafe { device.update_descriptor_sets(&[write], &[]) };
                }
            }
        }
    }

    pub fn write_sampled_image(
        &mut self,
        device: &ash::Device,
        slot: u32,
        view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        let counts = self.counts;
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { loader, heap, .. } => heap.write_sampled_image(
                loader,
                0,
                TextureReflection::IMAGE_BINDING,
                slot,
                view,
                image_layout,
            ),
            FixedSetBackend::Legacy { set, .. } => {
                check_legacy_slot(
                    BindingKind::SampledImage,
                    TextureReflection::IMAGE_BINDING,
                    slot,
                    counts.images,
                )?;
                ensure!(
                    view != vk::ImageView::null(),
                    "sampled image slot {slot} needs an image view"
                );
                write_legacy_image(
                    device,
                    *set,
                    TextureReflection::IMAGE_BINDING,
                    slot,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    view,
                    image_layout,
                );
                Ok(())
            }
        }
    }

    pub fn write_storage_image(
        &mut self,
        device: &ash::Device,
        slot: u32,
        view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        let counts = self.counts;
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { loader, heap, .. } => heap.write_storage_image(
                loader,
                0,
                TextureReflection::STORAGE_IMAGE_BINDING,
                slot,
                view,
                image_layout,
            ),
            FixedSetBackend::Legacy { set, .. } => {
                check_legacy_slot(
                    BindingKind::StorageImage,
                    TextureReflection::STORAGE_IMAGE_BINDING,
                    slot,
                    counts.storage_images,
                )?;
                ensure!(
                    view != vk::ImageView::null(),
                    "storage image slot {slot} needs an image view"
                );
                write_legacy_image(
                    device,
                    *set,
                    TextureReflection::STORAGE_IMAGE_BINDING,
                    slot,
                    vk::DescriptorType::STORAGE_IMAGE,
                    view,
                    image_layout,
                );
                Ok(())
            }
        }
    }

    pub fn write_sampler(
        &mut self,
        device: &ash::Device,
        slot: u32,
        sampler: vk::Sampler,
    ) -> Result<()> {
        let counts = self.counts;
        match &mut self.backend {
            FixedSetBackend::DescriptorBuffer { loader, heap, .. } => {
                heap.write_sampler(loader, 0, TextureReflection::SAMPLER_BINDING, slot, sampler)
            }
            FixedSetBackend::Legacy { set, .. } => {
                check_legacy_slot(
                    BindingKind::Sampler,
                    TextureReflection::SAMPLER_BINDING,
                    slot,
                    counts.samplers,
                )?;
                ensure!(
                    sampler != vk::Sampler::null(),
                    "sampler slot {slot} needs a sampler"
                );
                let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(TextureReflection::SAMPLER_BINDING)
                    .dst_array_element(slot)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&info);
                unsafe { device.update_descriptor_sets(&[write], &[]) };
                Ok(())
            }
        }
    }

    /// Bind set 0 for `pipeline_layout` on `cmd`. Descriptor buffers bind the
    /// heap and set its one offset; the legacy set is bound with
    /// `vkCmdBindDescriptorSets` and no dynamic offsets.
    pub fn bind(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
    ) {
        match &self.backend {
            FixedSetBackend::DescriptorBuffer {
                loader,
                heap,
                offset,
                ..
            } => {
                let (address, usage) = heap.binding_info();
                loader.bind(cmd, address, usage);
                loader.set_offsets(
                    cmd,
                    bind_point,
                    pipeline_layout,
                    TextureReflection::SET,
                    0,
                    &[*offset],
                );
            }
            FixedSetBackend::Legacy { set, .. } => unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    bind_point,
                    pipeline_layout,
                    TextureReflection::SET,
                    &[*set],
                    &[],
                );
            },
        }
    }

    pub fn destroy(self, device: &ash::Device, allocator: &Allocator) {
        let Self {
            backend, layout, ..
        } = self;
        match backend {
            FixedSetBackend::DescriptorBuffer { heap, .. } => heap.destroy(allocator),
            FixedSetBackend::Legacy { pool, .. } => pool.destroy(device),
        }
        layout.destroy(device);
    }
}

fn check_legacy_slot(kind: BindingKind, binding: u32, slot: u32, count: u32) -> Result<()> {
    let label = match kind {
        BindingKind::Sampler => "sampler slot",
        BindingKind::StorageImage => "storage image slot",
        _ => "image slot",
    };
    ensure!(
        slot < count,
        "{label} {slot} is outside the {count}-entry binding {binding}"
    );
    Ok(())
}

fn write_legacy_image(
    device: &ash::Device,
    set: vk::DescriptorSet,
    binding: u32,
    slot: u32,
    descriptor_type: vk::DescriptorType,
    view: vk::ImageView,
    image_layout: vk::ImageLayout,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(image_layout)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(slot)
        .descriptor_count(1)
        .descriptor_type(descriptor_type)
        .image_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

/// The layout offset of `slot` in `binding`, or why that element cannot be
/// written. The descriptor-buffer specification packs an array as
/// `descriptorOffset + arrayElement * descriptorSize`, so one bound element
/// must stay inside both the binding's count and the layout's byte size.
fn checked_binding_offset(
    bindings: &[HeapBinding],
    binding: u32,
    kind: BindingKind,
    len: u64,
    layout_size: u64,
    slot: u32,
) -> Result<u64> {
    let entry = bindings
        .iter()
        .find(|entry| entry.binding == binding)
        .ok_or_else(|| anyhow!("descriptor heap has no binding {binding}"))?;
    ensure!(
        entry.kind == kind,
        "descriptor kind mismatch at binding {binding}"
    );
    let label = match kind {
        BindingKind::Sampler => "sampler slot",
        BindingKind::StorageImage => "storage image slot",
        _ => "image slot",
    };
    ensure!(
        slot < entry.count,
        "{label} {slot} is outside the {}-entry binding {binding}",
        entry.count
    );
    let offset = (slot as u64)
        .checked_mul(len)
        .and_then(|element| element.checked_add(entry.offset))
        .ok_or_else(|| anyhow!("descriptor at binding {binding} slot {slot} overflows"))?;
    ensure!(
        len > 0
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= layout_size),
        "descriptor at binding {binding} slot {slot} extends past its set"
    );
    Ok(offset)
}

fn buffer_address(buffer: &Buffer, range: u64) -> Result<vk::DescriptorAddressInfoEXT<'static>> {
    ensure!(buffer.address != 0, "descriptor buffer address is zero");
    ensure!(
        range > 0 && range <= buffer.size,
        "descriptor range {range} is outside the {}-byte buffer",
        buffer.size
    );
    Ok(vk::DescriptorAddressInfoEXT::default()
        .address(buffer.address)
        .range(range)
        .format(vk::Format::UNDEFINED))
}

/// The byte offset of the end of the last set's `binding` array, measured
/// from the descriptor buffer's bound base. This is the range the
/// descriptor-buffer limit covers: one element past it is a layout the device
/// must refuse, and exactly it is the largest legal array.
fn binding_end(set_stride: u64, sets: u32, offset: u64, bytes: u64) -> Option<u64> {
    set_stride
        .checked_mul(u64::from(sets.saturating_sub(1)))?
        .checked_add(offset)?
        .checked_add(bytes)
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    let rem = value % align.max(1);
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Allocation;

    #[test]
    fn heap_binding_must_match_kind_and_fit_inside_set() {
        let bindings = [HeapBinding {
            binding: 3,
            kind: BindingKind::StorageBuffer,
            offset: 32,
            count: 1,
        }];
        let offset =
            |binding, kind, len| checked_binding_offset(&bindings, binding, kind, len, 64, 0);
        assert_eq!(offset(3, BindingKind::StorageBuffer, 32).unwrap(), 32);
        assert!(offset(2, BindingKind::StorageBuffer, 32).is_err());
        assert!(offset(3, BindingKind::UniformBuffer, 32).is_err());
        assert!(offset(3, BindingKind::StorageBuffer, 33).is_err());
    }

    #[test]
    fn descriptor_slots_pack_by_size_and_stay_inside_the_binding() {
        // Four 16-byte sampled images at offset 8: slot 3 ends at 72 of 80.
        let bindings = [HeapBinding {
            binding: 0,
            kind: BindingKind::SampledImage,
            offset: 8,
            count: 4,
        }];
        let offset = |slot, len, layout| {
            checked_binding_offset(&bindings, 0, BindingKind::SampledImage, len, layout, slot)
        };
        assert_eq!(offset(0, 16, 72).unwrap(), 8);
        assert_eq!(offset(1, 16, 72).unwrap(), 24);
        assert_eq!(offset(3, 16, 72).unwrap(), 56);
        // Slot 3 is the last entry: one more descriptor would pass its end.
        assert!(offset(3, 16, 71).is_err());
        assert_eq!(
            offset(4, 16, 72).unwrap_err().to_string(),
            "image slot 4 is outside the 4-entry binding 0"
        );
        assert!(offset(u32::MAX, 16, 72).is_err(), "offset overflow");
    }

    #[test]
    fn sampler_slots_stay_inside_the_binding() {
        let bindings = [HeapBinding {
            binding: 1,
            kind: BindingKind::Sampler,
            offset: 0,
            count: 2,
        }];
        let offset = |slot, len, layout| {
            checked_binding_offset(&bindings, 1, BindingKind::Sampler, len, layout, slot)
        };
        assert_eq!(offset(0, 8, 16).unwrap(), 0);
        assert_eq!(offset(1, 8, 16).unwrap(), 8);
        assert_eq!(
            offset(2, 8, 16).unwrap_err().to_string(),
            "sampler slot 2 is outside the 2-entry binding 1"
        );
        // The last descriptor must still fit inside the layout.
        assert!(offset(1, 8, 15).is_err());
        // Kind mismatch: a sampled image is not a sampler.
        assert!(checked_binding_offset(&bindings, 1, BindingKind::SampledImage, 8, 16, 0).is_err());
    }

    /// The fixed texture set's two arrays: four 16-byte descriptors each.
    /// Slot 3 is the last valid index and slot 4 is one past the array; the
    /// last slot must still fit exactly inside the set, which may end at the
    /// binding's last byte.
    #[test]
    fn image_and_sampler_slots_stop_at_the_array_end() {
        let bindings = [
            HeapBinding {
                binding: 0,
                kind: BindingKind::SampledImage,
                offset: 0,
                count: 4,
            },
            HeapBinding {
                binding: 1,
                kind: BindingKind::Sampler,
                offset: 64,
                count: 4,
            },
        ];
        let offset = |binding, kind, layout, slot| {
            checked_binding_offset(&bindings, binding, kind, 16, layout, slot)
        };
        assert_eq!(offset(0, BindingKind::SampledImage, 128, 3).unwrap(), 48);
        assert_eq!(offset(1, BindingKind::Sampler, 128, 3).unwrap(), 112);
        assert_eq!(
            offset(0, BindingKind::SampledImage, 128, 4)
                .unwrap_err()
                .to_string(),
            "image slot 4 is outside the 4-entry binding 0"
        );
        assert_eq!(
            offset(1, BindingKind::Sampler, 128, 4)
                .unwrap_err()
                .to_string(),
            "sampler slot 4 is outside the 4-entry binding 1"
        );
        // A decoded slot can be any u32; the writer, not the decoder, is what
        // refuses one outside the array.
        assert_eq!(
            offset(0, BindingKind::SampledImage, 128, u32::MAX)
                .unwrap_err()
                .to_string(),
            "image slot 4294967295 is outside the 4-entry binding 0"
        );
        assert_eq!(
            offset(1, BindingKind::Sampler, 128, u32::MAX)
                .unwrap_err()
                .to_string(),
            "sampler slot 4294967295 is outside the 4-entry binding 1"
        );
        // The last image ends at 64 and the last sampler at 128, exactly the
        // set size. One byte less cuts the last entry off each array.
        assert!(offset(0, BindingKind::SampledImage, 64, 3).is_ok());
        assert!(offset(1, BindingKind::Sampler, 128, 3).is_ok());
        assert!(offset(0, BindingKind::SampledImage, 63, 3).is_err());
        assert!(offset(1, BindingKind::Sampler, 127, 3).is_err());
    }

    /// `Heap::new` measures each binding from the bound base and checks the
    /// last set's array end against the descriptor-buffer range. Equal to the
    /// range is legal; one byte (or one element) past it is not.
    #[test]
    fn a_binding_range_ends_at_or_before_the_descriptor_buffer_limit() {
        // Two sets of a 96-byte layout with a 16-byte alignment: the second
        // set starts at 96, and four 16-byte images at offset 16 end at 176.
        assert_eq!(binding_end(96, 2, 16, 64), Some(176));
        assert_eq!(binding_end(96, 1, 16, 64), Some(80));
        // One element shorter is a smaller legal range; the same span with
        // the range limit one byte lower would not fit.
        assert_eq!(binding_end(96, 2, 16, 48), Some(160));
        // Overflowing arithmetic is refused rather than wrapping to a small
        // end that would pass the limit check.
        assert_eq!(binding_end(u64::MAX, 2, 0, 1), None);
        assert_eq!(binding_end(0, 1, u64::MAX, 1), None);
    }

    fn heap(sets: u32, layout_size: u64, alignment: u64) -> Heap {
        let set_stride = align_up(layout_size, alignment).unwrap();
        let size = set_stride * sets as u64;
        Heap {
            buffer: Buffer {
                buffer: vk::Buffer::null(),
                allocation: Allocation {
                    block: 0,
                    offset: 0,
                    size,
                    memory: vk::DeviceMemory::null(),
                    mapped: None,
                },
                size,
                address: 0,
            },
            usage: vk::BufferUsageFlags::empty(),
            bindings: Vec::new(),
            layout_size,
            set_stride,
            sets,
            alignment,
        }
    }

    /// (#168) `VkHost`'s texture set is a one-set heap of RFC 0005's two
    /// arrays: a draw binds the set at offset 0, the only offset that holds a
    /// whole layout, and each binding's slot `k` sits at the binding's layout
    /// offset plus `k` descriptors from there, binding 0 for sampled images
    /// and binding 1 for samplers. The binding offsets are the driver's; the
    /// set offset is all the draw records.
    #[test]
    fn the_texture_set_binds_its_one_set_at_offset_zero() {
        // Four 32-byte images at 0 and four 16-byte samplers at 128, a
        // 192-byte layout and a 64-byte offset alignment.
        let mut heap = heap(1, 192, 64);
        heap.bindings = vec![
            HeapBinding {
                binding: 0,
                kind: BindingKind::SampledImage,
                offset: 0,
                count: 4,
            },
            HeapBinding {
                binding: 1,
                kind: BindingKind::Sampler,
                offset: 128,
                count: 4,
            },
        ];
        assert_eq!(heap.set_offset(0).unwrap(), 0);
        assert!(heap.check_offset(0).is_ok());
        assert!(heap.set_offset(1).is_err());
        // Every other aligned offset cuts the layout off at the heap's end.
        assert!(heap.check_offset(64).is_err());
        let slot = |binding, kind, len, slot| {
            checked_binding_offset(&heap.bindings, binding, kind, len, heap.layout_size, slot)
        };
        let image = |k| slot(0, BindingKind::SampledImage, 32, k);
        let sampler = |k| slot(1, BindingKind::Sampler, 16, k);
        assert_eq!(image(1).unwrap(), 32);
        assert_eq!(image(3).unwrap(), 96);
        assert_eq!(sampler(1).unwrap(), 144);
        // The last sampler ends exactly at the layout's end.
        assert_eq!(sampler(3).unwrap(), 176);
        assert!(image(4).is_err());
        assert!(sampler(4).is_err());
        // A sampler is not written into the image array, nor the reverse.
        assert!(slot(0, BindingKind::Sampler, 16, 1).is_err());
        assert!(slot(1, BindingKind::SampledImage, 32, 1).is_err());
    }

    #[test]
    fn descriptor_set_offsets_stay_inside_the_heap() {
        // Two 24-byte layouts with a 16-byte alignment: stride 32, size 64.
        let heap = heap(2, 24, 16);
        assert_eq!(heap.byte_size(), 64);
        assert_eq!(heap.set_offset(0).unwrap(), 0);
        assert_eq!(heap.set_offset(1).unwrap(), 32);
        assert!(heap.set_offset(2).is_err());

        // Both whole sets fit; the end of the second set is the heap end.
        assert!(heap.check_offset(0).is_ok());
        assert!(heap.check_offset(32).is_ok());
        // At the heap end, one byte before it, and unaligned are refused.
        assert!(heap.check_offset(64).is_err());
        assert!(heap.check_offset(48).is_err());
        assert!(heap.check_offset(33).is_err());
        assert!(heap.check_offset(u64::MAX).is_err());
    }

    #[test]
    fn legacy_slots_use_the_same_bounds_names_as_the_descriptor_buffer_path() {
        assert!(check_legacy_slot(BindingKind::SampledImage, 0, 3, 4).is_ok());
        assert_eq!(
            check_legacy_slot(BindingKind::SampledImage, 0, 4, 4)
                .unwrap_err()
                .to_string(),
            "image slot 4 is outside the 4-entry binding 0"
        );
        assert_eq!(
            check_legacy_slot(BindingKind::Sampler, 1, 4, 4)
                .unwrap_err()
                .to_string(),
            "sampler slot 4 is outside the 4-entry binding 1"
        );
        assert_eq!(
            check_legacy_slot(BindingKind::StorageImage, 2, 4, 4)
                .unwrap_err()
                .to_string(),
            "storage image slot 4 is outside the 4-entry binding 2"
        );
    }

    #[test]
    fn raw_slot_fill_and_overwrite_cover_every_binding_and_preserve_slot_zero() {
        let counts = SlotCounts {
            images: 4,
            samplers: 3,
            storage_images: 4,
        };
        let (img_sz, smp_sz, sto_sz) = (32usize, 16usize, 64usize);
        let total = counts.images as usize * img_sz
            + counts.samplers as usize * smp_sz
            + counts.storage_images as usize * sto_sz;
        let mut backing = vec![0xEEu8; total];
        let mut heap = Heap::test_fixed_heap(
            &mut backing,
            counts,
            img_sz as u64,
            smp_sz as u64,
            sto_sz as u64,
        );

        let sentinel_img = vec![0xA0u8; img_sz];
        let sentinel_smp = vec![0xB0u8; smp_sz];
        let sentinel_sto = vec![0xC0u8; sto_sz];
        let harmless_img = vec![0x11u8; img_sz];
        let harmless_smp = vec![0xB0u8; smp_sz];
        let harmless_sto = vec![0x22u8; sto_sz];

        // Write slot 0 sentinels, then fill every usable slot (1..count) with
        // the binding's harmless descriptor bytes.
        heap.write_raw_slot(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            0,
            &sentinel_img,
        )
        .unwrap();
        heap.write_raw_slot(
            0,
            TextureReflection::SAMPLER_BINDING,
            BindingKind::Sampler,
            0,
            &sentinel_smp,
        )
        .unwrap();
        heap.write_raw_slot(
            0,
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
            0,
            &sentinel_sto,
        )
        .unwrap();

        heap.fill_raw_slots(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            1,
            &harmless_img,
        )
        .unwrap();
        heap.fill_raw_slots(
            0,
            TextureReflection::SAMPLER_BINDING,
            BindingKind::Sampler,
            1,
            &harmless_smp,
        )
        .unwrap();
        heap.fill_raw_slots(
            0,
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
            1,
            &harmless_sto,
        )
        .unwrap();

        // Slot 0 of every binding stays as its sentinel; slots 1..count hold
        // the harmless bytes.
        let read = |heap: &Heap, binding, kind, slot, len| {
            heap.read_raw_slot(0, binding, kind, slot, len).unwrap()
        };
        assert_eq!(
            read(
                &heap,
                TextureReflection::IMAGE_BINDING,
                BindingKind::SampledImage,
                0,
                img_sz,
            ),
            sentinel_img
        );
        for slot in 1..counts.images {
            assert_eq!(
                read(
                    &heap,
                    TextureReflection::IMAGE_BINDING,
                    BindingKind::SampledImage,
                    slot,
                    img_sz,
                ),
                harmless_img
            );
        }
        assert_eq!(
            read(
                &heap,
                TextureReflection::SAMPLER_BINDING,
                BindingKind::Sampler,
                0,
                smp_sz,
            ),
            sentinel_smp
        );
        for slot in 1..counts.samplers {
            assert_eq!(
                read(
                    &heap,
                    TextureReflection::SAMPLER_BINDING,
                    BindingKind::Sampler,
                    slot,
                    smp_sz,
                ),
                harmless_smp
            );
        }
        assert_eq!(
            read(
                &heap,
                TextureReflection::STORAGE_IMAGE_BINDING,
                BindingKind::StorageImage,
                0,
                sto_sz,
            ),
            sentinel_sto
        );
        for slot in 1..counts.storage_images {
            assert_eq!(
                read(
                    &heap,
                    TextureReflection::STORAGE_IMAGE_BINDING,
                    BindingKind::StorageImage,
                    slot,
                    sto_sz,
                ),
                harmless_sto
            );
        }

        // Write live bytes into slot 2 of binding 0, restore harmless bytes,
        // and verify neighboring slots and slot 0 are untouched.
        let live_img = vec![0x55u8; img_sz];
        heap.write_raw_slot(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            2,
            &live_img,
        )
        .unwrap();
        assert_eq!(
            read(
                &heap,
                TextureReflection::IMAGE_BINDING,
                BindingKind::SampledImage,
                2,
                img_sz,
            ),
            live_img
        );
        heap.write_raw_slot(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            2,
            &harmless_img,
        )
        .unwrap();
        assert_eq!(
            read(
                &heap,
                TextureReflection::IMAGE_BINDING,
                BindingKind::SampledImage,
                2,
                img_sz,
            ),
            harmless_img
        );
        assert_eq!(
            read(
                &heap,
                TextureReflection::IMAGE_BINDING,
                BindingKind::SampledImage,
                0,
                img_sz,
            ),
            sentinel_img
        );
        assert_eq!(
            read(
                &heap,
                TextureReflection::IMAGE_BINDING,
                BindingKind::SampledImage,
                1,
                img_sz,
            ),
            harmless_img
        );
        // Out-of-bounds and empty writes are refused.
        let oob = heap.write_raw_slot(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            counts.images,
            &harmless_img,
        );
        assert!(oob.is_err());
        let empty = heap.write_raw_slot(
            0,
            TextureReflection::IMAGE_BINDING,
            BindingKind::SampledImage,
            1,
            &[],
        );
        assert!(empty.is_err());
    }
}
