//! Explicit GPU memory heaps and placed/aliased resources (RFC 0021).

use std::ops::Deref;
use std::sync::Arc;

use ash::vk::{self, Handle as _};
use gantry_host_api::resource::{MemoryClass, MemoryHeapDesc};
use gantry_host_api::{GpuError, GpuResult};

use crate::resources::{Buffer, MemoryLedger};

/// Reference-counted `VkDeviceMemory` backing an explicit [`HeapId`](gantry_host_api::HeapId).
///
/// `destroy_heap` removes the handle from `VkHost::placed_heaps` immediately,
/// while every placed buffer or texture holds a cloned `Arc<HeapBacking>` so
/// the underlying `VkDeviceMemory` outlives all bound resources and is freed
/// only after the last one is destroyed.
pub(crate) struct HeapBacking {
    device: Arc<ash::Device>,
    ledger: Arc<MemoryLedger>,
    /// Told when the memory is freed, for the report on a lost device.
    retired: Arc<crate::retired::RetiredRanges>,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) memory_class: MemoryClass,
    pub(crate) memory_type_index: u32,
    pub(crate) mapped: Option<u64>,
    pub(crate) host_coherent: bool,
}

impl std::fmt::Debug for HeapBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeapBacking")
            .field("memory", &self.memory)
            .field("size", &self.size)
            .field("memory_class", &self.memory_class)
            .field("memory_type_index", &self.memory_type_index)
            .field("mapped", &self.mapped)
            .field("host_coherent", &self.host_coherent)
            .finish()
    }
}

impl Drop for HeapBacking {
    fn drop(&mut self) {
        self.ledger.record_placed_heap_destroyed(self.size);
        // Before the memory goes: from then on its handle may be given to a new heap or
        // block, which must not be taken for this one.
        self.retired.free_block(self.memory.as_raw());
        unsafe {
            if self.mapped.is_some() {
                self.device.unmap_memory(self.memory);
            }
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A `BufferTable` entry: either an allocator-owned buffer or a placed buffer
/// keeping its parent [`HeapBacking`] alive.
#[derive(Debug)]
pub(crate) struct VkBuffer {
    pub(crate) inner: Buffer,
    pub(crate) placed_heap: Option<Arc<HeapBacking>>,
    /// `(VkMemoryRequirements::size, is_upload)` recorded when this entry is a
    /// placed buffer (`placed_heap.is_some()`), so release decrements the
    /// exact requirements and staging/upload counters.
    pub(crate) placed_req_size: Option<(u64, bool)>,
}

impl Deref for VkBuffer {
    type Target = Buffer;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

fn find_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    required: vk::MemoryPropertyFlags,
    avoid: vk::MemoryPropertyFlags,
) -> Option<(u32, bool)> {
    let mut fallback = None;
    for index in 0..mem.memory_type_count {
        if bits & (1 << index) == 0 {
            continue;
        }
        let flags = mem.memory_types[index as usize].property_flags;
        if !flags.contains(required) {
            continue;
        }
        let coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        if avoid.is_empty() || !flags.contains(avoid) {
            return Some((index, coherent));
        }
        fallback.get_or_insert((index, coherent));
    }
    fallback
}

/// Choose a Vulkan memory type index and whether it is `HOST_COHERENT` for a
/// placed-resource heap of `class`.
///
/// For `MemoryClass::Device`, prefers a `DEVICE_LOCAL` type compatible with
/// buffers (`buffer_bits`), optimal-tiling color images (`image_bits`), and
/// optimal-tiling depth images (`depth_bits`), then falls back to
/// `buffer_bits & image_bits` and finally `buffer_bits` so split-heap drivers
/// keep working without failing heap creation.
pub(crate) fn select_heap_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    class: MemoryClass,
    buffer_bits: u32,
    image_bits: u32,
    depth_bits: u32,
) -> Option<(u32, bool)> {
    match class {
        MemoryClass::Device => {
            let shared_all = buffer_bits & image_bits & depth_bits;
            let shared_color = buffer_bits & image_bits;
            find_memory_type(
                mem,
                shared_all,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .or_else(|| {
                find_memory_type(
                    mem,
                    shared_color,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .or_else(|| {
                find_memory_type(
                    mem,
                    buffer_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .or_else(|| {
                find_memory_type(
                    mem,
                    shared_all,
                    vk::MemoryPropertyFlags::empty(),
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .or_else(|| {
                find_memory_type(
                    mem,
                    shared_color,
                    vk::MemoryPropertyFlags::empty(),
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .or_else(|| {
                find_memory_type(
                    mem,
                    buffer_bits,
                    vk::MemoryPropertyFlags::empty(),
                    vk::MemoryPropertyFlags::empty(),
                )
            })
        }
        MemoryClass::Upload => find_memory_type(
            mem,
            buffer_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            find_memory_type(
                mem,
                buffer_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        })
        .or_else(|| {
            find_memory_type(
                mem,
                buffer_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::empty(),
            )
        }),
        MemoryClass::Readback => find_memory_type(
            mem,
            buffer_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::empty(),
        )
        .or_else(|| {
            find_memory_type(
                mem,
                buffer_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
            )
        })
        .or_else(|| {
            find_memory_type(
                mem,
                buffer_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::empty(),
            )
        }),
        MemoryClass::DeviceHostCoherent => {
            crate::resources::select_device_host_coherent_type(mem, buffer_bits)
                .map(|(index, _)| (index, true))
        }
    }
}

/// Probe `memoryTypeBits` for a general-purpose buffer, an optimal-tiling 2D
/// color image, and an optimal-tiling 2D depth image using core Vulkan 1.3
/// device memory requirements (no throwaway `VkBuffer`/`VkImage` objects).
pub(crate) fn probe_memory_type_bits(device: &ash::Device) -> (u32, u32, u32) {
    let buf_info = vk::BufferCreateInfo::default()
        .size(256)
        .usage(
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf_req_info = vk::DeviceBufferMemoryRequirements::default().create_info(&buf_info);
    let mut buf_req2 = vk::MemoryRequirements2::default();
    unsafe {
        device.get_device_buffer_memory_requirements(&buf_req_info, &mut buf_req2);
    }

    let img_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::ALIAS)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 64,
            height: 64,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let img_req_info = vk::DeviceImageMemoryRequirements::default().create_info(&img_info);
    let mut img_req2 = vk::MemoryRequirements2::default();
    unsafe {
        device.get_device_image_memory_requirements(&img_req_info, &mut img_req2);
    }

    // `VK_FORMAT_D32_SFLOAT` with sampled/transfer/depth-stencil usage is
    // mandated across all Vulkan 1.3 implementations.
    let depth_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::ALIAS)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::D32_SFLOAT)
        .extent(vk::Extent3D {
            width: 64,
            height: 64,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let depth_req_info = vk::DeviceImageMemoryRequirements::default().create_info(&depth_info);
    let mut depth_req2 = vk::MemoryRequirements2::default();
    unsafe {
        device.get_device_image_memory_requirements(&depth_req_info, &mut depth_req2);
    }

    (
        buf_req2.memory_requirements.memory_type_bits,
        img_req2.memory_requirements.memory_type_bits,
        depth_req2.memory_requirements.memory_type_bits,
    )
}

/// Allocate a `VkDeviceMemory` heap and persistently map it when `desc.memory`
/// is host-visible.
pub(crate) fn allocate_heap_backing(
    device: Arc<ash::Device>,
    ledger: Arc<MemoryLedger>,
    retired: Arc<crate::retired::RetiredRanges>,
    mem: &vk::PhysicalDeviceMemoryProperties,
    desc: &MemoryHeapDesc,
    buffer_device_address: bool,
    mut on_device_lost: impl FnMut(),
) -> GpuResult<Arc<HeapBacking>> {
    if desc.size == 0 {
        return Err(GpuError::InvalidArgument("heap size must be non-zero"));
    }
    if desc.alignment == 0 || !desc.alignment.is_power_of_two() {
        return Err(GpuError::InvalidArgument(
            "heap alignment must be a non-zero power of two",
        ));
    }

    let (buffer_bits, image_bits, depth_bits) = probe_memory_type_bits(&device);
    let (memory_type_index, host_coherent) =
        select_heap_memory_type(mem, desc.memory, buffer_bits, image_bits, depth_bits).ok_or(
            GpuError::Unsupported("no compatible Vulkan memory type for heap"),
        )?;

    let mut alloc_flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(desc.size)
        .memory_type_index(memory_type_index);
    let alloc_info = if buffer_device_address {
        alloc_info.push_next(&mut alloc_flags)
    } else {
        alloc_info
    };
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }.map_err(|err| {
        if err == vk::Result::ERROR_DEVICE_LOST {
            on_device_lost();
        }
        if err == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            || err == vk::Result::ERROR_OUT_OF_HOST_MEMORY
        {
            GpuError::OutOfMemory
        } else {
            super::vk_error(err)
        }
    })?;

    let mapped = if desc.memory.is_host_visible() {
        match unsafe { device.map_memory(memory, 0, desc.size, vk::MemoryMapFlags::empty()) } {
            Ok(ptr) => Some(ptr as u64),
            Err(err) => {
                if err == vk::Result::ERROR_DEVICE_LOST {
                    on_device_lost();
                }
                unsafe { device.free_memory(memory, None) };
                return Err(super::vk_error(err));
            }
        }
    } else {
        None
    };

    ledger.record_placed_heap_created(desc.size);
    Ok(Arc::new(HeapBacking {
        device,
        ledger,
        retired,
        memory,
        size: desc.size,
        memory_class: desc.memory,
        memory_type_index,
        mapped,
        host_coherent,
    }))
}

/// Align `[offset, offset + size)` to `non_coherent_atom_size` within `[0, heap_size]`
/// and return a `vk::MappedMemoryRange`.
pub(crate) fn mapped_memory_range(
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    heap_size: u64,
    atom_size: u64,
) -> vk::MappedMemoryRange<'static> {
    let atom = atom_size.max(1);
    let start = (offset / atom) * atom;
    let raw_end = offset.saturating_add(size).min(heap_size);
    let aligned_end = raw_end
        .saturating_add(atom - 1)
        .checked_div(atom)
        .map_or(heap_size, |n| n.saturating_mul(atom))
        .min(heap_size);
    let range_size = if aligned_end >= heap_size {
        vk::WHOLE_SIZE
    } else {
        aligned_end.saturating_sub(start)
    };
    vk::MappedMemoryRange::default()
        .memory(memory)
        .offset(start)
        .size(range_size)
}

impl super::VkHost {
    pub(super) fn buffer_memory_requirements_now(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> GpuResult<gantry_host_api::resource::MemoryRequirements> {
        super::device::check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        let size = desc.size.max(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                super::device::buffer_usage(desc.usage)
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let req_info = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
        let mut req2 = vk::MemoryRequirements2::default();
        unsafe {
            self.context
                .device
                .get_device_buffer_memory_requirements(&req_info, &mut req2);
        }
        let req = req2.memory_requirements;
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        Ok(gantry_host_api::resource::MemoryRequirements {
            size: req.size,
            alignment: req.alignment.max(granularity).max(1),
        })
    }

    pub(super) fn texture_memory_requirements_now(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<gantry_host_api::resource::MemoryRequirements> {
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::ALIAS)?;
        let mut create_list = super::textures::image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let req_info = vk::DeviceImageMemoryRequirements::default().create_info(&info);
        let mut req2 = vk::MemoryRequirements2::default();
        unsafe {
            self.context
                .device
                .get_device_image_memory_requirements(&req_info, &mut req2);
        }
        let req = req2.memory_requirements;
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        Ok(gantry_host_api::resource::MemoryRequirements {
            size: req.size,
            alignment: req.alignment.max(granularity).max(1),
        })
    }

    pub(super) fn create_placed_heap_now(
        &self,
        desc: &MemoryHeapDesc,
    ) -> GpuResult<gantry_host_api::HeapId> {
        let mem = unsafe {
            self.context
                .instance
                .get_physical_device_memory_properties(self.context.pd)
        };
        let backing = allocate_heap_backing(
            Arc::clone(&self.context.device),
            Arc::clone(self.allocator.ledger()),
            Arc::clone(self.allocator.retired()),
            &mem,
            desc,
            true,
            || self.report_device_lost("create_heap"),
        )?;
        Ok(self
            .placed_heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(backing))
    }

    pub(super) fn destroy_placed_heap_now(&self, heap: gantry_host_api::HeapId) {
        let _removed = self
            .placed_heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(heap);
    }

    pub(super) fn create_placed_buffer_now(
        &self,
        heap: gantry_host_api::HeapId,
        offset: u64,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> GpuResult<gantry_host_api::BufferId> {
        let backing = Arc::clone(
            self.placed_heaps
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(heap)?,
        );
        super::device::check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        if desc.memory != backing.memory_class {
            return Err(GpuError::InvalidArgument(
                "placed buffer memory class mismatch",
            ));
        }
        let size = desc.size.max(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                super::device::buffer_usage(desc.usage)
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = &self.context.device;
        let vk_buf = unsafe { device.create_buffer(&info, None) }
            .map_err(|err| self.map_vk_error("create_placed_buffer", err))?;
        let req = unsafe { device.get_buffer_memory_requirements(vk_buf) };
        if backing.memory_type_index >= 32
            || (req.memory_type_bits >> backing.memory_type_index) & 1 == 0
        {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::InvalidArgument(
                "placed buffer is incompatible with heap memory type",
            ));
        }
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        let align = req.alignment.max(granularity).max(1);
        if offset % align != 0 {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::InvalidArgument(
                "placed buffer offset is not aligned",
            ));
        }
        let Some(end) = offset.checked_add(req.size) else {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::OutOfRange);
        };
        if end > backing.size {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::OutOfRange);
        }
        if let Err(err) = unsafe { device.bind_buffer_memory(vk_buf, backing.memory, offset) } {
            let gpu_err = self.map_vk_error("create_placed_buffer", err);
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(gpu_err);
        }
        let address = unsafe {
            device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(vk_buf))
        };
        let host_base = backing.mapped.map(|base| base + offset);
        if let Err(err) = super::device::check_placement(desc, address, host_base) {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(err);
        }
        let is_upload = desc.memory == MemoryClass::Upload;
        self.allocator
            .ledger()
            .record_buffer_created(req.size, is_upload);
        self.allocator.retired().note_block(
            backing.memory.as_raw(),
            address.saturating_sub(offset),
            true,
            || Some(backing.size),
        );
        self.allocator.buffer_addresses().register(address, size);
        let buffer = Buffer {
            buffer: vk_buf,
            allocation: crate::resources::Allocation {
                block: u32::MAX,
                offset,
                size: req.size,
                memory: backing.memory,
                mapped: host_base,
            },
            size,
            address,
        };
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            address,
            VkBuffer {
                inner: buffer,
                placed_heap: Some(backing),
                placed_req_size: Some((req.size, is_upload)),
            },
        ))
    }

    pub(super) fn create_placed_texture_now(
        &self,
        heap: gantry_host_api::HeapId,
        offset: u64,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<gantry_host_api::TextureId> {
        let backing = Arc::clone(
            self.placed_heaps
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(heap)?,
        );
        if desc.memory != backing.memory_class {
            return Err(GpuError::InvalidArgument(
                "placed texture memory class mismatch",
            ));
        }
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::ALIAS)?;
        let mut create_list = super::textures::image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }
            .map_err(|err| self.map_vk_error("create_placed_texture", err))?;
        self.name_image(image, desc);
        let req = unsafe { device.get_image_memory_requirements(image) };
        if backing.memory_type_index >= 32
            || (req.memory_type_bits >> backing.memory_type_index) & 1 == 0
        {
            unsafe { self.destroy_named_image(image) };
            return Err(GpuError::InvalidArgument(
                "placed texture is incompatible with heap memory type",
            ));
        }
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        let align = req.alignment.max(granularity).max(1);
        if offset % align != 0 {
            unsafe { self.destroy_named_image(image) };
            return Err(GpuError::InvalidArgument(
                "placed texture offset is not aligned",
            ));
        }
        let Some(end) = offset.checked_add(req.size) else {
            unsafe { self.destroy_named_image(image) };
            return Err(GpuError::OutOfRange);
        };
        if end > backing.size {
            unsafe { self.destroy_named_image(image) };
            return Err(GpuError::OutOfRange);
        }
        let bound = unsafe { device.bind_image_memory(image, backing.memory, offset) };
        let mut texture = super::VkTexture {
            sparse: None,
            image,
            allocation: None,
            placed_heap: Some(backing),
            req_size: None,
            cached_address: None,
        };
        let state = bound
            .map_err(|err| self.map_vk_error("create_placed_texture", err))
            .and_then(|()| super::textures::texture_state(desc.initial_state, desc));
        match state {
            Ok(state) => {
                self.allocator.ledger().record_image_created(req.size);
                texture.req_size = Some(req.size);
                Ok(self.insert_texture(desc, texture, state))
            }
            Err(error) => {
                self.release_texture(texture);
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn discrete_gpu_mem_props() -> vk::PhysicalDeviceMemoryProperties {
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 4;
        // 0: System RAM (HOST_VISIBLE | HOST_COHERENT)
        props.memory_types[0].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // 1: VRAM (DEVICE_LOCAL)
        props.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        // 2: ReBAR (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)
        props.memory_types[2].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        // 3: Cached system RAM (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
        props.memory_types[3].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        props
    }

    #[test]
    fn select_heap_memory_type_prefers_shared_device_local_and_host_classes() {
        let mem = discrete_gpu_mem_props();
        // Type 1 is DEVICE_LOCAL and supported by buffers, color images, and depth images.
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0b1111, 0b0010, 0b0010),
            Some((1, false))
        );
        // Upload avoids DEVICE_LOCAL (skips type 2 if type 0 is available).
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Upload, 0b1111, 0b0010, 0b0010),
            Some((0, true))
        );
        // Readback prefers HOST_CACHED.
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Readback, 0b1111, 0b0010, 0b0010),
            Some((3, true))
        );
    }

    #[test]
    fn select_heap_memory_type_depth_tier_and_split_heap_fallbacks() {
        let mut mem = vk::PhysicalDeviceMemoryProperties::default();
        mem.memory_type_count = 4;
        // 0: HOST_VISIBLE only
        mem.memory_types[0].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        // 1: DEVICE_LOCAL (buffers only)
        mem.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        // 2: DEVICE_LOCAL (buffers + color)
        mem.memory_types[2].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        // 3: DEVICE_LOCAL (buffers + color + depth)
        mem.memory_types[3].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

        // Tier 1: prefers DEVICE_LOCAL compatible with buffer & color & depth (type 3).
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0b1111, 0b1101, 0b1001),
            Some((3, false))
        );
        // Tier 2: split-heap driver where depth cannot share DEVICE_LOCAL with buffers;
        // falls back to buffer & color DEVICE_LOCAL (type 2), not host-visible type 0.
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0b0111, 0b0101, 0b0001),
            Some((2, false))
        );
        // Tier 3: neither depth nor color shares DEVICE_LOCAL with buffers;
        // falls back to buffer-only DEVICE_LOCAL (type 1).
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0b0011, 0b0001, 0b0001),
            Some((1, false))
        );

        // Non-DEVICE_LOCAL fallback tiers (e.g. CPU/host-only memory types):
        // prefer buffer & color & depth -> buffer & color -> buffer.
        let mut host_only = vk::PhysicalDeviceMemoryProperties::default();
        host_only.memory_type_count = 3;
        for i in 0..3 {
            host_only.memory_types[i].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        }
        assert_eq!(
            select_heap_memory_type(&host_only, MemoryClass::Device, 0b111, 0b110, 0b100),
            Some((2, false))
        );
        assert_eq!(
            select_heap_memory_type(&host_only, MemoryClass::Device, 0b111, 0b010, 0b000),
            Some((1, false))
        );
        assert_eq!(
            select_heap_memory_type(&host_only, MemoryClass::Device, 0b001, 0b000, 0b000),
            Some((0, false))
        );
    }

    #[test]
    fn select_heap_memory_type_falls_back_when_no_shared_or_cached_type_exists() {
        let mut mem = vk::PhysicalDeviceMemoryProperties::default();
        mem.memory_type_count = 1;
        mem.memory_types[0].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0b1, 0b1, 0b1),
            Some((0, false))
        );
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Upload, 0b1, 0b1, 0b1),
            Some((0, false))
        );
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Readback, 0b1, 0b1, 0b1),
            Some((0, false))
        );
        assert_eq!(
            select_heap_memory_type(&mem, MemoryClass::Device, 0, 0, 0),
            None
        );
    }

    #[test]
    fn mapped_memory_range_aligns_to_atom_size_and_clamps_to_heap() {
        let range = mapped_memory_range(vk::DeviceMemory::null(), 100, 50, 4096, 64);
        assert_eq!(range.offset, 64);
        assert_eq!(range.size, 128);

        let tail = mapped_memory_range(vk::DeviceMemory::null(), 4000, 96, 4096, 64);
        assert_eq!(tail.offset, 3968);
        assert_eq!(tail.size, vk::WHOLE_SIZE);
    }
}
