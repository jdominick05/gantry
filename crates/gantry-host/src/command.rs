//! V3d: a command list over one [`Frames`] slot.
//!
//! D3D12's `ID3D12GraphicsCommandList` is a recording surface with barriers,
//! copies, clears, render targets, draws and dispatches. [`CommandList`] is the
//! Vulkan equivalent over one command buffer: [`Frames::begin`] resets the
//! slot, [`begin`](CommandList::begin) starts recording, the methods below
//! record, and [`submit`](CommandList::submit) ends the buffer and hands it to
//! the frame timeline.
//!
//! Image transitions are queued on the command list's own [`Barriers`] and
//! recorded by [`barrier`](CommandList::barrier), so a translated
//! `ResourceBarrier` stream keeps the merge behaviour of the barrier module.
//! Copies check their ranges, overlaps and index ranges against the
//! resources' sizes before recording, which is the arithmetic that does not
//! need a device; a shape Vulkan forbids is refused instead of recorded.

use anyhow::{anyhow, ensure, Result};
use ash::vk;

use crate::barriers::{Barriers, ResourceState};
use crate::pipeline::DescriptorSet;
use crate::resources::{Buffer, Image};
use crate::sync::{barrier as memory_barrier_info, Frames};

/// Bytes one index of `ty` occupies. `VK_EXT_index_type_uint8` is not
/// enabled, so the only enabled formats are 16- and 32-bit.
pub fn index_size(ty: vk::IndexType) -> u64 {
    if ty == vk::IndexType::UINT16 {
        2
    } else {
        4
    }
}

/// Bytes `count` indices of `ty` occupy.
pub fn index_bytes(count: u32, ty: vk::IndexType) -> u64 {
    count as u64 * index_size(ty)
}

/// Whether `offset` is a legal index buffer offset for `ty`.
pub fn index_offset_aligned(offset: u64, ty: vk::IndexType) -> bool {
    offset % index_size(ty) == 0
}

/// Whether an indexed draw of `index_count` indices starting at `first_index`
/// stays inside the range of `buffer` that begins at `offset`.
///
/// `robustBufferAccess2` is not enabled, so Vulkan requires
/// `indexSize * (firstIndex + indexCount)` to fit in the bound range
/// (`VUID-vkCmdDrawIndexed-robustBufferAccess2-08798`); a draw that does not
/// fit is invalid usage, not a no-op.
pub fn check_indexed_draw(
    buffer: &Buffer,
    offset: u64,
    ty: vk::IndexType,
    index_count: u32,
    first_index: u32,
) -> Result<()> {
    check_index_range(buffer.size, offset, ty, index_count, first_index)
}

fn check_index_range(
    size: u64,
    offset: u64,
    ty: vk::IndexType,
    index_count: u32,
    first_index: u32,
) -> Result<()> {
    ensure!(
        index_offset_aligned(offset, ty),
        "index buffer offset {offset} is not aligned to {} bytes",
        index_size(ty)
    );
    ensure!(
        offset < size,
        "index buffer offset {offset} is not inside the {size}-byte buffer"
    );
    let end = (first_index as u64 + index_count as u64) * index_size(ty);
    let available = size - offset;
    ensure!(
        end <= available,
        "indexed draw needs {end} bytes from offset {offset}, but only {available} are in the {size}-byte buffer"
    );
    Ok(())
}

/// Bytes one texel of `format` occupies, for the formats the host tests use.
/// `None` when the wrapper does not know the format, in which case a copy is
/// recorded without a full range check.
pub fn texel_bytes(format: vk::Format) -> Option<u32> {
    Some(match format {
        vk::Format::R8_UNORM => 1,
        vk::Format::R8G8_UNORM => 2,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => 4,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => 4,
        vk::Format::R16_SFLOAT => 2,
        vk::Format::R16G16_SFLOAT => 4,
        vk::Format::R32_SFLOAT => 4,
        vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R32G32B32_SFLOAT => 12,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

/// Bytes a [`vk::BufferImageCopy`] touches, given the format's texel size.
///
/// Zero row length and image height mean tightly packed; the row length is in
/// texels. The count ends at the last copied texel, so padding after the final
/// row and slice is not included and a minimally sized buffer is accepted.
/// `None` on arithmetic overflow or an empty extent.
pub fn buffer_image_bytes(region: &vk::BufferImageCopy, texel: u32) -> Option<u64> {
    let width = region.image_extent.width as u64;
    let height = region.image_extent.height as u64;
    let depth = region.image_extent.depth.max(1) as u64;
    let layers = region.image_subresource.layer_count.max(1) as u64;
    let row_stride = if region.buffer_row_length == 0 {
        width
    } else {
        region.buffer_row_length as u64
    };
    let image_rows = if region.buffer_image_height == 0 {
        height
    } else {
        region.buffer_image_height as u64
    };
    // Row of the final copied texel across every depth slice and array layer.
    let last_row = depth
        .checked_mul(layers)?
        .checked_sub(1)?
        .checked_mul(image_rows)?
        .checked_add(height.checked_sub(1)?)?;
    last_row
        .checked_mul(row_stride)?
        .checked_add(width)?
        .checked_mul(texel as u64)
}

fn check_range(capacity: u64, offset: u64, size: u64, what: &str) -> Result<()> {
    ensure!(size > 0, "{what} size is zero");
    let end = offset
        .checked_add(size)
        .ok_or_else(|| anyhow!("{what} range {offset}+{size} overflows"))?;
    ensure!(
        end <= capacity,
        "{what} range {offset}..{end} exceeds the {capacity}-byte buffer"
    );
    Ok(())
}

fn check_buffer_copy(src: &Buffer, dst: &Buffer, region: &vk::BufferCopy) -> Result<()> {
    // Byte-granular: VkBufferCopy only requires a nonzero size and in-bounds
    // ranges, so three u16 indices (six bytes) are a valid copy.
    check_range(src.size, region.src_offset, region.size, "copy source")?;
    check_range(dst.size, region.dst_offset, region.size, "copy destination")
}

/// Whether `[a_start, a_start + a_size)` and `[b_start, b_start + b_size)`
/// share a byte. The ranges are checked against their buffers first, so a
/// saturated end can only make two overflowed ranges look overlapping.
fn ranges_overlap(a_start: u64, a_size: u64, b_start: u64, b_size: u64) -> bool {
    let a_end = a_start.saturating_add(a_size);
    let b_end = b_start.saturating_add(b_size);
    a_start < b_end && b_start < a_end
}

/// Check every `VkBufferCopy` against both buffers, then the copies against
/// each other.
///
/// `VUID-vkCmdCopyBuffer-pRegions-00117` forbids any memory location from
/// being both a source and a destination of one command, and
/// `VUID-vkCmdCopyBuffer-pRegions-12482` forbids two destinations from
/// overlapping. Source regions may overlap each other.
fn check_buffer_copies(src: &Buffer, dst: &Buffer, regions: &[vk::BufferCopy]) -> Result<()> {
    for region in regions {
        check_buffer_copy(src, dst, region)?;
    }
    for (index, region) in regions.iter().enumerate() {
        for (other_index, other) in regions.iter().enumerate().skip(index + 1) {
            ensure!(
                !ranges_overlap(region.dst_offset, region.size, other.dst_offset, other.size),
                "copy destination regions {index} and {other_index} overlap"
            );
        }
    }
    if src.buffer == dst.buffer {
        for (source_index, source) in regions.iter().enumerate() {
            for (dest_index, dest) in regions.iter().enumerate() {
                ensure!(
                    !ranges_overlap(source.src_offset, source.size, dest.dst_offset, dest.size),
                    "copy source region {source_index} overlaps destination region {dest_index}"
                );
            }
        }
    }
    Ok(())
}

/// Record a buffer copy into `cmd` after checking every region against both
/// buffers and against each other.
///
/// [`CommandList::copy_buffer`] and `VkHost`'s command lists both record
/// through this, so a shape Vulkan forbids is refused before either records
/// it.
pub(crate) fn record_buffer_copy(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src: &Buffer,
    dst: &Buffer,
    regions: &[vk::BufferCopy],
) -> Result<()> {
    ensure!(!regions.is_empty(), "copy_buffer needs at least one region");
    check_buffer_copies(src, dst, regions)?;
    unsafe {
        device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, regions);
    }
    Ok(())
}

/// Buffer offset alignment a `VkBufferImageCopy` needs for `format`: the texel
/// block size, or 4 when the wrapper does not know it (which also matches the
/// depth/stencil rule).
fn buffer_image_alignment(format: vk::Format) -> u64 {
    texel_bytes(format).map_or(4, u64::from)
}

fn check_image_region(
    image: &Image,
    offset: vk::Offset3D,
    extent: vk::Extent3D,
    subresource: vk::ImageSubresourceLayers,
    what: &str,
) -> Result<()> {
    ensure!(
        offset.x >= 0 && offset.y >= 0 && offset.z >= 0,
        "{what} image offset ({}, {}, {}) is negative",
        offset.x,
        offset.y,
        offset.z
    );
    ensure!(
        extent.width > 0 && extent.height > 0 && extent.depth > 0,
        "{what} image extent is empty"
    );
    ensure!(
        subresource.mip_level == 0 && subresource.base_array_layer == 0,
        "{what} addresses a mip or layer this one-level image does not have"
    );
    ensure!(
        !subresource.aspect_mask.is_empty(),
        "{what} subresource has no aspect"
    );
    ensure!(
        image.aspect.contains(subresource.aspect_mask),
        "{what} subresource aspect {:#x} is not in the image's {:#x}",
        subresource.aspect_mask.as_raw(),
        image.aspect.as_raw()
    );
    ensure!(
        subresource.layer_count == 1,
        "{what} copies {} layers, but a copy region needs exactly one",
        subresource.layer_count
    );
    let end_x = offset.x as u64 + extent.width as u64;
    let end_y = offset.y as u64 + extent.height as u64;
    let end_z = offset.z as u64 + extent.depth as u64;
    ensure!(
        end_x <= image.extent.width as u64
            && end_y <= image.extent.height as u64
            && end_z <= image.extent.depth as u64,
        "{what} region {extent:?} at {offset:?} exceeds the image extent {:?}",
        image.extent
    );
    Ok(())
}

/// Check one `VkBufferImageCopy` against the buffer it reads (or writes) and
/// the image it addresses.
///
/// Beyond the image bounds, `VkBufferImageCopy` requires a zero or full row
/// length and image height (`VUID-VkBufferImageCopy-bufferRowLength-09101`,
/// `VUID-VkBufferImageCopy-bufferImageHeight-09102`); a shorter row length
/// describes overlapping rows that Vulkan refuses outright.
fn check_buffer_image_region(
    buffer: &Buffer,
    image: &Image,
    region: &vk::BufferImageCopy,
    what: &str,
) -> Result<()> {
    let alignment = buffer_image_alignment(image.format);
    ensure!(
        region.buffer_offset % alignment == 0,
        "{what} offset {} is not aligned to the {alignment}-byte texel block",
        region.buffer_offset
    );
    // VUID-VkBufferImageCopy-aspectMask-09103: a buffer copy names exactly
    // one aspect. Image-to-image copies may name depth and stencil together,
    // which is why this is not part of check_image_region.
    ensure!(
        region.image_subresource.aspect_mask.as_raw().count_ones() == 1,
        "{what} subresource aspect mask {:#x} must name exactly one aspect",
        region.image_subresource.aspect_mask.as_raw()
    );
    let extent = region.image_extent;
    ensure!(
        region.buffer_row_length == 0 || region.buffer_row_length >= extent.width,
        "{what} row length {} is shorter than the {}-texel row",
        region.buffer_row_length,
        extent.width
    );
    ensure!(
        region.buffer_image_height == 0 || region.buffer_image_height >= extent.height,
        "{what} image height {} is shorter than the {}-row extent",
        region.buffer_image_height,
        extent.height
    );
    check_image_region(
        image,
        region.image_offset,
        extent,
        region.image_subresource,
        what,
    )?;
    match texel_bytes(image.format) {
        Some(texel) => {
            let bytes = buffer_image_bytes(region, texel)
                .ok_or_else(|| anyhow!("{what} region byte count overflows"))?;
            check_range(buffer.size, region.buffer_offset, bytes, what)?;
        }
        None => ensure!(
            region.buffer_offset < buffer.size,
            "{what} offset {} is outside the {}-byte buffer",
            region.buffer_offset,
            buffer.size
        ),
    }
    Ok(())
}

/// Whether two copy extents, both validated to lie inside one mip and one
/// array layer, share a texel.
fn extents_overlap(
    a_offset: vk::Offset3D,
    a_extent: vk::Extent3D,
    b_offset: vk::Offset3D,
    b_extent: vk::Extent3D,
) -> bool {
    let overlap = |a: i32, a_len: u32, b: i32, b_len: u32| {
        let a_end = a as i64 + a_len as i64;
        let b_end = b as i64 + b_len as i64;
        (a as i64) < b_end && (b as i64) < a_end
    };
    overlap(a_offset.x, a_extent.width, b_offset.x, b_extent.width)
        && overlap(a_offset.y, a_extent.height, b_offset.y, b_extent.height)
        && overlap(a_offset.z, a_extent.depth, b_offset.z, b_extent.depth)
}

/// Whether two regions address the same mip and array layer, the only case in
/// which rectangle overlap means texel overlap. `check_image_region` has
/// already required one layer, so the base layer is the whole range.
fn same_subresource(a: vk::ImageSubresourceLayers, b: vk::ImageSubresourceLayers) -> bool {
    a.mip_level == b.mip_level && a.base_array_layer == b.base_array_layer
}

/// Check one region of an image-to-image copy against both images.
fn check_image_copy(src: &Image, dst: &Image, region: &vk::ImageCopy) -> Result<()> {
    check_image_region(
        src,
        region.src_offset,
        region.extent,
        region.src_subresource,
        "image copy source",
    )?;
    check_image_region(
        dst,
        region.dst_offset,
        region.extent,
        region.dst_subresource,
        "image copy destination",
    )?;
    Ok(())
}

/// Check every image copy region, then the regions against each other.
///
/// VUID-vkCmdCopyImage-pRegions-12484 forbids two destinations from sharing a
/// texel. VUID-vkCmdCopyImage-pRegions-00124 also forbids a source and a
/// destination region of one command from sharing one, which only the same
/// image can do.
fn check_image_copies(src: &Image, dst: &Image, regions: &[vk::ImageCopy]) -> Result<()> {
    for region in regions {
        check_image_copy(src, dst, region)?;
    }
    for (index, region) in regions.iter().enumerate() {
        for (other_index, other) in regions.iter().enumerate().skip(index + 1) {
            ensure!(
                !same_subresource(region.dst_subresource, other.dst_subresource)
                    || !extents_overlap(
                        region.dst_offset,
                        region.extent,
                        other.dst_offset,
                        other.extent
                    ),
                "image copy destination regions {index} and {other_index} overlap"
            );
        }
    }
    if src.image == dst.image {
        for (source_index, source) in regions.iter().enumerate() {
            for (dest_index, dest) in regions.iter().enumerate() {
                ensure!(
                    !same_subresource(source.src_subresource, dest.dst_subresource)
                        || !extents_overlap(
                            source.src_offset,
                            source.extent,
                            dest.dst_offset,
                            dest.extent
                        ),
                    "image copy source region {source_index} overlaps destination region {dest_index}"
                );
            }
        }
    }
    Ok(())
}

/// Check one `vkCmdClearColorImage` range against a one-level colour image.
fn check_clear_range(image: &Image, range: &vk::ImageSubresourceRange) -> Result<()> {
    ensure!(
        image.aspect.contains(vk::ImageAspectFlags::COLOR),
        "clear_color_image requires a colour image"
    );
    ensure!(
        range.aspect_mask == vk::ImageAspectFlags::COLOR,
        "clear_color_image range aspect {:#x} is not exactly the colour aspect",
        range.aspect_mask.as_raw()
    );
    // VUID-VkImageSubresourceRange-levelCount-01720 and -layerCount-01721: a
    // zero count addresses nothing and is invalid usage.
    ensure!(
        range.base_mip_level == 0
            && (range.level_count == 1 || range.level_count == vk::REMAINING_MIP_LEVELS)
            && range.base_array_layer == 0
            && (range.layer_count == 1 || range.layer_count == vk::REMAINING_ARRAY_LAYERS),
        "clear_color_image range addresses mips or layers this one-level image does not have"
    );
    Ok(())
}

/// One command buffer taken from a [`Frames`] slot.
///
/// The list borrows the frame ring, so only one submission can be recorded at
/// a time. Dropping a list without [`end`](Self::end)/[`submit`](Self::submit)
/// leaves the buffer recording; the ring resets it on the slot's next turn.
pub struct CommandList<'a> {
    device: &'a ash::Device,
    frames: &'a mut Frames,
    cmd: vk::CommandBuffer,
    barriers: Barriers,
    index: Option<IndexBinding>,
    recording: bool,
}

/// The index buffer and range the last [`bind_index_buffer`] selected, so
/// [`draw_indexed`] can check its range before recording.
#[derive(Clone, Copy)]
struct IndexBinding {
    offset: u64,
    size: u64,
    ty: vk::IndexType,
}

impl<'a> CommandList<'a> {
    /// Wait for the slot's previous submission, reset its pool and begin
    /// recording.
    pub fn begin(device: &'a ash::Device, frames: &'a mut Frames) -> Result<Self> {
        let cmd = frames.begin(device)?.cmd;
        Ok(Self {
            device,
            frames,
            cmd,
            barriers: Barriers::new(),
            index: None,
            recording: true,
        })
    }

    /// The underlying command buffer, for calls this wrapper does not cover.
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.cmd
    }

    /// Queue an image transition; [`barrier`](Self::barrier) records it.
    pub fn transition_image(&mut self, image: &Image, before: ResourceState, after: ResourceState) {
        self.barriers.transition_image(image, before, after);
    }

    /// Queue a buffer transition; [`barrier`](Self::barrier) records it.
    pub fn transition_buffer(
        &mut self,
        buffer: vk::Buffer,
        before: ResourceState,
        after: ResourceState,
    ) {
        self.barriers.transition_buffer(buffer, before, after);
    }

    /// Record every queued transition as one `vkCmdPipelineBarrier2` and
    /// clear the queue.
    pub fn barrier(&mut self) {
        self.barriers.record(self.device, self.cmd);
    }

    /// A stage/access memory barrier, for visibility that is not a resource
    /// transition (for example TRANSFER -> HOST before a mapped read).
    pub fn memory_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barriers = [memory_barrier_info(
            src_stage, src_access, dst_stage, dst_access,
        )];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        unsafe {
            self.device.cmd_pipeline_barrier2(self.cmd, &dependency);
        }
    }

    /// Copy buffer bytes. Every region is checked against both buffers.
    pub fn copy_buffer(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        record_buffer_copy(self.device, self.cmd, src, dst, regions)
    }

    /// Copy buffer bytes into an image in `layout`.
    pub fn copy_buffer_to_image(
        &mut self,
        src: &Buffer,
        dst: &Image,
        layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        ensure!(
            !regions.is_empty(),
            "copy_buffer_to_image needs at least one region"
        );
        for region in regions {
            check_buffer_image_region(src, dst, region, "buffer-to-image")?;
        }
        unsafe {
            self.device
                .cmd_copy_buffer_to_image(self.cmd, src.buffer, dst.image, layout, regions);
        }
        Ok(())
    }

    /// Copy image bytes into a buffer. Every region is checked against the
    /// image and the destination buffer.
    pub fn copy_image_to_buffer(
        &mut self,
        src: &Image,
        layout: vk::ImageLayout,
        dst: &Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        ensure!(
            !regions.is_empty(),
            "copy_image_to_buffer needs at least one region"
        );
        for region in regions {
            check_buffer_image_region(dst, src, region, "image-to-buffer")?;
        }
        unsafe {
            self.device
                .cmd_copy_image_to_buffer(self.cmd, src.image, layout, dst.buffer, regions);
        }
        Ok(())
    }

    /// Copy between images. Source and destination layouts are explicit
    /// because the transition that produced them may still be queued.
    pub fn copy_image(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) -> Result<()> {
        ensure!(!regions.is_empty(), "copy_image needs at least one region");
        check_image_copies(src, dst, regions)?;
        unsafe {
            self.device.cmd_copy_image(
                self.cmd, src.image, src_layout, dst.image, dst_layout, regions,
            );
        }
        Ok(())
    }

    /// Resolve a multisampled image into a single-sampled one.
    pub fn resolve_image(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageResolve],
    ) -> Result<()> {
        ensure!(
            !regions.is_empty(),
            "resolve_image needs at least one region"
        );
        for region in regions {
            check_image_region(
                src,
                region.src_offset,
                region.extent,
                region.src_subresource,
                "resolve source",
            )?;
            check_image_region(
                dst,
                region.dst_offset,
                region.extent,
                region.dst_subresource,
                "resolve destination",
            )?;
        }
        unsafe {
            self.device.cmd_resolve_image(
                self.cmd, src.image, src_layout, dst.image, dst_layout, regions,
            );
        }
        Ok(())
    }

    /// Clear a colour image in `layout`.
    pub fn clear_color_image(
        &mut self,
        image: &Image,
        layout: vk::ImageLayout,
        color: vk::ClearColorValue,
        ranges: &[vk::ImageSubresourceRange],
    ) -> Result<()> {
        ensure!(
            !ranges.is_empty(),
            "clear_color_image needs at least one range"
        );
        for range in ranges {
            check_clear_range(image, range)?;
        }
        unsafe {
            self.device
                .cmd_clear_color_image(self.cmd, image.image, layout, &color, ranges);
        }
        Ok(())
    }

    /// Begin a dynamic-rendering pass. The caller must already have moved the
    /// attachments into the layouts named by `info`.
    ///
    /// `VUID-VkRenderingInfo-None-08994`/`-08995` require a nonzero render
    /// area, so an empty one is refused instead of recorded.
    pub fn begin_rendering(&mut self, info: &vk::RenderingInfo) -> Result<()> {
        let extent = info.render_area.extent;
        ensure!(
            extent.width > 0 && extent.height > 0,
            "render area {}x{} is empty",
            extent.width,
            extent.height
        );
        unsafe { self.device.cmd_begin_rendering(self.cmd, info) };
        Ok(())
    }

    pub fn end_rendering(&mut self) {
        unsafe { self.device.cmd_end_rendering(self.cmd) };
    }

    pub fn bind_graphics(&mut self, pipeline: vk::Pipeline) {
        unsafe {
            self.device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    pub fn bind_compute(&mut self, pipeline: vk::Pipeline) {
        unsafe {
            self.device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        }
    }

    /// Bind descriptor sets whose every declared binding has been written.
    ///
    /// A statically used descriptor that was never written is invalid usage
    /// (`VUID-vkCmdDispatch-None-08114`), and the wrapper cannot know which
    /// bindings a shader uses, so it requires the whole set.
    pub fn bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> Result<()> {
        for (index, set) in sets.iter().enumerate() {
            if let Some(binding) = set.unwritten() {
                return Err(anyhow!(
                    "descriptor set {} binding {binding} was not written",
                    first_set as u64 + index as u64
                ));
            }
        }
        let handles: Vec<vk::DescriptorSet> = sets.iter().map(DescriptorSet::handle).collect();
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                bind_point,
                layout,
                first_set,
                &handles,
                dynamic_offsets,
            );
        }
        Ok(())
    }

    pub fn push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) {
        unsafe {
            self.device
                .cmd_push_constants(self.cmd, layout, stages, offset, data);
        }
    }

    pub fn set_viewport(&mut self, viewports: &[vk::Viewport]) {
        unsafe { self.device.cmd_set_viewport(self.cmd, 0, viewports) };
    }

    pub fn set_scissor(&mut self, scissors: &[vk::Rect2D]) {
        unsafe { self.device.cmd_set_scissor(self.cmd, 0, scissors) };
    }

    pub fn bind_vertex_buffer(&mut self, binding: u32, buffer: vk::Buffer, offset: u64) {
        unsafe {
            self.device
                .cmd_bind_vertex_buffers(self.cmd, binding, &[buffer], &[offset]);
        }
    }

    /// Bind an index buffer. `offset` must be aligned to the index size and
    /// inside `buffer` (`VUID-vkCmdBindIndexBuffer-offset-08782`), so the
    /// bound range is known when [`draw_indexed`](Self::draw_indexed) checks.
    pub fn bind_index_buffer(
        &mut self,
        buffer: &Buffer,
        offset: u64,
        ty: vk::IndexType,
    ) -> Result<()> {
        check_index_range(buffer.size, offset, ty, 0, 0)?;
        self.index = Some(IndexBinding {
            offset,
            size: buffer.size,
            ty,
        });
        unsafe {
            self.device
                .cmd_bind_index_buffer(self.cmd, buffer.buffer, offset, ty);
        }
        Ok(())
    }

    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        unsafe {
            self.device.cmd_draw(
                self.cmd,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        }
    }

    /// Record an indexed draw, after checking its index range against the
    /// buffer [`bind_index_buffer`](Self::bind_index_buffer) selected.
    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Result<()> {
        let binding = self
            .index
            .ok_or_else(|| anyhow!("draw_indexed needs a bound index buffer"))?;
        check_index_range(
            binding.size,
            binding.offset,
            binding.ty,
            index_count,
            first_index,
        )?;
        unsafe {
            self.device.cmd_draw_indexed(
                self.cmd,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
        Ok(())
    }

    pub fn dispatch(&mut self, group_count_x: u32, group_count_y: u32, group_count_z: u32) {
        unsafe {
            self.device
                .cmd_dispatch(self.cmd, group_count_x, group_count_y, group_count_z);
        }
    }

    /// End recording. Called by [`submit`](Self::submit) when the caller did
    /// not end the list explicitly.
    pub fn end(&mut self) -> Result<()> {
        ensure!(self.recording, "command list is not recording");
        unsafe { self.device.end_command_buffer(self.cmd)? };
        self.recording = false;
        Ok(())
    }

    /// End the buffer if needed, submit it through the frame timeline with
    /// `waits` and `signals`, and return the timeline value to wait on.
    pub fn submit(
        mut self,
        queue: vk::Queue,
        waits: &[vk::SemaphoreSubmitInfo],
        signals: &[vk::SemaphoreSubmitInfo],
    ) -> Result<u64> {
        if self.recording {
            self.end()?;
        }
        self.frames.submit_ended(self.device, queue, waits, signals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Allocation;

    fn buffer(size: u64) -> Buffer {
        Buffer {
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
        }
    }

    fn image(width: u32, height: u32) -> Image {
        Image {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            allocation: Allocation {
                block: 0,
                offset: 0,
                size: 1,
                memory: vk::DeviceMemory::null(),
                mapped: None,
            },
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            layout: std::sync::Arc::new(std::sync::Mutex::new(vk::ImageLayout::UNDEFINED)),
        }
    }

    #[test]
    fn index_arithmetic_matches_the_index_type() {
        assert_eq!(index_size(vk::IndexType::UINT16), 2);
        assert_eq!(index_size(vk::IndexType::UINT32), 4);
        assert_eq!(index_bytes(6, vk::IndexType::UINT16), 12);
        assert_eq!(index_bytes(6, vk::IndexType::UINT32), 24);
        assert!(index_offset_aligned(2, vk::IndexType::UINT16));
        assert!(!index_offset_aligned(1, vk::IndexType::UINT16));
        assert!(index_offset_aligned(4, vk::IndexType::UINT32));
        assert!(!index_offset_aligned(2, vk::IndexType::UINT32));
    }

    #[test]
    fn buffer_image_offsets_use_the_texel_block_size() {
        assert_eq!(buffer_image_alignment(vk::Format::R8_UNORM), 1);
        assert_eq!(buffer_image_alignment(vk::Format::R8G8B8A8_UNORM), 4);
        assert_eq!(buffer_image_alignment(vk::Format::R32G32B32A32_SFLOAT), 16);
        // Unknown (depth) formats keep the four-byte rule.
        assert_eq!(buffer_image_alignment(vk::Format::D32_SFLOAT), 4);
    }

    #[test]
    fn buffer_image_bytes_defaults_to_tightly_packed() {
        let region = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            })
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            );
        assert_eq!(buffer_image_bytes(&region, 4), Some(64 * 64 * 4));
        let two_layers = region.image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(2),
        );
        assert_eq!(buffer_image_bytes(&two_layers, 4), Some(64 * 64 * 4 * 2));
    }

    #[test]
    fn buffer_image_bytes_stops_at_the_last_texel() {
        let region = vk::BufferImageCopy::default()
            .buffer_row_length(96)
            .buffer_image_height(80)
            .image_extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            })
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            );
        // 63 row strides plus the last row's 64 texels; the 16 padding rows
        // after the final copied row are not touched.
        assert_eq!(buffer_image_bytes(&region, 4), Some((63 * 96 + 64) * 4));
        assert_eq!(buffer_image_bytes(&region, 4), Some(24_448));
        let two_layers = region.image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(2),
        );
        // Layer 1 starts 80 padded rows after layer 0.
        assert_eq!(
            buffer_image_bytes(&two_layers, 4),
            Some((80 + 63) * 96 * 4 + 64 * 4)
        );
        // A buffer of exactly the touched size is enough.
        let touched = buffer_image_bytes(&region, 4).unwrap();
        assert!(check_range(touched, 0, touched, "test").is_ok());
        assert!(check_range(touched - 1, 0, touched, "test").is_err());
        let overflow = region
            .buffer_row_length(u32::MAX)
            .buffer_image_height(u32::MAX)
            .image_extent(vk::Extent3D {
                width: u32::MAX,
                height: u32::MAX,
                depth: u32::MAX,
            });
        assert_eq!(buffer_image_bytes(&overflow, 4), None);
    }

    #[test]
    fn buffer_copy_ranges_are_checked() {
        let src = buffer(64);
        let dst = buffer(32);
        assert!(check_buffer_copy(
            &src,
            &dst,
            &vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(32)
        )
        .is_ok());
        // Past the destination.
        assert!(check_buffer_copy(
            &src,
            &dst,
            &vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(64)
        )
        .is_err());
        // Past the source.
        assert!(check_buffer_copy(
            &src,
            &dst,
            &vk::BufferCopy::default()
                .src_offset(32)
                .dst_offset(0)
                .size(48)
        )
        .is_err());
        // Copies are byte-granular: three u16 indices at offset 2 are legal.
        assert!(check_buffer_copy(
            &src,
            &dst,
            &vk::BufferCopy::default()
                .src_offset(2)
                .dst_offset(2)
                .size(6)
        )
        .is_ok());
        // Zero size and overflow are refused.
        for region in [
            vk::BufferCopy::default().size(0),
            vk::BufferCopy::default().src_offset(u64::MAX).size(4),
        ] {
            assert!(check_buffer_copy(&src, &dst, &region).is_err());
        }
    }

    #[test]
    fn image_regions_stay_inside_the_image() {
        let image = image(64, 64);
        let inside = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            })
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            );
        assert!(check_image_region(
            &image,
            inside.image_offset,
            inside.image_extent,
            inside.image_subresource,
            "test"
        )
        .is_ok());
        let too_wide = inside.image_extent(vk::Extent3D {
            width: 65,
            height: 64,
            depth: 1,
        });
        assert!(check_image_region(
            &image,
            too_wide.image_offset,
            too_wide.image_extent,
            too_wide.image_subresource,
            "test"
        )
        .is_err());
        let two_layers = inside.image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(2),
        );
        assert!(check_image_region(
            &image,
            two_layers.image_offset,
            two_layers.image_extent,
            two_layers.image_subresource,
            "test"
        )
        .is_err());
        assert!(check_image_region(
            &image,
            vk::Offset3D { x: -1, y: 0, z: 0 },
            inside.image_extent,
            inside.image_subresource,
            "test"
        )
        .is_err());
        // A copy region names exactly one aspect of the image.
        let mixed = inside.image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH)
                .layer_count(1),
        );
        assert!(check_image_region(
            &image,
            mixed.image_offset,
            mixed.image_extent,
            mixed.image_subresource,
            "test"
        )
        .is_err());
        let with_depth = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .layer_count(1);
        assert!(check_image_region(
            &image,
            vk::Offset3D::default(),
            inside.image_extent,
            with_depth,
            "test"
        )
        .is_err());
    }

    fn copy(src_offset: u64, dst_offset: u64, size: u64) -> vk::BufferCopy {
        vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size)
    }

    fn subresource() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1)
    }

    /// Two fake buffers need distinct handles: a copy's overlap rule only
    /// applies to one buffer.
    fn buffer_on(size: u64, handle: u64) -> Buffer {
        let mut buffer = buffer(size);
        buffer.buffer = unsafe { std::mem::transmute::<u64, vk::Buffer>(handle) };
        buffer
    }

    fn image_on(width: u32, height: u32, handle: u64) -> Image {
        let mut image = image(width, height);
        image.image = unsafe { std::mem::transmute::<u64, vk::Image>(handle) };
        image
    }

    #[test]
    fn buffer_copies_meet_the_end_and_may_not_overlap() {
        let src = buffer_on(64, 1);
        let dst = buffer_on(64, 2);
        // At the very end, one past it, and byte-granular offsets.
        assert!(check_buffer_copies(&src, &dst, &[copy(60, 0, 4)]).is_ok());
        assert!(check_buffer_copies(&src, &dst, &[copy(61, 0, 4)]).is_err());
        assert!(check_buffer_copies(&src, &dst, &[copy(1, 3, 4)]).is_ok());
        assert!(check_buffer_copies(&src, &dst, &[copy(0, 61, 4)]).is_err());
        assert!(check_buffer_copies(&src, &dst, &[copy(0, 0, 65)]).is_err());

        // A self copy is only legal when source and destination are disjoint
        // (VUID-vkCmdCopyBuffer-pRegions-00117).
        assert!(check_buffer_copies(&src, &src, &[copy(0, 32, 16)]).is_ok());
        assert!(check_buffer_copies(&src, &src, &[copy(0, 8, 16)]).is_err());
        // Adjacent regions are disjoint; source regions may overlap.
        assert!(check_buffer_copies(&src, &dst, &[copy(0, 0, 16), copy(16, 16, 16)]).is_ok());
        assert!(check_buffer_copies(&src, &dst, &[copy(0, 0, 16), copy(8, 16, 16)]).is_ok());
        // Two destinations may not share a byte (pRegions-12482).
        assert!(check_buffer_copies(&src, &dst, &[copy(0, 0, 16), copy(16, 8, 16)]).is_err());
    }

    #[test]
    fn indexed_draws_stay_inside_the_index_buffer() {
        // Six u16 indices.
        let indices = buffer(12);
        let ty = vk::IndexType::UINT16;
        // Zero indices never read the buffer, even at the end of it.
        assert!(check_indexed_draw(&indices, 0, ty, 0, 6).is_ok());
        // One index at the end is exactly the last two bytes.
        assert!(check_indexed_draw(&indices, 0, ty, 1, 5).is_ok());
        // One more index, or a first index past the range, does not fit.
        assert!(check_indexed_draw(&indices, 0, ty, 7, 0).is_err());
        assert!(check_indexed_draw(&indices, 0, ty, 1, 6).is_err());
        // Counts are widened before they are multiplied, so the check cannot
        // overflow or wrap.
        assert!(check_indexed_draw(&indices, 0, ty, u32::MAX, u32::MAX).is_err());
        // The bound offset must be aligned and inside the buffer.
        assert!(check_indexed_draw(&indices, 2, ty, 5, 0).is_ok());
        assert!(check_indexed_draw(&indices, 1, ty, 0, 0).is_err());
        assert!(check_indexed_draw(&indices, 12, ty, 0, 0).is_err());
    }

    fn buffer_image_copy(
        row_length: u32,
        image_height: u32,
        extent: vk::Extent3D,
    ) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .buffer_row_length(row_length)
            .buffer_image_height(image_height)
            .image_extent(extent)
            .image_subresource(subresource())
    }

    #[test]
    fn buffer_image_regions_respect_rows_and_aspects() {
        let image = image(8, 8);
        let buffer = buffer(256);
        let one_row = vk::Extent3D {
            width: 8,
            height: 1,
            depth: 1,
        };
        // One row at the top and at the image's last row fit exactly.
        let first = buffer_image_copy(0, 0, one_row);
        assert!(check_buffer_image_region(&buffer, &image, &first, "test").is_ok());
        let last_row = first.image_offset(vk::Offset3D { x: 0, y: 7, z: 0 });
        assert!(check_buffer_image_region(&buffer, &image, &last_row, "test").is_ok());
        // One row past the image is refused.
        let past = first.image_offset(vk::Offset3D { x: 0, y: 8, z: 0 });
        assert!(check_buffer_image_region(&buffer, &image, &past, "test").is_err());
        // A row length or image height shorter than the extent describes
        // overlapping rows (VUID-VkBufferImageCopy-bufferRowLength-09101 and
        // -bufferImageHeight-09102).
        let short_row = buffer_image_copy(4, 0, one_row);
        assert!(check_buffer_image_region(&buffer, &image, &short_row, "test").is_err());
        let two_rows = vk::Extent3D {
            width: 8,
            height: 2,
            depth: 1,
        };
        let short_height = buffer_image_copy(8, 1, two_rows);
        assert!(check_buffer_image_region(&buffer, &image, &short_height, "test").is_err());
        // A multi-bit or foreign aspect is invalid.
        let mixed = buffer_image_copy(0, 0, one_row).image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH)
                .layer_count(1),
        );
        assert!(check_buffer_image_region(&buffer, &image, &mixed, "test").is_err());
        // The source range is checked against the buffer, and offsets follow
        // the texel block size.
        let past_buffer = buffer_image_copy(0, 0, one_row).buffer_offset(250);
        assert!(check_buffer_image_region(&buffer, &image, &past_buffer, "test").is_err());
        let unaligned = buffer_image_copy(0, 0, one_row).buffer_offset(2);
        assert!(check_buffer_image_region(&buffer, &image, &unaligned, "test").is_err());
    }

    #[test]
    fn buffer_image_overflow_is_an_error_not_an_unchecked_copy() {
        // The extent fits the image, but its row count overflows the u64 byte
        // count; the command path must refuse instead of recording a copy with
        // no range check.
        let huge = image(u32::MAX, u32::MAX);
        let buffer = buffer(64);
        let region = vk::BufferImageCopy::default()
            .buffer_row_length(u32::MAX)
            .buffer_image_height(u32::MAX)
            .image_extent(vk::Extent3D {
                width: u32::MAX,
                height: u32::MAX,
                depth: 1,
            })
            .image_subresource(subresource());
        let error = check_buffer_image_region(&buffer, &huge, &region, "test").unwrap_err();
        assert!(error.to_string().contains("overflows"), "{error}");
    }

    #[test]
    fn image_copy_regions_must_not_overlap() {
        let src = image_on(8, 8, 1);
        let dst = image_on(8, 8, 2);
        let region = |y: i32| {
            vk::ImageCopy::default()
                .extent(vk::Extent3D {
                    width: 8,
                    height: 1,
                    depth: 1,
                })
                .dst_offset(vk::Offset3D { x: 0, y, z: 0 })
                .src_subresource(subresource())
                .dst_subresource(subresource())
        };
        assert!(check_image_copies(&src, &dst, &[region(0)]).is_ok());
        // Two destinations may not share a texel (pRegions-12484).
        assert!(check_image_copies(&src, &dst, &[region(0), region(0)]).is_err());
        assert!(check_image_copies(&src, &dst, &[region(0), region(1)]).is_ok());
        // Copying a region of one image onto itself is a source/destination
        // overlap (pRegions-00124); moving it to another row is not.
        let self_copy = vk::ImageCopy::default()
            .extent(vk::Extent3D {
                width: 8,
                height: 1,
                depth: 1,
            })
            .src_subresource(subresource())
            .dst_subresource(subresource());
        assert!(check_image_copies(&src, &src, &[self_copy]).is_err());
        let moved = self_copy.dst_offset(vk::Offset3D { x: 0, y: 4, z: 0 });
        assert!(check_image_copies(&src, &src, &[moved]).is_ok());
    }

    #[test]
    fn image_copies_may_name_depth_and_stencil_together() {
        // VkImageSubresourceLayers allows DEPTH | STENCIL for image-to-image
        // copies; the single-aspect rule belongs to VkBufferImageCopy.
        let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let mut src = image_on(8, 8, 3);
        src.aspect = depth_stencil;
        let mut dst = image_on(8, 8, 4);
        dst.aspect = depth_stencil;
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(depth_stencil)
            .layer_count(1);
        let region = vk::ImageCopy::default()
            .extent(vk::Extent3D {
                width: 8,
                height: 8,
                depth: 1,
            })
            .src_subresource(layers)
            .dst_subresource(layers);
        assert!(check_image_copies(&src, &dst, &[region]).is_ok());

        // Buffer/image copies still name exactly one aspect.
        let region = vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .image_subresource(layers);
        assert!(check_buffer_image_region(&buffer(64), &dst, &region, "test").is_err());
    }

    #[test]
    fn clear_ranges_need_one_level_and_layer() {
        let image = image(8, 8);
        let full = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        assert!(check_clear_range(&image, &full).is_ok());
        // REMAINING_* is one level and one layer on this image.
        let remaining = full
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        assert!(check_clear_range(&image, &remaining).is_ok());
        // A zero count is invalid usage, not an empty clear.
        assert!(check_clear_range(&image, &full.level_count(0)).is_err());
        assert!(check_clear_range(&image, &full.layer_count(0)).is_err());
        // A mip or layer the image does not have is refused.
        assert!(check_clear_range(&image, &full.base_mip_level(1)).is_err());
        assert!(check_clear_range(&image, &full.base_array_layer(1)).is_err());
        // Only the colour aspect is legal on a colour image.
        assert!(check_clear_range(
            &image,
            &full.aspect_mask(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH)
        )
        .is_err());
    }
}
