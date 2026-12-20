//! RFC 0011 F2b: the device-free rules of `VkHost`'s `A8Unorm` fallback, with
//! no Vulkan object in them, so each is unit-tested without a device.
//!
//! - [`variants`] is section 6.5's pipeline variants: one per allowed
//!   combination of per-attachment paths. [`select`] is the draw's choice
//!   among them, and the `"a8 blending"` refusal when a pass attaches a
//!   fallback view where the pipeline blends.
//! - [`pass_paths`] is the path of each colour attachment of a pass.
//! - [`fallback_clear`] is section 7.2's clear remap.
//! - [`staging_plan`] is section 6.7's cross-path copy: the regions of the
//!   two buffer copies that stand in for the `vkCmdCopyImage` Vulkan forbids
//!   between an alpha format and a colour one.

use ash::vk;
use gantry_host_api::device::{A8Path, A8Support};
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::{Format, TextureDesc};
use gantry_host_api::{GpuError, GpuResult};

use super::metrics::{MetricStage, PipelineMetrics};
use super::shaders::{export_wrapper, Module};
use super::textures::a8_path;

/// What a blend that the fallback cannot carry is refused as (RFC 0011
/// section 7.5): at pipeline creation when no combination is left, at the
/// draw that attaches a fallback view where the pipeline blends.
pub(crate) const A8_BLENDING: GpuError = GpuError::Unsupported("a8 blending");

/// (RFC 0011 section 7.5) The refusal of an `A8Unorm` view as an input
/// attachment: `VUID-VkWriteDescriptorSet-descriptorType-00336` requires the
/// identity swizzle on an input-attachment descriptor, so a fallback view
/// would read `(r, 0, 0, 1)`. `HostGpu` has no input attachments today (no
/// local read and no usage flag), so nothing raises it yet; it is the row
/// for the change that adds them.
#[allow(dead_code)]
pub(crate) const A8_INPUT_ATTACHMENT: GpuError = GpuError::Unsupported("a8 input attachment");

/// The path of each colour attachment: `None` for a target that is not
/// `A8Unorm`, which has no path.
pub(crate) type Paths = Vec<Option<A8Path>>;

/// (RFC 0011 section 6.5) Every allowed combination of per-attachment
/// paths of a pipeline with `targets`, native first at each A8 target, so
/// the first combination is the all-native one whenever it is allowed.
///
/// - A target that is not `A8Unorm` has no path; it is the same in every
///   variant.
/// - A native A8 target needs `native.render_target`, and may blend. A
///   fallback target needs `fallback`, since `render_target` is in
///   `FALLBACK_USAGE`, and is not built when the target blends: the `R8_UNORM`
///   attachment would blend its red channel with the colour factors, which is
///   not D3D12's alpha blend (section 7.5).
///
/// A target no path can carry is `"a8 blending"` when it blends and the host
/// has the fallback (blending is what leaves it none), and `"render target
/// format"` when the rule has no path for an A8 target at all, as a format
/// the device cannot render to is refused everywhere else. The count is at
/// most `2^N` for `N` A8 targets.
fn slot_a8_options(
    target: Option<&RenderTargetState>,
    rule: &A8Support,
) -> GpuResult<Vec<Option<A8Path>>> {
    let Some(target) = target else {
        return Ok(vec![None]);
    };
    if target.format != Format::A8Unorm {
        return Ok(vec![None]);
    }
    let blends = target.blend.enabled;
    let mut options = Vec::new();
    if rule.native.render_target {
        options.push(Some(A8Path::Native));
    }
    if rule.fallback && !blends {
        options.push(Some(A8Path::Fallback));
    }
    if options.is_empty() {
        return Err(if blends && rule.fallback {
            A8_BLENDING
        } else {
            GpuError::Unsupported("render target format")
        });
    }
    Ok(options)
}

fn combine_a8_options<'a>(
    targets: impl IntoIterator<Item = Option<&'a RenderTargetState>>,
    rule: &A8Support,
) -> GpuResult<Vec<Paths>> {
    let mut combinations: Vec<Paths> = vec![Vec::new()];
    for target in targets {
        let options = slot_a8_options(target, rule)?;
        combinations = combinations
            .into_iter()
            .flat_map(|prefix| {
                options.iter().map(move |&option| {
                    let mut next = prefix.clone();
                    next.push(option);
                    next
                })
            })
            .collect();
    }
    Ok(combinations)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn variants(targets: &[RenderTargetState], rule: &A8Support) -> GpuResult<Vec<Paths>> {
    combine_a8_options(targets.iter().map(Some), rule)
}

/// [`variants`] over sparse render-target slots (`None` leaves the slot unused with `None` path).
pub(crate) fn variants_slots(
    targets: &[Option<RenderTargetState>],
    rule: &A8Support,
) -> GpuResult<Vec<Paths>> {
    combine_a8_options(targets.iter().map(Option::as_ref), rule)
}

/// [`variants`] for a device that takes `max_color_attachments` colour
/// targets. The count is checked first, as `Unsupported("render target
/// count")` (the row [`graphics_state_with`](super::shaders::graphics_state_with)
/// would give), because the combinations are `2^N` for `N` A8 targets: an
/// oversized description must be refused before any of them is allocated. The
/// device's limit is the only guard; there is no other cap on variants.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bounded_variants(
    targets: &[RenderTargetState],
    rule: &A8Support,
    max_color_attachments: u32,
) -> GpuResult<Vec<Paths>> {
    if targets.len() > max_color_attachments as usize {
        return Err(GpuError::Unsupported("render target count"));
    }
    variants(targets, rule)
}

/// [`variants_slots`] bounded by `max_color_attachments`.
pub(crate) fn bounded_variants_slots(
    targets: &[Option<RenderTargetState>],
    rule: &A8Support,
    max_color_attachments: u32,
) -> GpuResult<Vec<Paths>> {
    if targets.len() > max_color_attachments as usize {
        return Err(GpuError::Unsupported("render target count"));
    }
    variants_slots(targets, rule)
}

/// (RFC 0011 section 7.3) The fragment module of each of `combinations`: the
/// shader's own (`None`) for a variant with no fallback location, else the
/// module `export_wrapper` rewrites at that variant's fallback locations, one
/// module per set. A rewritten module goes through `check`, which the host
/// makes the same scan, entry-point, push-block and output rows as any other
/// module gets: the wrapper has no bypass.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fragment_modules(
    fragment: &[u32],
    entry_point: &str,
    combinations: &[Paths],
    check: impl FnMut(&Module) -> GpuResult<()>,
) -> GpuResult<Vec<Option<Vec<u32>>>> {
    fragment_modules_with_metrics(fragment, entry_point, combinations, None, check)
}

pub(crate) fn fragment_modules_with_metrics(
    fragment: &[u32],
    entry_point: &str,
    combinations: &[Paths],
    metrics: Option<&PipelineMetrics>,
    mut check: impl FnMut(&Module) -> GpuResult<()>,
) -> GpuResult<Vec<Option<Vec<u32>>>> {
    let mut modules = Vec::with_capacity(combinations.len());
    for paths in combinations {
        let locations: Vec<u32> = paths
            .iter()
            .enumerate()
            .filter(|(_, path)| **path == Some(A8Path::Fallback))
            .map(|(index, _)| index as u32)
            .collect();
        if locations.is_empty() {
            modules.push(None);
            continue;
        }
        let wrap_t0 = metrics.map(PipelineMetrics::start_timer);
        let words = export_wrapper(fragment, entry_point, &locations)?;
        if let (Some(metrics), Some(t0)) = (metrics, wrap_t0) {
            metrics.record_a8_export_wrapper(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        let scan_t0 = metrics.map(PipelineMetrics::start_timer);
        let scanned = Module::scan(&words)?;
        if let (Some(metrics), Some(t0)) = (metrics, scan_t0) {
            metrics.record_module_scan(
                MetricStage::FragmentA8Wrapper,
                false,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        check(&scanned)?;
        modules.push(Some(words));
    }
    Ok(modules)
}

/// The path of each colour attachment of a pass over textures `colors`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pass_paths<'a>(
    colors: impl IntoIterator<Item = &'a TextureDesc>,
    rule: &A8Support,
) -> Paths {
    colors.into_iter().map(|desc| a8_path(desc, rule)).collect()
}

/// [`pass_paths`] over sparse colour attachment slots.
pub(crate) fn pass_paths_slots<'a>(
    colors: impl IntoIterator<Item = Option<&'a TextureDesc>>,
    rule: &A8Support,
) -> Paths {
    colors
        .into_iter()
        .map(|slot| slot.and_then(|desc| a8_path(desc, rule)))
        .collect()
}

/// (RFC 0011 section 6.5) The variant a draw uses: the one whose
/// per-attachment paths are the open pass's, by index into `variants`. A
/// pass that attaches a fallback view at a location the pipeline blends has
/// no variant and is `"a8 blending"`; any other mismatch is the draw's
/// attachment mismatch, which the formats check reports first.
pub(crate) fn select<'a>(
    variants: impl IntoIterator<Item = &'a Paths>,
    blends: &[bool],
    pass: &[Option<A8Path>],
) -> GpuResult<usize> {
    if let Some(index) = variants
        .into_iter()
        .position(|paths| paths.as_slice() == pass)
    {
        return Ok(index);
    }
    let blended_fallback = pass
        .iter()
        .zip(blends)
        .any(|(path, &blends)| *path == Some(A8Path::Fallback) && blends);
    Err(if blended_fallback {
        A8_BLENDING
    } else {
        GpuError::InvalidArgument("draw attachments do not match the pipeline")
    })
}

/// (RFC 0011 section 7.2) What a clear of a fallback texture records: the
/// colour's alpha in R, `(c[3], 0, 0, 0)`, because the image is `R8_UNORM`
/// and its byte is the alpha. A native texture and every other format record
/// the colour as given.
pub(crate) fn fallback_clear(path: Option<A8Path>, color: [f32; 4]) -> [f32; 4] {
    match path {
        Some(A8Path::Fallback) => [color[3], 0.0, 0.0, 0.0],
        _ => color,
    }
}

/// Whether a copy from `src` to `dst` goes between an `A8Unorm` texture of
/// one path and one of the other, which `vkCmdCopyImage` cannot do
/// (`VUID-vkCmdCopyImage-srcImage-01548`): a native alpha format is not
/// size-compatible with `R8_UNORM`.
pub(crate) fn crosses_paths(src: &TextureDesc, dst: &TextureDesc, rule: &A8Support) -> bool {
    match (a8_path(src, rule), a8_path(dst, rule)) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}

/// One cross-path copy: a staging buffer of `size` bytes, and for each region
/// of the image copy the image-to-buffer copy and the buffer-to-image copy
/// that carries the same bytes.
#[derive(Clone, Debug)]
pub(crate) struct StagingPlan {
    pub(crate) size: u64,
    pub(crate) regions: Vec<(vk::BufferImageCopy, vk::BufferImageCopy)>,
}

/// (RFC 0011 section 6.7) The staging copy standing in for `regions`, the
/// `vkCmdCopyImage` regions of an `A8Unorm` -> `A8Unorm` copy between paths.
/// Both images hold one byte per texel (the alpha), so the staging buffer
/// holds each region's `width * height * depth * layers` bytes, tightly
/// packed one region after another, and the copy is byte-identical.
pub(crate) fn staging_plan(regions: &[vk::ImageCopy]) -> StagingPlan {
    let mut size = 0u64;
    let mut planned = Vec::with_capacity(regions.len());
    for region in regions {
        let extent = region.extent;
        let layers = u64::from(region.src_subresource.layer_count);
        let bytes =
            u64::from(extent.width) * u64::from(extent.height) * u64::from(extent.depth) * layers;
        // Tightly packed: a row length and image height of 0 mean the
        // region's own extent.
        let side = |subresource, offset| vk::BufferImageCopy {
            buffer_offset: size,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: subresource,
            image_offset: offset,
            image_extent: extent,
        };
        planned.push((
            side(region.src_subresource, region.src_offset),
            side(region.dst_subresource, region.dst_offset),
        ));
        size += bytes;
    }
    StagingPlan {
        size,
        regions: planned,
    }
}
