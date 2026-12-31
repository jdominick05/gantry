use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gfx10_spv::spirv::TextureReflection;

use crate::context::UpdateAfterBindLimits;
use crate::descriptors::DescriptorSizes;

/// How many slots each array of the fixed set holds (RFC 0013 section 8.3).
///
/// The three arrays have separate budgets: a bindless heap names far more
/// images than samplers (D3D12 caps a shader-visible sampler heap at 2,048
/// and equal descriptions share one slot), and a sampled-image slot and a
/// storage-image slot are not interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotCounts {
    /// Binding 0, the `SAMPLED_IMAGE` array.
    pub images: u32,
    /// Binding 1, the `SAMPLER` array.
    pub samplers: u32,
    /// Binding 2, the `STORAGE_IMAGE` array.
    pub storage_images: u32,
}

impl SlotCounts {
    /// What `VkHost` asks of the device: 65,536 sampled-image slots, 2,049
    /// sampler slots (slot 0, the null sampler, plus D3D12's 2,048-sampler
    /// heap), and 32,768 storage-image slots. The proposal is not a floor
    /// this host enforces: the device lowers each count to what its limits
    /// hold, and [`Self::shortfalls`] names the arrays that fell short.
    pub const BINDLESS: Self = Self {
        images: TextureReflection::IMAGE_SLOTS,
        samplers: TextureReflection::SAMPLER_SLOTS,
        storage_images: TextureReflection::STORAGE_IMAGE_SLOTS,
    };

    /// The same count for every array.
    pub const fn uniform(count: u32) -> Self {
        Self {
            images: count,
            samplers: count,
            storage_images: count,
        }
    }

    /// The smallest of the three counts.
    pub fn least(self) -> u32 {
        self.images.min(self.samplers).min(self.storage_images)
    }

    /// The arrays holding fewer slots than `target`, by the name the
    /// refusal of that array's exhaustion uses (`"image slots exhausted"`,
    /// `"sampler slots exhausted"`, `"storage slots exhausted"`). Empty when
    /// the device reaches the target.
    pub fn shortfalls(self, target: Self) -> Vec<&'static str> {
        let mut short = Vec::new();
        if self.images < target.images {
            short.push("image slots exhausted");
        }
        if self.samplers < target.samplers {
            short.push("sampler slots exhausted");
        }
        if self.storage_images < target.storage_images {
            short.push("storage slots exhausted");
        }
        short
    }
}

/// The byte offsets of the three bindings in the set layout, which the driver
/// reports (`vkGetDescriptorSetLayoutBindingOffsetEXT`) and which count
/// against each array's descriptor-buffer range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindingOffsets {
    pub images: u64,
    pub samplers: u64,
    pub storage_images: u64,
}

/// `wanted`, clamped by the per-stage limits and by the descriptor-buffer
/// ranges.
///
/// A descriptor-buffer range is measured from the address the buffer was bound
/// at, so a binding's own layout offset
/// (`image_offset`/`sampler_offset`/`storage_image_offset`, from
/// `vkGetDescriptorSetLayoutBindingOffsetEXT`) counts against its array: the
/// last slot ends at `offset + count * descriptor_size`.
pub fn slot_budget(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: u32,
    image_offset: u64,
    sampler_offset: u64,
    storage_image_offset: u64,
) -> Result<u32> {
    let budget = fitting_slots(
        limits,
        sizes,
        wanted,
        image_offset,
        sampler_offset,
        storage_image_offset,
    );
    ensure!(
        budget > 0,
        "the device has no room for one sampled image, sampler and storage image slot"
    );
    u32::try_from(budget).map_err(|_| anyhow!("texture slot budget overflows"))
}

/// The slot count that fits, or 0 when the binding offsets leave no room.
///
/// One slot costs one sampled image, one sampler and one storage image; each
/// array's last slot ends at `binding_offset + count * descriptor_size`.
pub(super) fn fitting_slots(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: u32,
    image_offset: u64,
    sampler_offset: u64,
    storage_image_offset: u64,
) -> u64 {
    let fit = fit_counts(
        limits,
        sizes,
        SlotCounts::uniform(wanted),
        BindingOffsets {
            images: image_offset,
            samplers: sampler_offset,
            storage_images: storage_image_offset,
        },
    );
    u64::from(fit.least())
}

/// What each array holds of `wanted` (RFC 0013 section 8.3), each count
/// lowered by its own limits and 0 when the offsets leave no room:
///
/// - sampled images: `maxPerStageDescriptorSampledImages` and the resource
///   descriptor-buffer range;
/// - samplers: `maxPerStageDescriptorSamplers`, `maxSamplerAllocationCount`
///   (every slot is one live `VkSampler`, so the array can never hold more
///   than the device allows at once) and the sampler descriptor-buffer range;
/// - storage images: `maxPerStageDescriptorStorageImages` and the resource
///   range.
///
/// Each array's last slot ends at `binding_offset + count * descriptor_size`.
pub fn fit_counts(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: SlotCounts,
    offsets: BindingOffsets,
) -> SlotCounts {
    let room = |range: u64, offset: u64, size: u64| range.saturating_sub(offset) / size.max(1);
    let clamp = |wanted: u32, limit: u64, room: u64| -> u32 {
        u64::from(wanted).min(limit).min(room) as u32
    };
    let mut images = clamp(
        wanted.images,
        u64::from(limits.max_per_stage_descriptor_sampled_images),
        room(
            sizes.max_resource_range,
            offsets.images,
            sizes.sampled_image,
        ),
    );
    let samplers = clamp(
        wanted.samplers,
        u64::from(limits.max_per_stage_descriptor_samplers)
            .min(u64::from(limits.max_sampler_allocation_count)),
        room(sizes.max_sampler_range, offsets.samplers, sizes.sampler),
    );
    let mut storage_images = clamp(
        wanted.storage_images,
        u64::from(limits.max_per_stage_descriptor_storage_images),
        room(
            sizes.max_resource_range,
            offsets.storage_images,
            sizes.storage_image,
        ),
    );
    // VUID-VkPipelineLayoutCreateInfo-pSetLayouts-00293: the sum of sampled
    // and storage images in one stage must fit `maxPerStageResources` when the
    // limit is reported (> 0). Scale proportionally so both keep >= 1 slot.
    cap_images_and_storage(
        &mut images,
        &mut storage_images,
        limits.max_per_stage_resources,
    );
    SlotCounts {
        images,
        samplers,
        storage_images,
    }
}

/// Cap `images + storage_images` to `cap` when it is reported (`> 0`), scaling
/// proportionally and keeping both nonzero when `cap >= 2`.
fn cap_images_and_storage(images: &mut u32, storage_images: &mut u32, cap: u32) {
    let cap = u64::from(cap);
    let total = u64::from(*images) + u64::from(*storage_images);
    if cap == 0 || total <= cap {
        return;
    }
    if cap >= 2 && *images > 0 && *storage_images > 0 {
        *images = ((u64::from(*images) * cap) / total).clamp(1, cap - 1) as u32;
        *storage_images = (cap - u64::from(*images)).min(u64::from(*storage_images)) as u32;
    } else {
        *images = u64::from(*images).min(cap) as u32;
        *storage_images = (cap - u64::from(*images)).min(u64::from(*storage_images)) as u32;
    }
}

/// Fit `wanted` against the update-after-bind limits of RFC 0023's legacy
/// fixed-set layout. Each array is bounded by its per-stage and per-set
/// update-after-bind limits (and samplers by `maxSamplerAllocationCount`);
/// `images + storage_images` is capped by `maxPerStageUpdateAfterBindResources`;
/// and the total is capped by
/// `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`.
/// `maxPerSetDescriptors` is the Maintenance3 per-set total descriptor limit
/// (1,212 on MoltenVK 1.4.2, which is below the requested slot total);
/// `maxUpdateAfterBindDescriptorsInAllPools` bounds the update-after-bind pool.
///
/// Proportional scaling keeps at least two slots per array whenever the total
/// cap is at least six and each per-array count is at least two; otherwise a
/// smaller floor is used so selection refuses arrays that cannot hold a
/// sentinel plus one usable slot. Counts never rise, the result never sums
/// above the cap, and a zero limit leaves zero counts so selection refuses by
/// name.
pub fn fit_counts_legacy(
    limits: &vk::PhysicalDeviceLimits,
    uab: &UpdateAfterBindLimits,
    wanted: SlotCounts,
) -> SlotCounts {
    let zero = SlotCounts {
        images: 0,
        samplers: 0,
        storage_images: 0,
    };
    let clamp = |wanted: u32, caps: &[u32]| -> u32 {
        caps.iter().fold(wanted, |count, &cap| count.min(cap))
    };
    let mut images = clamp(
        wanted.images,
        &[
            uab.max_per_stage_descriptor_sampled_images,
            uab.max_descriptor_set_sampled_images,
        ],
    );
    let samplers = clamp(
        wanted.samplers,
        &[
            uab.max_per_stage_descriptor_samplers,
            uab.max_descriptor_set_samplers,
            limits.max_sampler_allocation_count,
        ],
    );
    let mut storage_images = clamp(
        wanted.storage_images,
        &[
            uab.max_per_stage_descriptor_storage_images,
            uab.max_descriptor_set_storage_images,
        ],
    );
    cap_images_and_storage(
        &mut images,
        &mut storage_images,
        uab.max_per_stage_resources,
    );
    let total_cap = u64::from(
        uab.max_per_set_descriptors
            .min(uab.max_descriptors_in_all_pools),
    );
    let total = u64::from(images) + u64::from(samplers) + u64::from(storage_images);
    if total == 0 {
        return zero;
    }
    if total_cap == 0 {
        return zero;
    }
    if total <= total_cap {
        return SlotCounts {
            images,
            samplers,
            storage_images,
        };
    }
    let counts = [images, samplers, storage_images];
    if counts.contains(&0) || total_cap < 3 {
        return zero;
    }
    // Keep a sentinel + one usable slot for every array when the total cap
    // can hold six descriptors and every array's own counts allow it.
    let floor = if total_cap >= 6 && counts.iter().all(|&count| count >= 2) {
        2u64
    } else {
        1u64
    };
    if 3 * floor > total_cap {
        return zero;
    }
    let total_extra = total - 3 * floor;
    let extra_budget = total_cap - 3 * floor;
    let mut scaled = [0u64; 3];
    let mut remainders = [0u64; 3];
    for index in 0..3 {
        let extra = u64::from(counts[index]) - floor;
        let product = extra * extra_budget;
        scaled[index] = floor + product / total_extra;
        remainders[index] = product % total_extra;
    }
    let mut used: u64 = scaled.iter().sum();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| remainders[b].cmp(&remainders[a]).then(a.cmp(&b)));
    for index in order {
        if used >= total_cap {
            break;
        }
        if scaled[index] < u64::from(counts[index]) {
            scaled[index] += 1;
            used += 1;
        }
    }
    SlotCounts {
        images: scaled[0] as u32,
        samplers: scaled[1] as u32,
        storage_images: scaled[2] as u32,
    }
}

/// The counts the next trial layout is built with, after one trial of `want`
/// fit as `fit` (which is not `want`). An array that fit some slots takes that
/// count. The bindings follow one another in binding order, so an array's
/// offset grows with every array before it: when one fit nothing, it and every
/// array before it halve, because shrinking the arrays ahead of it is what
/// moves its offset back inside its range. The counts only shrink, so the
/// trials end.
fn shrink(want: SlotCounts, fit: SlotCounts) -> Result<SlotCounts> {
    let (want, fit) = (
        [want.images, want.samplers, want.storage_images],
        [fit.images, fit.samplers, fit.storage_images],
    );
    let last_empty = fit.iter().rposition(|&count| count == 0);
    let mut next = [0; 3];
    for (index, next) in next.iter_mut().enumerate() {
        *next = match last_empty {
            Some(last) if index <= last => want[index] / 2,
            _ => fit[index],
        };
    }
    ensure!(
        next.iter().all(|&count| count > 0),
        "the device has no room for one sampled image, sampler and storage image slot"
    );
    Ok(SlotCounts {
        images: next[0],
        samplers: next[1],
        storage_images: next[2],
    })
}

/// Build trial layouts until one fits its own binding offsets: `build` makes a
/// layout for the counts and reports its offsets, `discard` destroys a trial
/// that did not fit. Each count starts at `wanted` lowered by the limits, and
/// never rises.
pub(super) fn settle<L>(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: SlotCounts,
    mut build: impl FnMut(SlotCounts) -> Result<(L, BindingOffsets)>,
    mut discard: impl FnMut(L),
) -> Result<(SlotCounts, L)> {
    // The limits alone, with no offsets, bound the first trial.
    let mut want = fit_counts(limits, sizes, wanted, BindingOffsets::default());
    want = SlotCounts {
        images: want.images.max(1),
        samplers: want.samplers.max(1),
        storage_images: want.storage_images.max(1),
    };
    loop {
        let (layout, offsets) = build(want)?;
        let fit = fit_counts(limits, sizes, want, offsets);
        if fit == want {
            return Ok((want, layout));
        }
        discard(layout);
        want = shrink(want, fit)?;
    }
}
