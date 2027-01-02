//! Post-loss image virtual address diagnostics for [`VkHost`](super::VkHost).
//!
//! - Runs only when a device loss is reported (or when a caller explicitly
//!   calls [`gantry_host_api::HostGpu::image_address_ranges`]), never per frame.
//! - Nothing is decoded and no descriptor is fetched on view or image destroy:
//!   while existing fault diagnostics are on, binding a view into a fixed-set
//!   descriptor-buffer slot caches its already-written 32-byte prefix on the
//!   stack once per image, and `destroy_texture` only pushes that cached
//!   address into the bounded 4,096-entry ring (`DestroyedImages`).
//! - On the lost path every lock uses `try_lock` / `try_read`, every Vulkan
//!   call is host-only (`vkGetDescriptorEXT` and `vkGetImageMemoryRequirements`),
//!   and the scan is capped at [`IMAGE_ADDRESS_QUERY_BUDGET`] (200 ms).
//! - `[vk-fault]` formatting emits at most [`MAX_FAULT_IMAGE_LINES`] (6) lines
//!   per faulting address.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle as _};
use gantry_host_api::handle::TextureId;
use gantry_host_api::loss::{
    DestroyedImageAddress, ImageAddress, ImageAddressLookup, ImageAddressRanges,
    ImageAddressVerification, ImageLookupEntry, ImageSparseInfo, ImageStartCaveat,
    LiveImageAddress, MAX_DESTROYED_IMAGE_ADDRESSES,
};
use gantry_host_api::resource::{TextureAspect, TextureDesc, TextureViewDesc};

use super::amd_descriptor::{
    check_vendor, decode_image_descriptor, DecodedImageDescriptor, ViewContext,
};
use super::pipelines::TextureSet;
use super::textures::TextureTable;
use super::{VkHost, VkTexture, VkView};
use crate::address_log::MemoryVerifyOutcome;
use crate::descriptors::DescriptorBuffer;

/// Hard wall-clock time budget for [`VkHost::image_address_ranges_now`].
pub(super) const IMAGE_ADDRESS_QUERY_BUDGET: Duration = Duration::from_millis(200);

/// Hard upper bound on `[vk-fault]` lines emitted per faulting address.
pub(super) const MAX_FAULT_IMAGE_LINES: usize = 6;

const CAVEAT_NON_ZERO_MIP: u8 = 1 << 0;
const CAVEAT_NON_ZERO_LAYER: u8 = 1 << 1;
const CAVEAT_STENCIL_PLANE: u8 = 1 << 2;
const CAVEAT_COMPRESSED: u8 = 1 << 3;
const CAVEAT_DESC_BASE_OFFSET: u8 = 1 << 4;
const CAVEAT_TILE_ALIGNED: u8 = 1 << 5;

const VIEW_OFFSET_CAVEATS: u8 = CAVEAT_NON_ZERO_MIP | CAVEAT_NON_ZERO_LAYER | CAVEAT_STENCIL_PLANE;

/// Compact cached decode attached to a live `VkTexture` when a view is bound
/// into the fixed descriptor-buffer set while fault diagnostics are active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedImageAddress {
    pub(super) address: u64,
    pub(super) exact_start: bool,
    caveats_bits: u8,
}

impl CachedImageAddress {
    pub(super) fn from_decoded(decoded: &DecodedImageDescriptor) -> Self {
        let mut bits = 0u8;
        for caveat in &decoded.caveats {
            bits |= match caveat {
                ImageStartCaveat::NonZeroBaseMip => CAVEAT_NON_ZERO_MIP,
                ImageStartCaveat::NonZeroBaseLayer => CAVEAT_NON_ZERO_LAYER,
                ImageStartCaveat::StencilPlaneOffset => CAVEAT_STENCIL_PLANE,
                ImageStartCaveat::CompressedOrMetadata => CAVEAT_COMPRESSED,
                ImageStartCaveat::DescriptorBaseOffset => CAVEAT_DESC_BASE_OFFSET,
                ImageStartCaveat::TileBlockAlignedDown => CAVEAT_TILE_ALIGNED,
            };
        }
        Self {
            address: decoded.address,
            exact_start: decoded.exact_start,
            caveats_bits: bits,
        }
    }

    /// Whether this cached decode came from a view with a non-zero mip/layer
    /// or stencil-plane offset (as opposed to image-level caveats such as
    /// compression or tile-block alignment).
    pub(super) const fn has_view_offset(self) -> bool {
        (self.caveats_bits & VIEW_OFFSET_CAVEATS) != 0
    }

    pub(super) fn to_image_address(self) -> ImageAddress {
        let mut caveats = Vec::new();
        if self.caveats_bits & CAVEAT_NON_ZERO_MIP != 0 {
            caveats.push(ImageStartCaveat::NonZeroBaseMip);
        }
        if self.caveats_bits & CAVEAT_NON_ZERO_LAYER != 0 {
            caveats.push(ImageStartCaveat::NonZeroBaseLayer);
        }
        if self.caveats_bits & CAVEAT_STENCIL_PLANE != 0 {
            caveats.push(ImageStartCaveat::StencilPlaneOffset);
        }
        if self.caveats_bits & CAVEAT_COMPRESSED != 0 {
            caveats.push(ImageStartCaveat::CompressedOrMetadata);
        }
        if self.caveats_bits & CAVEAT_DESC_BASE_OFFSET != 0 {
            caveats.push(ImageStartCaveat::DescriptorBaseOffset);
        }
        if self.caveats_bits & CAVEAT_TILE_ALIGNED != 0 {
            caveats.push(ImageStartCaveat::TileBlockAlignedDown);
        }
        ImageAddress::Known {
            address: self.address,
            exact_start: self.exact_start,
            caveats,
        }
    }
}

/// Whether binding a view with `view_has_offset` should decode and cache its
/// already-written slot descriptor. Returns `false` once a mip-0, layer-0,
/// non-stencil decode is cached (even on compressed or XOR-tiled images), so
/// images are never repeatedly decoded.
const fn should_cache_bound_slot(
    existing: Option<CachedImageAddress>,
    view_has_offset: bool,
) -> bool {
    match existing {
        None => true,
        Some(cached) => cached.has_view_offset() && !view_has_offset,
    }
}

#[derive(Clone, Copy, Debug)]
struct DestroyedEntry {
    id: TextureId,
    size: u64,
    address: u64,
    exact_start: bool,
    after_submission: u64,
    when: Instant,
}

#[derive(Default)]
struct DestroyedStore {
    entries: VecDeque<DestroyedEntry>,
    wrapped: bool,
}

/// Bounded ring of the last [`MAX_DESTROYED_IMAGE_ADDRESSES`] (4,096)
/// destroyed images: stores only id, size, address, exactness and when.
#[derive(Default)]
pub(super) struct DestroyedImages {
    store: Mutex<DestroyedStore>,
}

impl DestroyedImages {
    pub(super) fn record(
        &self,
        id: TextureId,
        size: u64,
        address: u64,
        exact_start: bool,
        after_submission: u64,
    ) {
        self.record_at(
            id,
            size,
            address,
            exact_start,
            after_submission,
            Instant::now(),
        );
    }

    fn record_at(
        &self,
        id: TextureId,
        size: u64,
        address: u64,
        exact_start: bool,
        after_submission: u64,
        when: Instant,
    ) {
        if address == 0 || size == 0 {
            return;
        }
        let mut store = self
            .store
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if store.entries.len() == MAX_DESTROYED_IMAGE_ADDRESSES {
            store.entries.pop_front();
            store.wrapped = true;
        }
        store.entries.push_back(DestroyedEntry {
            id,
            size,
            address,
            exact_start,
            after_submission,
            when,
        });
    }

    /// Snapshot the ring without blocking. Returns `None` if contended.
    pub(super) fn try_snapshot(&self, now: Instant) -> Option<(Vec<DestroyedImageAddress>, bool)> {
        let store = match self.store.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poison)) => poison.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        let entries = store
            .entries
            .iter()
            .map(|e| DestroyedImageAddress {
                id: e.id,
                size: e.size,
                address: e.address,
                exact_start: e.exact_start,
                destroyed_after_submission: e.after_submission,
                destroyed_ago_ms: u64::try_from(now.saturating_duration_since(e.when).as_millis())
                    .unwrap_or(u64::MAX),
            })
            .collect();
        Some((entries, store.wrapped))
    }
}

/// Candidate view chosen for decoding an image's hardware descriptor.
#[derive(Clone, Copy, Debug)]
struct ViewCandidate {
    desc: TextureViewDesc,
    view: VkView,
    /// `(view_offset_rank, unslotted_rank, storage_only_rank, base_mip, base_layer)`
    /// — smaller is better.
    rank: (u8, u8, u8, u32, u32),
}

fn view_candidate(
    tex_desc: &TextureDesc,
    desc: TextureViewDesc,
    view: VkView,
) -> Option<ViewCandidate> {
    // Vulkan forbids views with both DEPTH and STENCIL aspects in
    // VkDescriptorImageInfo (VUID-VkDescriptorImageInfo-imageView-01976).
    if desc.aspect == TextureAspect::DepthStencil {
        return None;
    }
    let sampled = view.usage.contains(vk::ImageUsageFlags::SAMPLED);
    let storage = view.usage.contains(vk::ImageUsageFlags::STORAGE);
    if !sampled && !storage {
        return None;
    }
    let stencil_plane = tex_desc.format.has_stencil() && desc.aspect == TextureAspect::Stencil;
    let view_offset = u8::from(desc.base_mip != 0 || desc.base_layer != 0 || stencil_plane);
    let slotted = (sampled && view.slot.is_some()) || (storage && view.storage_slot.is_some());
    let unslotted = u8::from(!slotted);
    let storage_only = u8::from(!sampled);
    Some(ViewCandidate {
        desc,
        view,
        rank: (
            view_offset,
            unslotted,
            storage_only,
            desc.base_mip,
            desc.base_layer,
        ),
    })
}

fn sampled_layout(
    usage: vk::ImageUsageFlags,
    aspect: TextureAspect,
    separate_depth_stencil: bool,
) -> vk::ImageLayout {
    if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
        if separate_depth_stencil {
            match aspect {
                TextureAspect::Depth => vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
                TextureAspect::Stencil => vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL,
                _ => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            }
        } else {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        }
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

/// Obtain the leading 32 descriptor bytes for `candidate` onto the stack from
/// an already-written fixed-set descriptor-buffer slot when available,
/// otherwise via host-only `vkGetDescriptorEXT`.
fn descriptor_prefix_for_view(
    descriptor_buffer: &DescriptorBuffer,
    texture_set: Option<&TextureSet>,
    candidate: &ViewCandidate,
    separate_depth_stencil: bool,
    needed_set_lock_but_skipped: &mut bool,
) -> Option<[u8; 32]> {
    debug_assert_ne!(candidate.desc.aspect, TextureAspect::DepthStencil);
    let sampled = candidate.view.usage.contains(vk::ImageUsageFlags::SAMPLED);
    let storage = candidate.view.usage.contains(vk::ImageUsageFlags::STORAGE);

    if sampled {
        if let Some(slot) = candidate.view.slot {
            if let Some(set) = texture_set {
                if let Some(prefix) = set.fixed.read_sampled_image_prefix(slot) {
                    return Some(prefix);
                }
            } else {
                *needed_set_lock_but_skipped = true;
            }
        }
        let image_view = candidate.view.slot_view.unwrap_or(candidate.view.view);
        let layout = sampled_layout(
            candidate.view.usage,
            candidate.desc.aspect,
            separate_depth_stencil,
        );
        return descriptor_buffer.encode_image_view(image_view, layout, false);
    }

    if storage {
        if let Some(slot) = candidate.view.storage_slot {
            if let Some(set) = texture_set {
                if let Some(prefix) = set.fixed.read_storage_image_prefix(slot) {
                    return Some(prefix);
                }
            } else {
                *needed_set_lock_but_skipped = true;
            }
        }
        return descriptor_buffer.encode_image_view(
            candidate.view.view,
            vk::ImageLayout::GENERAL,
            true,
        );
    }

    None
}

fn decode_candidate(
    vendor_id: u32,
    descriptor_buffer: &DescriptorBuffer,
    texture_set: Option<&TextureSet>,
    tex_desc: &TextureDesc,
    candidate: &ViewCandidate,
    separate_depth_stencil: bool,
    needed_set_lock_but_skipped: &mut bool,
) -> Result<DecodedImageDescriptor, String> {
    let Some(prefix) = descriptor_prefix_for_view(
        descriptor_buffer,
        texture_set,
        candidate,
        separate_depth_stencil,
        needed_set_lock_but_skipped,
    ) else {
        return Err("descriptor bytes unavailable".to_owned());
    };
    let view_ctx = ViewContext {
        base_mip: candidate.desc.base_mip,
        base_layer: candidate.desc.base_layer,
        stencil_plane_of_combined: tex_desc.format.has_stencil()
            && candidate.desc.aspect == TextureAspect::Stencil,
    };
    decode_image_descriptor(vendor_id, &prefix, view_ctx)
}

/// Choose between a previously cached decode and decoding a live view.
///
/// A cached mip-0 / layer-0 / non-stencil decode (even on a compressed or
/// XOR-tiled image) is never overwritten by an offset live view (`rank.0 != 0`).
fn resolve_image_address(
    cached: Option<CachedImageAddress>,
    candidate: Option<&ViewCandidate>,
    decode_live: impl FnOnce(&ViewCandidate) -> Result<DecodedImageDescriptor, String>,
) -> ImageAddress {
    if let Some(c) = cached {
        if !c.has_view_offset() && candidate.map_or(true, |v| v.rank.0 != 0) {
            return c.to_image_address();
        }
        if let Some(cand) = candidate {
            if let Ok(decoded) = decode_live(cand) {
                return ImageAddress::Known {
                    address: decoded.address,
                    exact_start: decoded.exact_start,
                    caveats: decoded.caveats,
                };
            }
        }
        return c.to_image_address();
    }
    if let Some(cand) = candidate {
        match decode_live(cand) {
            Ok(decoded) => ImageAddress::Known {
                address: decoded.address,
                exact_start: decoded.exact_start,
                caveats: decoded.caveats,
            },
            Err(reason) => ImageAddress::Unavailable { reason },
        }
    } else {
        ImageAddress::Unavailable {
            reason: "no sampled or storage image view".to_owned(),
        }
    }
}

impl VkHost {
    /// Whether this host should record destroyed image addresses (only while
    /// existing fault diagnostics are on and the device can decode descriptors).
    pub(super) fn should_track_destroyed_images(
        vendor_id: u32,
        has_descriptor_buffer: bool,
        context: &crate::context::Context,
        markers_on: bool,
    ) -> bool {
        if check_vendor(vendor_id).is_err() || !has_descriptor_buffer {
            return false;
        }
        context.address_report.is_some()
            || markers_on
            || (context.has_device_fault()
                && (context.address_report_wanted || !context.submit_markers_off))
    }

    /// Cache the decoded address of `view_desc.texture` from the 32-byte
    /// descriptor just written into `slot` of `set` (stack-only, zero Vulkan
    /// calls, zero extra locks). Runs at most once per image once a mip-0,
    /// layer-0, non-stencil view has been bound.
    pub(super) fn cache_address_from_bound_slot(
        &self,
        textures: &mut TextureTable<VkTexture, VkView>,
        set: &TextureSet,
        view_desc: TextureViewDesc,
        slot: u32,
        storage: bool,
    ) {
        if !self.track_destroyed_images || view_desc.aspect == TextureAspect::DepthStencil {
            return;
        }
        let Ok(tex) = textures.get(view_desc.texture) else {
            return;
        };
        let stencil_plane =
            tex.desc.format.has_stencil() && view_desc.aspect == TextureAspect::Stencil;
        let view_has_offset = view_desc.base_mip != 0 || view_desc.base_layer != 0 || stencil_plane;
        if !should_cache_bound_slot(tex.payload.cached_address, view_has_offset) {
            return;
        }
        let prefix = if storage {
            set.fixed.read_storage_image_prefix(slot)
        } else {
            set.fixed.read_sampled_image_prefix(slot)
        };
        let Some(prefix) = prefix else {
            return;
        };
        let view_ctx = ViewContext {
            base_mip: view_desc.base_mip,
            base_layer: view_desc.base_layer,
            stencil_plane_of_combined: stencil_plane,
        };
        let Ok(decoded) = decode_image_descriptor(self.adapter.vendor_id, &prefix, view_ctx) else {
            return;
        };
        if let Ok(tex_mut) = textures.get_mut(view_desc.texture) {
            tex_mut.payload.cached_address = Some(CachedImageAddress::from_decoded(&decoded));
        }
    }

    /// Collect live and recently destroyed image virtual address ranges for
    /// post-loss fault attribution.
    pub(super) fn image_address_ranges_now(&self) -> ImageAddressRanges {
        if let Err(reason) = check_vendor(self.adapter.vendor_id) {
            return ImageAddressRanges::Unavailable { reason };
        }
        let Some(db) = self.descriptor_buffer.as_ref() else {
            return ImageAddressRanges::Unavailable {
                reason: "VK_EXT_descriptor_buffer is not enabled".to_owned(),
            };
        };

        let start = Instant::now();
        let deadline = start + IMAGE_ADDRESS_QUERY_BUDGET;
        let mut skipped: Vec<String> = Vec::new();
        let mut live: Vec<LiveImageAddress> = Vec::new();
        // `(memory_handle, decoded_addr)` for live non-sparse images bound to a
        // `VkDeviceMemory`, cross-checked against `AddressLog` below.
        let mut memory_checks: Vec<(u64, u64)> = Vec::new();
        let mut any_sparse = false;
        let mut texture_set_contended = false;
        let separate_ds = self.context.features.separate_depth_stencil_layouts;

        let textures = match self.textures.try_read() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(poison)) => Some(poison.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(textures) = textures {
            // Single O(V) pass to select the best sampled/storage view per texture.
            let mut best_views: HashMap<TextureId, ViewCandidate> = HashMap::new();
            for (idx, (_, view_desc, view)) in textures.iter_views().enumerate() {
                if idx & 63 == 63 && Instant::now() >= deadline {
                    skipped.push("time budget (200 ms) exceeded scanning image views".into());
                    break;
                }
                let Ok(tex) = textures.get(view_desc.texture) else {
                    continue;
                };
                let Some(candidate) = view_candidate(&tex.desc, *view_desc, *view) else {
                    continue;
                };
                best_views
                    .entry(view_desc.texture)
                    .and_modify(|prev| {
                        if candidate.rank < prev.rank {
                            *prev = candidate;
                        }
                    })
                    .or_insert(candidate);
            }

            // Level 9 after Level 8 (`textures`): try_lock so we never block.
            let mut set_was_contended = false;
            let set_guard = self
                .texture_set
                .as_ref()
                .and_then(|set| match set.try_lock() {
                    Ok(g) => Some(g),
                    Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
                    Err(TryLockError::WouldBlock) => {
                        set_was_contended = true;
                        None
                    }
                });

            let mut processed = 0usize;
            let mut total_seen = 0usize;
            let mut budget_hit = false;
            for (id, tex) in textures.iter_textures() {
                total_seen += 1;
                if budget_hit {
                    continue;
                }
                if processed & 15 == 15 && Instant::now() >= deadline {
                    budget_hit = true;
                    continue;
                }
                processed += 1;

                let size = tex
                    .payload
                    .req_size
                    .or_else(|| tex.payload.sparse.as_ref().map(|s| s.size))
                    .unwrap_or_else(|| {
                        // Host-only query allowed on a lost device per Vulkan spec.
                        unsafe {
                            self.context
                                .device
                                .get_image_memory_requirements(tex.payload.image)
                        }
                        .size
                    });
                let is_sparse = tex.payload.sparse.is_some();
                if is_sparse {
                    any_sparse = true;
                }

                let candidate = best_views.get(&id);
                let mut used_fallback_from_set = false;
                let address =
                    resolve_image_address(tex.payload.cached_address, candidate, |cand| {
                        decode_candidate(
                            self.adapter.vendor_id,
                            db,
                            set_guard.as_deref(),
                            &tex.desc,
                            cand,
                            separate_ds,
                            &mut used_fallback_from_set,
                        )
                    });
                if set_was_contended && used_fallback_from_set {
                    texture_set_contended = true;
                }

                if let ImageAddress::Known { address: addr, .. } = &address {
                    let mem = tex
                        .payload
                        .allocation
                        .as_ref()
                        .map(|a| a.memory.as_raw())
                        .or_else(|| tex.payload.placed_heap.as_ref().map(|h| h.memory.as_raw()));
                    if let Some(mem_handle) = mem {
                        memory_checks.push((mem_handle, *addr));
                    }
                }

                live.push(LiveImageAddress {
                    id,
                    format: tex.desc.format,
                    extent: [tex.desc.width, tex.desc.height, tex.desc.depth],
                    mip_levels: tex.desc.mip_levels,
                    array_layers: tex.desc.array_layers,
                    size,
                    sparse: ImageSparseInfo {
                        sparse_binding: is_sparse,
                        sparse_residency: is_sparse,
                        bound_tiles: None,
                        unbound_tiles: None,
                    },
                    address,
                });
            }
            if budget_hit {
                skipped.push(format!(
                    "time budget (200 ms) exceeded after {processed}/{total_seen} live images"
                ));
            }
            drop(set_guard);
            drop(textures);
        } else {
            skipped.push("textures lock contended".to_owned());
        }

        if texture_set_contended {
            skipped.push("texture_set lock contended (used vkGetDescriptorEXT)".to_owned());
        }

        // Fill sparse tile counts after dropping `textures` (lock order).
        if any_sparse {
            if Instant::now() >= deadline {
                skipped.push("time budget (200 ms) exceeded before sparse tile counts".to_owned());
            } else {
                let sparse = match self.sparse.try_lock() {
                    Ok(guard) => Some(guard),
                    Err(TryLockError::Poisoned(poison)) => Some(poison.into_inner()),
                    Err(TryLockError::WouldBlock) => None,
                };
                if let Some(sparse) = sparse {
                    for img in &mut live {
                        if img.sparse.is_sparse() {
                            if let Some((bound, unbound)) = sparse.tile_counts(img.id) {
                                img.sparse.bound_tiles = Some(bound);
                                img.sparse.unbound_tiles = Some(unbound);
                            }
                        }
                    }
                } else {
                    skipped.push("sparse lock contended".to_owned());
                }
            }
        }

        // Proof against live `VK_EXT_device_address_binding_report` memory bindings.
        let mut verification = ImageAddressVerification::default();
        if let Some(report) = &self.context.address_report {
            if !memory_checks.is_empty() {
                if Instant::now() >= deadline {
                    skipped.push(
                        "time budget (200 ms) exceeded before address_report verification"
                            .to_owned(),
                    );
                } else {
                    match report
                        .log()
                        .try_verify_memory_addresses(&memory_checks, deadline)
                    {
                        MemoryVerifyOutcome::Verified(v) => verification = v,
                        MemoryVerifyOutcome::Contended => {
                            skipped.push("address_report lock contended".to_owned());
                        }
                        MemoryVerifyOutcome::TimedOut => {
                            skipped.push(
                                "time budget (200 ms) exceeded during address_report verification"
                                    .to_owned(),
                            );
                        }
                    }
                }
            }
        }

        // Recently destroyed images ring.
        let (destroyed, destroyed_wrapped) =
            match self.destroyed_images.try_snapshot(Instant::now()) {
                Some(snap) => snap,
                None => {
                    skipped.push("destroyed_images lock contended".to_owned());
                    (Vec::new(), false)
                }
            };

        ImageAddressRanges::Available {
            live,
            destroyed,
            destroyed_wrapped,
            verification,
            skipped,
        }
    }
}

fn format_caveats(caveats: &[ImageStartCaveat]) -> String {
    if caveats.is_empty() {
        return String::new();
    }
    let parts: Vec<&str> = caveats.iter().map(|c| c.label()).collect();
    format!(" ~inexact({})", parts.join(","))
}

fn format_sparse(sparse: ImageSparseInfo) -> String {
    if !sparse.is_sparse() {
        return String::new();
    }
    let flags = match (sparse.sparse_binding, sparse.sparse_residency) {
        (true, true) => "binding+residency",
        (true, false) => "binding",
        (false, true) => "residency",
        (false, false) => "",
    };
    match (sparse.bound_tiles, sparse.unbound_tiles) {
        (Some(b), Some(u)) => format!(" sparse={flags} tiles={b}bound/{u}unbound"),
        _ => format!(" sparse={flags} tiles=unknown"),
    }
}

fn format_entry_summary(entry: &ImageLookupEntry<'_>) -> String {
    match entry {
        ImageLookupEntry::Live {
            image,
            address,
            exact_start,
        } => {
            let caveat_str = match &image.address {
                ImageAddress::Known { caveats, .. } if !exact_start => format_caveats(caveats),
                _ if !exact_start => " ~inexact".to_owned(),
                _ => String::new(),
            };
            format!(
                "live id={:?} base={address:#018x} size={:#x} fmt={:?} ext={}x{}x{} mips={} layers={}{}{}",
                image.id,
                image.size,
                image.format,
                image.extent[0],
                image.extent[1],
                image.extent[2],
                image.mip_levels,
                image.array_layers,
                format_sparse(image.sparse),
                caveat_str
            )
        }
        ImageLookupEntry::Destroyed(d) => {
            let exact = if d.exact_start { "" } else { " ~inexact" };
            format!(
                "destroyed id={:?} base={:#018x} size={:#x} after_sub={} ({} ms ago){exact}",
                d.id, d.address, d.size, d.destroyed_after_submission, d.destroyed_ago_ms
            )
        }
    }
}

/// Format `[vk-fault]` lines attributing `address` against `ranges`.
///
/// Always emits at most [`MAX_FAULT_IMAGE_LINES`] (6) lines.
pub(super) fn format_image_fault_lines(
    index: usize,
    address: u64,
    ranges: &ImageAddressRanges,
) -> Vec<String> {
    let head = format!("[vk-fault]   addr[{index}] images:");
    let ImageAddressRanges::Available {
        live,
        destroyed,
        destroyed_wrapped,
        verification,
        skipped,
    } = ranges
    else {
        let ImageAddressRanges::Unavailable { reason } = ranges else {
            unreachable!()
        };
        return vec![format!("{head} unavailable ({reason})")];
    };

    let decoded_live = live
        .iter()
        .filter(|img| matches!(img.address, ImageAddress::Known { .. }))
        .count();
    let verify_tag = if verification.unreliable {
        format!(
            "UNRELIABLE (<95% verified={}/{} outside={})",
            verification.inside, verification.checked, verification.outside
        )
    } else if verification.checked > 0 {
        format!("verified={}/{}", verification.inside, verification.checked)
    } else {
        "verified=0/0".to_owned()
    };
    let skip_tag = if skipped.is_empty() {
        String::new()
    } else {
        format!(" skipped=[{}]", skipped.join("; "))
    };
    let mut lines = Vec::with_capacity(MAX_FAULT_IMAGE_LINES);
    lines.push(format!(
        "{head} {verify_tag} live={} (decoded={decoded_live}) destroyed={} older_gone={destroyed_wrapped}{skip_tag}",
        live.len(),
        destroyed.len()
    ));

    match ranges.lookup(address) {
        ImageAddressLookup::Unavailable { .. } => {}
        ImageAddressLookup::Inside { hits, .. } => {
            // Budget: 1 header line + at most 5 detail lines = 6 lines max.
            let max_detail = MAX_FAULT_IMAGE_LINES - 1;
            let show = if hits.len() <= max_detail {
                hits.len()
            } else {
                max_detail - 1
            };
            for hit in hits.iter().take(show) {
                lines.push(format!(
                    "{head} INSIDE (+{:#x}): {}",
                    hit.offset,
                    format_entry_summary(&hit.entry)
                ));
            }
            if hits.len() > show {
                lines.push(format!(
                    "{head} ... and {} more matching image(s)",
                    hits.len() - show
                ));
            }
        }
        ImageAddressLookup::Outside { below, above, .. } => {
            if below.is_none() && above.is_none() {
                lines.push(format!("{head} no decoded image ranges"));
            } else {
                if let Some(b) = below {
                    lines.push(format!(
                        "{head} nearest below (AFTER_END +{:#x}): {}",
                        b.distance,
                        format_entry_summary(&b.entry)
                    ));
                }
                if let Some(a) = above {
                    lines.push(format!(
                        "{head} nearest above (BEFORE -{:#x}): {}",
                        a.distance,
                        format_entry_summary(&a.entry)
                    ));
                }
            }
        }
    }

    debug_assert!(lines.len() <= MAX_FAULT_IMAGE_LINES);
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::resource::{Format, TextureUsage};

    fn sample_live(
        id: u32,
        address: u64,
        size: u64,
        sparse: ImageSparseInfo,
        exact_start: bool,
        caveats: Vec<ImageStartCaveat>,
    ) -> LiveImageAddress {
        LiveImageAddress {
            id: TextureId::new(id, 0),
            format: Format::Bc7Unorm,
            extent: [1024, 1024, 1],
            mip_levels: 11,
            array_layers: 2,
            size,
            sparse,
            address: ImageAddress::Known {
                address,
                exact_start,
                caveats,
            },
        }
    }

    fn mk_vk_view(
        usage: vk::ImageUsageFlags,
        slot: Option<u32>,
        storage_slot: Option<u32>,
    ) -> VkView {
        VkView {
            view: vk::ImageView::null(),
            usage,
            slot,
            storage_slot,
            slot_view: None,
            mapped: false,
            r64_view: None,
            storage_slot_r64: None,
            srv_words: None,
            uav_words: None,
        }
    }

    #[test]
    fn destroyed_images_ring_enforces_4096_limit_and_try_lock() {
        let ring = DestroyedImages::default();
        let t0 = Instant::now();
        // Zero address or zero size are ignored.
        ring.record_at(TextureId::new(0, 0), 0x1000, 0, true, 1, t0);
        ring.record_at(TextureId::new(1, 0), 0, 0x1000, true, 1, t0);
        let (snap, wrapped) = ring.try_snapshot(t0).unwrap();
        assert!(snap.is_empty());
        assert!(!wrapped);

        // Fill past MAX_DESTROYED_IMAGE_ADDRESSES (4,096).
        let total = MAX_DESTROYED_IMAGE_ADDRESSES + 5;
        for i in 0..total {
            ring.record_at(
                TextureId::new(i as u32, 0),
                0x1_0000,
                0x1_0000_0000 + (i as u64) * 0x1_0000,
                i % 2 == 0,
                i as u64,
                t0,
            );
        }
        let (snap, wrapped) = ring.try_snapshot(t0 + Duration::from_millis(25)).unwrap();
        assert_eq!(snap.len(), MAX_DESTROYED_IMAGE_ADDRESSES);
        assert!(wrapped);
        // Oldest 5 were evicted; index 5 is now first, last is total - 1.
        assert_eq!(snap[0].id, TextureId::new(5, 0));
        assert_eq!(snap[0].destroyed_ago_ms, 25);
        assert_eq!(
            snap.last().unwrap().id,
            TextureId::new((total - 1) as u32, 0)
        );

        // While the ring mutex is held, try_snapshot returns None instead of blocking.
        let _held = ring.store.lock().unwrap();
        assert!(ring.try_snapshot(t0).is_none());
    }

    #[test]
    fn fault_lines_stay_within_six_lines_and_report_sparse_unreliable_and_skipped() {
        // Unavailable case: 1 line.
        let unavail = ImageAddressRanges::Unavailable {
            reason: "unsupported vendor 0x10de".to_owned(),
        };
        let lines = format_image_fault_lines(0, 0x1000_0000, &unavail);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("unavailable (unsupported vendor 0x10de)"));

        // Sparse image hit with bound/unbound tiles and inexact caveat.
        let sparse_info = ImageSparseInfo {
            sparse_binding: true,
            sparse_residency: true,
            bound_tiles: Some(12),
            unbound_tiles: Some(52),
        };
        let ranges = ImageAddressRanges::Available {
            live: vec![sample_live(
                7,
                0x2000_0000,
                0x40_0000,
                sparse_info,
                false,
                vec![ImageStartCaveat::CompressedOrMetadata],
            )],
            destroyed: Vec::new(),
            destroyed_wrapped: false,
            verification: ImageAddressVerification::from_counts(19, 1),
            skipped: vec!["sparse lock contended".to_owned()],
        };
        let lines = format_image_fault_lines(1, 0x2008_0000, &ranges);
        assert!(lines.len() <= MAX_FAULT_IMAGE_LINES, "{lines:?}");
        assert!(lines[0].contains("verified=19/20"), "{lines:?}");
        assert!(!lines[0].contains("UNRELIABLE"), "{lines:?}");
        assert!(
            lines[0].contains("skipped=[sparse lock contended]"),
            "{lines:?}"
        );
        assert!(lines[1].contains("INSIDE (+0x80000)"), "{lines:?}");
        assert!(lines[1].contains("tiles=12bound/52unbound"), "{lines:?}");
        assert!(lines[1].contains("~inexact(compressed)"), "{lines:?}");
        assert!(lines[1].contains("ext=1024x1024x1"), "{lines:?}");
        assert!(lines[1].contains("mips=11 layers=2"), "{lines:?}");

        // Unreliable (< 95%) banner + > 5 overlapping matches capped at 6 lines.
        let many_live: Vec<LiveImageAddress> = (0..12)
            .map(|i| {
                sample_live(
                    i,
                    0x5000_0000,
                    0x10_0000,
                    ImageSparseInfo::default(),
                    true,
                    Vec::new(),
                )
            })
            .collect();
        let crowded = ImageAddressRanges::Available {
            live: many_live,
            destroyed: Vec::new(),
            destroyed_wrapped: true,
            verification: ImageAddressVerification::from_counts(94, 6),
            skipped: Vec::new(),
        };
        let lines = format_image_fault_lines(2, 0x5000_1000, &crowded);
        assert_eq!(lines.len(), MAX_FAULT_IMAGE_LINES, "{lines:?}");
        assert!(
            lines[0].contains("UNRELIABLE (<95% verified=94/100 outside=6)"),
            "{lines:?}"
        );
        assert!(
            lines[5].contains("... and 8 more matching image(s)"),
            "{lines:?}"
        );

        // Outside: between two images -> 3 lines (header + below + above).
        let gap = ImageAddressRanges::Available {
            live: vec![
                sample_live(
                    1,
                    0x1000_0000,
                    0x1000,
                    ImageSparseInfo::default(),
                    true,
                    Vec::new(),
                ),
                sample_live(
                    2,
                    0x2000_0000,
                    0x1000,
                    ImageSparseInfo::default(),
                    true,
                    Vec::new(),
                ),
            ],
            destroyed: Vec::new(),
            destroyed_wrapped: false,
            verification: ImageAddressVerification::default(),
            skipped: Vec::new(),
        };
        let lines = format_image_fault_lines(0, 0x1500_0000, &gap);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[1].contains("nearest below (AFTER_END +0x4fff000)"),
            "{lines:?}"
        );
        assert!(
            lines[2].contains("nearest above (BEFORE -0xb000000)"),
            "{lines:?}"
        );
    }

    #[test]
    fn cached_image_address_round_trips_all_caveats() {
        let all_caveats = vec![
            ImageStartCaveat::NonZeroBaseMip,
            ImageStartCaveat::NonZeroBaseLayer,
            ImageStartCaveat::StencilPlaneOffset,
            ImageStartCaveat::CompressedOrMetadata,
            ImageStartCaveat::DescriptorBaseOffset,
            ImageStartCaveat::TileBlockAlignedDown,
        ];
        let decoded = DecodedImageDescriptor {
            address: 0x0000_1234_5678_9A00,
            exact_start: false,
            caveats: all_caveats.clone(),
        };
        let cached = CachedImageAddress::from_decoded(&decoded);
        assert!(cached.has_view_offset());
        assert_eq!(
            cached.to_image_address(),
            ImageAddress::Known {
                address: 0x0000_1234_5678_9A00,
                exact_start: false,
                caveats: all_caveats,
            }
        );
    }

    #[test]
    fn combined_depth_stencil_views_are_rejected_from_descriptor_queries() {
        let ds_usage = TextureUsage {
            sampled: true,
            depth_stencil: true,
            ..TextureUsage::NONE
        };
        let ds_tex = TextureDesc::texture_2d(64, 64, Format::D32FloatS8Uint, ds_usage);
        let vk_view = mk_vk_view(
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            None,
            None,
        );

        // Combined DepthStencil must be rejected (VUID-VkDescriptorImageInfo-imageView-01976).
        let combined = TextureViewDesc::level_zero(TextureId::new(0, 0), Format::D32FloatS8Uint);
        assert_eq!(combined.aspect, TextureAspect::DepthStencil);
        assert!(view_candidate(&ds_tex, combined, vk_view).is_none());

        // Single-aspect Depth is accepted with no view offset; Stencil is accepted as offset.
        let depth_only = TextureViewDesc {
            aspect: TextureAspect::Depth,
            ..combined
        };
        let stencil_only = TextureViewDesc {
            aspect: TextureAspect::Stencil,
            ..combined
        };
        let depth_cand = view_candidate(&ds_tex, depth_only, vk_view).unwrap();
        let stencil_cand = view_candidate(&ds_tex, stencil_only, vk_view).unwrap();
        assert_eq!(depth_cand.rank.0, 0);
        assert_eq!(stencil_cand.rank.0, 1);
    }

    #[test]
    fn compressed_mip0_cached_address_is_not_redecoded_or_overwritten_by_mip2_view() {
        let compressed_mip0 = CachedImageAddress::from_decoded(&DecodedImageDescriptor {
            address: 0x0000_0002_0000_0000,
            exact_start: false,
            caveats: vec![
                ImageStartCaveat::CompressedOrMetadata,
                ImageStartCaveat::TileBlockAlignedDown,
            ],
        });
        assert!(!compressed_mip0.has_view_offset());

        // Once a mip-0 compressed image is cached on bind, subsequent binds do not re-decode.
        assert!(!should_cache_bound_slot(Some(compressed_mip0), false));
        assert!(!should_cache_bound_slot(Some(compressed_mip0), true));

        // A mip-2 cached decode can still be upgraded by a mip-0 bind, not another mip-2 bind.
        let mip2_cached = CachedImageAddress::from_decoded(&DecodedImageDescriptor {
            address: 0x0000_0002_0008_0000,
            exact_start: false,
            caveats: vec![ImageStartCaveat::NonZeroBaseMip],
        });
        assert!(mip2_cached.has_view_offset());
        assert!(should_cache_bound_slot(Some(mip2_cached), false));
        assert!(!should_cache_bound_slot(Some(mip2_cached), true));
        assert!(should_cache_bound_slot(None, true));

        // On the lost path, a live mip-2 view must NOT overwrite the mip-0 compressed cache.
        let tex_desc =
            TextureDesc::texture_2d(256, 256, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        let mip2_cand = view_candidate(
            &tex_desc,
            TextureViewDesc {
                base_mip: 2,
                ..TextureViewDesc::level_zero(TextureId::new(1, 0), Format::R8G8B8A8Unorm)
            },
            mk_vk_view(vk::ImageUsageFlags::SAMPLED, Some(4), None),
        )
        .unwrap();
        let kept = resolve_image_address(Some(compressed_mip0), Some(&mip2_cand), |_| {
            panic!("mip-2 live view must not overwrite mip-0 cached address");
        });
        assert_eq!(kept, compressed_mip0.to_image_address());

        // Conversely, a live mip-0 view DOES upgrade a mip-2 cached address.
        let mip0_cand = view_candidate(
            &tex_desc,
            TextureViewDesc::level_zero(TextureId::new(1, 0), Format::R8G8B8A8Unorm),
            mk_vk_view(vk::ImageUsageFlags::SAMPLED, Some(5), None),
        )
        .unwrap();
        let upgraded = resolve_image_address(Some(mip2_cached), Some(&mip0_cand), |_| {
            Ok(DecodedImageDescriptor {
                address: 0x0000_0002_0000_0000,
                exact_start: false,
                caveats: vec![ImageStartCaveat::CompressedOrMetadata],
            })
        });
        assert_eq!(
            upgraded,
            ImageAddress::Known {
                address: 0x0000_0002_0000_0000,
                exact_start: false,
                caveats: vec![ImageStartCaveat::CompressedOrMetadata],
            }
        );
    }

    #[test]
    fn view_ranking_prefers_exact_slotted_sampled_views() {
        let tex_desc =
            TextureDesc::texture_2d(64, 64, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        let mip1_slotted = view_candidate(
            &tex_desc,
            TextureViewDesc {
                base_mip: 1,
                ..TextureViewDesc::level_zero(TextureId::new(0, 0), Format::R8G8B8A8Unorm)
            },
            mk_vk_view(vk::ImageUsageFlags::SAMPLED, Some(5), None),
        )
        .unwrap();
        let mip0_unslotted = view_candidate(
            &tex_desc,
            TextureViewDesc::level_zero(TextureId::new(0, 0), Format::R8G8B8A8Unorm),
            mk_vk_view(vk::ImageUsageFlags::SAMPLED, None, None),
        )
        .unwrap();
        let mip0_slotted = view_candidate(
            &tex_desc,
            TextureViewDesc::level_zero(TextureId::new(0, 0), Format::R8G8B8A8Unorm),
            mk_vk_view(vk::ImageUsageFlags::SAMPLED, Some(3), None),
        )
        .unwrap();
        let rt_only = view_candidate(
            &tex_desc,
            TextureViewDesc::level_zero(TextureId::new(0, 0), Format::R8G8B8A8Unorm),
            mk_vk_view(vk::ImageUsageFlags::COLOR_ATTACHMENT, None, None),
        );
        assert!(rt_only.is_none());
        assert!(mip0_slotted.rank < mip0_unslotted.rank);
        assert!(mip0_unslotted.rank < mip1_slotted.rank);
    }
}
