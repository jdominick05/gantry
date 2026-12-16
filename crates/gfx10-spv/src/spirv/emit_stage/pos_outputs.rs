//! Caller-supplied semantic layout for AMD GFX10 / RDNA 2 `exp pos1..pos3`
//! position-channel exports (ISA targets `13..=15`, governed on hardware by
//! `PA_CL_VS_OUT_CNTL`).

use crate::ShaderError;

/// One Vulkan / SPIR-V built-in output semantic that an AMD GFX10 / RDNA 2
/// `exp pos1..pos3` channel can drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PosSemantic {
    /// `BuiltIn PointSize` (`f32`).
    PointSize,
    /// `BuiltIn ClipDistance[index]` (`f32`, `index` in `0..8`).
    ClipDistance(u8),
    /// `BuiltIn CullDistance[index]` (`f32`, `index` in `0..8`).
    CullDistance(u8),
    /// `BuiltIn Layer` (`i32`; Vertex stage only, refused in Mesh).
    Layer,
    /// `BuiltIn ViewportIndex` (`i32`; Vertex stage only, refused in Mesh).
    ViewportIndex,
    /// Explicitly declared unsupported hardware semantic (edge flag, kill flag,
    /// GS cut flag, line width, per-vertex VRS rate, or reserved control bit).
    /// Always refused at planning time as `"vertex output semantic"` /
    /// `"mesh output semantic"`.
    Unsupported,
}

/// How one 32-bit channel (`x`, `y`, `z`, `w`) of an `exp pos1..pos3` slot
/// maps to SPIR-V output built-ins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PosChannel {
    /// Channel disabled by hardware state; shader writes to it are ignored.
    #[default]
    Unused,
    /// Full 32-bit scalar (`f32` for `PointSize`/`ClipDistance`/`CullDistance`,
    /// `i32` bitcast from `u32` for `Layer`/`ViewportIndex`).
    Scalar(PosSemantic),
    /// AMD GFX9+/RDNA 2 `VS_OUT_MISC_SIDE_BUS_ENA` packed dword (`.z` channel):
    /// extracts `Layer` from bits `[10:0]` when `layer` is true and
    /// `ViewportIndex` from bits `[19:16]` when `viewport` is true.
    PackedLayerViewport { layer: bool, viewport: bool },
    /// Single hardware distance channel enabled as both clip and cull distance.
    ClipAndCull { clip: u8, cull: u8 },
}

/// Caller-supplied semantic layout for AMD GFX10 / RDNA 2 `exp pos1`, `pos2`,
/// and `pos3` (ISA targets `13..=15`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionOutputs {
    /// Slot `i` describes ISA target `13 + i` (`pos1`, `pos2`, `pos3`).
    /// `None` means the slot is not allocated (`"vertex export target"` /
    /// `"mesh export target"` if exported).
    slots: [Option<[PosChannel; 4]>; 3],
    /// Sticky validation flag for malformed builder / register inputs
    /// (deferred to planning, matching `ParamWidths::with_param_locations`).
    invalid: bool,
}

/// Summary of position-output semantics across exported `pos1..pos3` slots,
/// shared by Vertex (`graphics.rs`) and Mesh (`mesh.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ActivePosOutputs {
    pub(super) uses_point_size: bool,
    pub(super) uses_layer: bool,
    pub(super) uses_viewport_index: bool,
    pub(super) uses_packed_layer: bool,
    pub(super) uses_packed_viewport: bool,
    pub(super) clip_distance_len: u32,
    pub(super) cull_distance_len: u32,
}

impl PositionOutputs {
    /// Empty layout: `pos1..pos3` are unallocated.
    pub const fn new() -> Self {
        Self {
            slots: [None; 3],
            invalid: false,
        }
    }

    /// Configures `pos_index` (`1..=3`, corresponding to `pos1..=pos3`) with
    /// explicit channel mappings. Out-of-range `pos_index` marks the layout
    /// invalid so planning refuses `"vertex output semantic"`.
    pub fn with_slot(mut self, pos_index: u8, channels: [PosChannel; 4]) -> Self {
        if (1..=3).contains(&pos_index) {
            self.slots[usize::from(pos_index - 1)] = Some(channels);
        } else {
            self.invalid = true;
        }
        self
    }

    /// Decodes an AMD GFX10 / RDNA 2 `PA_CL_VS_OUT_CNTL` (`0x2881C`) register
    /// value into compacted `pos1..pos3` slots, dense `ClipDistance[0..M]` and
    /// `CullDistance[0..N]` indices, and discrete vs. side-bus misc packing.
    /// Unsupported bits (`17`, `20`, `25..=31`), inconsistent vector enables,
    /// or `M + N > 8` mark the layout invalid so planning refuses
    /// `"vertex output semantic"` / `"mesh output semantic"`.
    pub fn from_pa_cl_vs_out_cntl(raw: u32) -> Self {
        // Unsupported hardware fields:
        // - bit 17: USE_VTX_EDGE_FLAG
        // - bit 20: USE_VTX_KILL_FLAG
        // - bits 25..=31: USE_VTX_GS_CUT_FLAG, USE_VTX_LINE_WIDTH,
        //   USE_VTX_VRS_RATE, rate combiners, and reserved bits.
        const UNSUPPORTED_BITS: u32 = (1 << 17) | (1 << 20) | (0x7F << 25);
        if raw & UNSUPPORTED_BITS != 0 {
            return Self {
                slots: [None; 3],
                invalid: true,
            };
        }

        let clip_mask = (raw & 0xFF) as u8;
        let cull_mask = ((raw >> 8) & 0xFF) as u8;
        let use_point_size = (raw >> 16) & 1 != 0;
        let use_layer = (raw >> 18) & 1 != 0;
        let use_viewport = (raw >> 19) & 1 != 0;
        let misc_ena = (raw >> 21) & 1 != 0;
        let ccdist0_ena = (raw >> 22) & 1 != 0;
        let ccdist1_ena = (raw >> 23) & 1 != 0;
        let side_bus = (raw >> 24) & 1 != 0;

        if ((use_point_size || use_layer || use_viewport) && !misc_ena)
            || (((clip_mask & 0x0F) != 0 || (cull_mask & 0x0F) != 0) && !ccdist0_ena)
            || (((clip_mask & 0xF0) != 0 || (cull_mask & 0xF0) != 0) && !ccdist1_ena)
        {
            return Self {
                slots: [None; 3],
                invalid: true,
            };
        }

        let mut dist_channels = [PosChannel::Unused; 8];
        let mut next_clip = 0u8;
        let mut next_cull = 0u8;
        for k in 0..8u8 {
            let is_clip = (clip_mask >> k) & 1 != 0;
            let is_cull = (cull_mask >> k) & 1 != 0;
            dist_channels[usize::from(k)] = match (is_clip, is_cull) {
                (false, false) => PosChannel::Unused,
                (true, false) => {
                    let clip = next_clip;
                    next_clip += 1;
                    PosChannel::Scalar(PosSemantic::ClipDistance(clip))
                }
                (false, true) => {
                    let cull = next_cull;
                    next_cull += 1;
                    PosChannel::Scalar(PosSemantic::CullDistance(cull))
                }
                (true, true) => {
                    let clip = next_clip;
                    let cull = next_cull;
                    next_clip += 1;
                    next_cull += 1;
                    PosChannel::ClipAndCull { clip, cull }
                }
            };
        }
        if next_clip + next_cull > 8 {
            return Self {
                slots: [None; 3],
                invalid: true,
            };
        }

        let mut slots = [None; 3];
        let mut next_slot = 0usize;
        if misc_ena {
            let x = if use_point_size {
                PosChannel::Scalar(PosSemantic::PointSize)
            } else {
                PosChannel::Unused
            };
            let z = if side_bus {
                if use_layer || use_viewport {
                    PosChannel::PackedLayerViewport {
                        layer: use_layer,
                        viewport: use_viewport,
                    }
                } else {
                    PosChannel::Unused
                }
            } else if use_layer {
                PosChannel::Scalar(PosSemantic::Layer)
            } else {
                PosChannel::Unused
            };
            let w = if !side_bus && use_viewport {
                PosChannel::Scalar(PosSemantic::ViewportIndex)
            } else {
                PosChannel::Unused
            };
            slots[next_slot] = Some([x, PosChannel::Unused, z, w]);
            next_slot += 1;
        }
        if ccdist0_ena {
            slots[next_slot] = Some([
                dist_channels[0],
                dist_channels[1],
                dist_channels[2],
                dist_channels[3],
            ]);
            next_slot += 1;
        }
        if ccdist1_ena {
            slots[next_slot] = Some([
                dist_channels[4],
                dist_channels[5],
                dist_channels[6],
                dist_channels[7],
            ]);
        }

        Self {
            slots,
            invalid: false,
        }
    }

    /// Channel layout for `pos_index` (`1..=3` for `pos1..=pos3`), if allocated.
    pub(super) fn slot(&self, pos_index: u8) -> Option<&[PosChannel; 4]> {
        if !(1..=3).contains(&pos_index) {
            return None;
        }
        self.slots[usize::from(pos_index - 1)].as_ref()
    }

    /// Validates that the layout has no invalid flags, unsupported semantics,
    /// duplicate built-ins, out-of-range or gapped clip/cull indices, or
    /// combined clip+cull count exceeding 8.
    pub(super) fn validate(&self, for_mesh: bool) -> Result<(), ShaderError> {
        let what = if for_mesh {
            "mesh output semantic"
        } else {
            "vertex output semantic"
        };
        let fail = || Err(ShaderError::Unsupported { offset: 0, what });
        if self.invalid {
            return fail();
        }
        let mut seen_point_size = false;
        let mut seen_layer = false;
        let mut seen_viewport = false;
        let mut clip_mask = 0u8;
        let mut cull_mask = 0u8;

        let mark_dist = |mask: &mut u8, idx: u8| -> bool {
            if idx >= 8 {
                return false;
            }
            let bit = 1u8 << idx;
            if *mask & bit != 0 {
                return false;
            }
            *mask |= bit;
            true
        };

        for channels in self.slots.iter().flatten() {
            for &ch in channels {
                match ch {
                    PosChannel::Unused => {}
                    PosChannel::Scalar(PosSemantic::Unsupported) => return fail(),
                    PosChannel::Scalar(PosSemantic::PointSize) => {
                        if seen_point_size {
                            return fail();
                        }
                        seen_point_size = true;
                    }
                    PosChannel::Scalar(PosSemantic::Layer) => {
                        if for_mesh || seen_layer {
                            return fail();
                        }
                        seen_layer = true;
                    }
                    PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                        if for_mesh || seen_viewport {
                            return fail();
                        }
                        seen_viewport = true;
                    }
                    PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                        if !mark_dist(&mut clip_mask, idx) {
                            return fail();
                        }
                    }
                    PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                        if !mark_dist(&mut cull_mask, idx) {
                            return fail();
                        }
                    }
                    PosChannel::PackedLayerViewport { layer, viewport } => {
                        if for_mesh || (!layer && !viewport) {
                            return fail();
                        }
                        if layer {
                            if seen_layer {
                                return fail();
                            }
                            seen_layer = true;
                        }
                        if viewport {
                            if seen_viewport {
                                return fail();
                            }
                            seen_viewport = true;
                        }
                    }
                    PosChannel::ClipAndCull { clip, cull } => {
                        if !mark_dist(&mut clip_mask, clip) || !mark_dist(&mut cull_mask, cull) {
                            return fail();
                        }
                    }
                }
            }
        }

        let clip_len = clip_mask.count_ones();
        let cull_len = cull_mask.count_ones();
        let is_contiguous = |mask: u8, len: u32| mask == ((1u16 << len) - 1) as u8;
        if !is_contiguous(clip_mask, clip_len)
            || !is_contiguous(cull_mask, cull_len)
            || clip_len + cull_len > 8
        {
            return fail();
        }
        Ok(())
    }

    /// Summarizes which built-ins and array lengths are needed by the `pos1..pos3`
    /// slots actually targeted by `exp` instructions (`used_slots[i] == true`).
    pub(super) fn active_summary(&self, used_slots: [bool; 3]) -> ActivePosOutputs {
        let mut summary = ActivePosOutputs::default();
        let mut max_clip: Option<u8> = None;
        let mut max_cull: Option<u8> = None;

        for (slot_idx, &used) in used_slots.iter().enumerate() {
            if !used {
                continue;
            }
            let Some(channels) = self.slots[slot_idx] else {
                continue;
            };
            for ch in channels {
                match ch {
                    PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
                    PosChannel::Scalar(PosSemantic::PointSize) => summary.uses_point_size = true,
                    PosChannel::Scalar(PosSemantic::Layer) => summary.uses_layer = true,
                    PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                        summary.uses_viewport_index = true;
                    }
                    PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                        max_clip = Some(max_clip.map_or(idx, |m| m.max(idx)));
                    }
                    PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                        max_cull = Some(max_cull.map_or(idx, |m| m.max(idx)));
                    }
                    PosChannel::PackedLayerViewport { layer, viewport } => {
                        summary.uses_layer |= layer;
                        summary.uses_viewport_index |= viewport;
                        summary.uses_packed_layer |= layer;
                        summary.uses_packed_viewport |= viewport;
                    }
                    PosChannel::ClipAndCull { clip, cull } => {
                        max_clip = Some(max_clip.map_or(clip, |m| m.max(clip)));
                        max_cull = Some(max_cull.map_or(cull, |m| m.max(cull)));
                    }
                }
            }
        }

        summary.clip_distance_len = max_clip.map_or(0, |m| u32::from(m) + 1);
        summary.cull_distance_len = max_cull.map_or(0, |m| u32::from(m) + 1);
        summary
    }

    /// Whether any `pos1..pos3` slot needs entry zero-initialization: either
    /// written by multiple exports with at least one partial mask, or unwritten
    /// while holding a distance index below an exported array length.
    pub(super) fn needs_entry_init(
        &self,
        slot_writes: [(usize, bool); 3],
        summary: ActivePosOutputs,
    ) -> bool {
        self.try_for_each_entry_init_channel(slot_writes, summary, |_| Err(()))
            .is_err()
    }

    /// Invokes `f` for every active channel that requires entry zero-init,
    /// splitting `ClipAndCull` on unwritten slots into individual active
    /// `ClipDistance` / `CullDistance` channels.
    pub(super) fn try_for_each_entry_init_channel<E>(
        &self,
        slot_writes: [(usize, bool); 3],
        summary: ActivePosOutputs,
        mut f: impl FnMut(PosChannel) -> Result<(), E>,
    ) -> Result<(), E> {
        for slot_idx in 0..3 {
            let Some(channels) = self.slots[slot_idx] else {
                continue;
            };
            let (writes, partial) = slot_writes[slot_idx];
            if writes > 1 && partial {
                for ch in channels {
                    if !matches!(
                        ch,
                        PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported)
                    ) {
                        f(ch)?;
                    }
                }
            } else if writes == 0 {
                for ch in channels {
                    match ch {
                        PosChannel::Scalar(PosSemantic::ClipDistance(idx))
                            if u32::from(idx) < summary.clip_distance_len =>
                        {
                            f(ch)?;
                        }
                        PosChannel::Scalar(PosSemantic::CullDistance(idx))
                            if u32::from(idx) < summary.cull_distance_len =>
                        {
                            f(ch)?;
                        }
                        PosChannel::ClipAndCull { clip, cull } => {
                            if u32::from(clip) < summary.clip_distance_len {
                                f(PosChannel::Scalar(PosSemantic::ClipDistance(clip)))?;
                            }
                            if u32::from(cull) < summary.cull_distance_len {
                                f(PosChannel::Scalar(PosSemantic::CullDistance(cull)))?;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }
}
