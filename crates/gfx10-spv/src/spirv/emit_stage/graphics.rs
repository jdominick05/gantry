//! Vertex and Fragment stage entry points (`emit_vertex_root`,
//! `emit_fragment_root`), graphics I/O planning, `v_interp_*` lowering, and
//! `exp` export / `OpDemoteToHelperInvocation` emission.
use super::*;
use crate::io::{Barycentric, Input, Interp};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const OP_F_SUB: u32 = 131;
const GLSL_FMA: u32 = 50;
const OP_TYPE_ARRAY: u32 = 28;
const DECORATION_PER_VERTEX_KHR: u32 = 5285;

/// Options controlling vertex stage SPIR-V emission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexOptions {
    /// Negate clip-space `Position.y` when exporting `pos0` (D3D-to-Vulkan Y inversion).
    pub flip_y: bool,
}

const MAX_PARAM_LOC: u8 = 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitTarget {
    /// Legacy `#363` declaration (`with_split_half_rows`): secondary Location
    /// is `row + 1` and requires `is_half(row) && row + 1 <= 31 && is_half(row + 1)`.
    Adjacent,
    /// Explicit secondary Vulkan `Location` (`with_split_half_row_targets`):
    /// requires `is_half(row)`, `row <= 31`, `loc <= 31`, and `loc != primary_location(row)`.
    Explicit(u8),
    /// Two conflicting split declarations for the same row; refused as `"split half row"`.
    Conflict,
}

fn insert_split_target(map: &mut BTreeMap<u8, SplitTarget>, row: u8, target: SplitTarget) {
    match map.get_mut(&row) {
        Some(existing) if *existing != target => *existing = SplitTarget::Conflict,
        Some(_) => {}
        None => {
            map.insert(row, target);
        }
    }
}

/// Which parameter rows hold two f16 values per dword (RFC 0015 section 7.2,
/// per-dword `half_mask` bits 0..=3), which of them are split across two
/// `Location`s (#363, #437), how console rows map to Vulkan `Location`s (#437),
/// and how many VGPRs the hardware initializes at wave start (#351).
///
/// Whether a row (or dword within a row) is 16-bit is a fact about the program
/// pair that a module cannot infer, so the caller supplies it, from the
/// container signature that names both stages' rows. The default has no half
/// row: every row is 32-bit (`half_mask == 0`).
///
/// A split row `r` is a plain export (or the pixel side's matching `attr r`
/// channels) whose non-straddling channel packing (`row_channel_layout`)
/// places at least one enabled dword in the secondary `Location` (`slot == 1`,
/// [`Self::split_location`]); dwords in `slot == 0` go to the primary
/// `Location` (`primary_location(r)`, defaulting to `r`). Under the legacy
/// [`Self::with_split_half_rows`], the caller expresses a pure 16-bit split on
/// BOTH stages as
/// `ParamWidths::with_half_rows([r, r + 1]).with_split_half_rows([r])`; under
/// [`Self::with_split_half_row_targets`], [`Self::pack_locations`], or
/// [`Self::pack_row_masks`], the secondary `Location` is decoupled from console
/// row `r + 1` and may target any free `Location` in `0..=31` (including
/// splitting `param31`, packing adjacent/consecutive split rows, or mixed
/// 16-bit/32-bit rows). A split declaration is valid only when the vertex/mesh
/// program actually exports a `slot == 1` dword of the row: such a program
/// declared split for a row it never so writes is refused (`split half row`).
///
/// The hardware VGPR count is likewise a caller fact the module cannot
/// infer: how many low VGPRs the hardware loads before the program runs for
/// this stage (a pixel shader's input-enable/address metadata, a vertex
/// shader's VGPR component count, a mesh shader's likewise). It scopes the
/// undefined-input gate (#351): with `Some(n)`, a read of an undeclared
/// program-input VGPR below `n` is refused; registers at or past `n` are
/// undefined on the console too and keep the `OpUndef` behaviour. The
/// default `None` disables the gate entirely, exactly as before #351.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParamWidths {
    half_masks: BTreeMap<u8, u8>,
    hardware_vgprs: Option<u32>,
    split_rows: BTreeMap<u8, SplitTarget>,
    param_locations: BTreeMap<u8, u8>,
    raw_barycentrics: bool,
    position_outputs: Option<PositionOutputs>,
}

impl ParamWidths {
    /// A set whose full 16-bit half rows (`half_mask == 0xF`) are `rows`.
    pub fn with_half_rows(rows: impl IntoIterator<Item = u8>) -> Self {
        Self {
            half_masks: rows.into_iter().map(|r| (r, 0xF)).collect(),
            hardware_vgprs: None,
            split_rows: BTreeMap::new(),
            param_locations: BTreeMap::new(),
            raw_barycentrics: false,
            position_outputs: None,
        }
    }

    /// Supplies per-dword 4-bit `half_mask` values (`0x0..=0xF`) for console
    /// parameter rows `(row, half_mask)`: bit `c` set means dword `c` carries
    /// two packed 16-bit values, bit `c` clear means one 32-bit value. Masks
    /// with bits outside `0..=3` or conflicting masks for the same row are
    /// refused deterministically as `"half row mask"`.
    pub fn with_half_row_masks(mut self, rows: impl IntoIterator<Item = (u8, u8)>) -> Self {
        for (row, mask) in rows {
            if mask & !0xF != 0 {
                self.half_masks.insert(row, mask);
                continue;
            }
            match self.half_masks.get_mut(&row) {
                Some(existing) if *existing != mask => *existing = u8::MAX,
                Some(_) => {}
                None => {
                    self.half_masks.insert(row, mask);
                }
            }
        }
        self
    }

    /// Returns the 4-bit per-dword half mask (`0..=0xF`) for console parameter
    /// row `row`, defaulting to `0` (all 32-bit dwords).
    pub fn half_mask(&self, row: u8) -> u8 {
        self.half_masks.get(&row).copied().unwrap_or(0)
    }

    pub(super) fn validate_half_masks(&self) -> Result<(), ShaderError> {
        for &mask in self.half_masks.values() {
            need(mask & !0xF == 0, 0, "half row mask")?;
        }
        Ok(())
    }

    /// Overrides the primary Vulkan `Location` for each console parameter row
    /// `(row, location)` (`0..=31`). Any console row not listed defaults to
    /// identity `Location row`. Conflicting overrides for the same row are
    /// refused during planning as `"param location"`.
    pub fn with_param_locations(mut self, rows: impl IntoIterator<Item = (u8, u8)>) -> Self {
        for (row, loc) in rows {
            match self.param_locations.get_mut(&row) {
                Some(existing) if *existing != loc => *existing = u8::MAX,
                Some(_) => {}
                None => {
                    self.param_locations.insert(row, loc);
                }
            }
        }
        self
    }

    /// This set with `rows` declared split half rows (#363): a plain export
    /// of dwords 2 and 3 to row `r`, and a pixel read of `attr r` channels 2
    /// and 3, go to `Location r + 1`. The caller declares `r` and `r + 1` as
    /// half rows too (see the type's documentation).
    pub fn with_split_half_rows(mut self, rows: impl IntoIterator<Item = u8>) -> Self {
        for row in rows {
            insert_split_target(&mut self.split_rows, row, SplitTarget::Adjacent);
        }
        self
    }

    /// Declares each `(row, second_location)` as a split half row whose
    /// dwords 0..=1 use `primary_location(row)` and whose dwords 2..=3 use
    /// explicit Vulkan `Location second_location` (`0..=31`). Unlike
    /// [`Self::with_split_half_rows`], `second_location` does not need to be
    /// `row + 1` or declared in `half_rows`.
    pub fn with_split_half_row_targets(mut self, rows: impl IntoIterator<Item = (u8, u8)>) -> Self {
        for (row, loc) in rows {
            insert_split_target(&mut self.split_rows, row, SplitTarget::Explicit(loc));
        }
        self
    }

    /// Deterministic shared-signature allocator for `(row, is_half, is_split)`:
    /// sorts entries by console `row` and assigns compact sequential Vulkan
    /// `Location`s starting at `0` (1 `Location` per non-split row, 2
    /// `Location`s per split half row). Refuses out-of-range or duplicate rows
    /// (`"param location"`), split non-half rows (`"split half row"`), or
    /// signatures needing more than 32 `Location`s (`"param location limit"`).
    pub fn pack_locations(
        rows: impl IntoIterator<Item = (u8, bool, bool)>,
    ) -> Result<Self, ShaderError> {
        let mut sorted: BTreeMap<u8, (bool, bool)> = BTreeMap::new();
        for (row, is_half, is_split) in rows {
            need(row <= MAX_PARAM_LOC, 0, "param location")?;
            need(
                sorted.insert(row, (is_half, is_split)).is_none(),
                0,
                "param location",
            )?;
            need(!is_split || is_half, 0, "split half row")?;
        }
        let mut widths = Self::default();
        let mut next = 0u16;
        for (row, (is_half, is_split)) in sorted {
            let need_locs = if is_split { 2u16 } else { 1u16 };
            need(next + need_locs <= 32, 0, "param location limit")?;
            let primary = next as u8;
            widths.param_locations.insert(row, primary);
            if is_half {
                widths.half_masks.insert(row, 0xF);
            }
            if is_split {
                widths
                    .split_rows
                    .insert(row, SplitTarget::Explicit(primary + 1));
            }
            next += need_locs;
        }
        Ok(widths)
    }

    /// Deterministic shared-signature allocator for per-dword mixed-width rows
    /// `(row, half_mask, used_dwords_mask)`: sorts entries by console `row`
    /// and assigns compact sequential Vulkan `Location`s starting at `0` (1
    /// `Location` when every used dword `c` maps to `slot == 0` under
    /// `row_channel_layout`, 2 `Location`s when any used dword maps to
    /// `slot == 1`). Refuses out-of-range or duplicate rows (`"param location"`),
    /// invalid `half_mask & !0xF != 0` (`"half row mask"`), or signatures
    /// needing more than 32 `Location`s (`"param location limit"`).
    pub fn pack_row_masks(
        rows: impl IntoIterator<Item = (u8, u8, u8)>,
    ) -> Result<Self, ShaderError> {
        let mut sorted: BTreeMap<u8, (u8, u8)> = BTreeMap::new();
        for (row, half_mask, used_dwords_mask) in rows {
            need(row <= MAX_PARAM_LOC, 0, "param location")?;
            need(half_mask & !0xF == 0, 0, "half row mask")?;
            need(
                sorted.insert(row, (half_mask, used_dwords_mask)).is_none(),
                0,
                "param location",
            )?;
        }
        let mut widths = Self::default();
        let mut next = 0u16;
        for (row, (half_mask, used_dwords_mask)) in sorted {
            let layout = row_channel_layout(half_mask);
            let is_split = (0..4u8)
                .any(|c| ((used_dwords_mask >> c) & 1 != 0) && layout[usize::from(c)].0 == 1);
            let need_locs = if is_split { 2u16 } else { 1u16 };
            need(next + need_locs <= 32, 0, "param location limit")?;
            let primary = next as u8;
            widths.param_locations.insert(row, primary);
            if half_mask != 0 {
                widths.half_masks.insert(row, half_mask);
            }
            if is_split {
                widths
                    .split_rows
                    .insert(row, SplitTarget::Explicit(primary + 1));
            }
            next += need_locs;
        }
        Ok(widths)
    }

    pub(super) fn channel_loc_comp(&self, row: u8, chan: u8) -> (u8, u8) {
        let (slot, base) = row_channel_layout(self.half_mask(row))[usize::from(chan)];
        let loc = if slot == 1 {
            self.split_location(row).expect("validated split")
        } else {
            self.primary_location(row)
        };
        (loc, base)
    }

    /// The primary Vulkan `Location` for console parameter row `row`.
    pub fn primary_location(&self, row: u8) -> u8 {
        self.param_locations.get(&row).copied().unwrap_or(row)
    }

    /// The secondary Vulkan `Location` for split console row `row`, if valid.
    pub fn split_location(&self, row: u8) -> Option<u8> {
        self.split_target_effective(row).ok().flatten()
    }

    fn raw_split_location(&self, row: u8) -> Option<u8> {
        match self.split_rows.get(&row)? {
            SplitTarget::Adjacent => row.checked_add(1),
            &SplitTarget::Explicit(loc) => Some(loc),
            SplitTarget::Conflict => None,
        }
    }

    fn split_target_effective(&self, row: u8) -> Result<Option<u8>, &'static str> {
        match self.split_rows.get(&row) {
            None => Ok(None),
            Some(SplitTarget::Adjacent) => {
                if self.split_pair(row) {
                    Ok(Some(row + 1))
                } else {
                    Err("split half row")
                }
            }
            Some(&SplitTarget::Explicit(loc)) => {
                if row <= MAX_PARAM_LOC && self.is_half(row) && loc <= MAX_PARAM_LOC {
                    Ok(Some(loc))
                } else {
                    Err("split half row")
                }
            }
            Some(SplitTarget::Conflict) => Err("split half row"),
        }
    }

    /// Whether parameter row `row` has any 16-bit dword (`half_mask(row) != 0`).
    pub fn is_half(&self, row: u8) -> bool {
        self.half_mask(row) != 0
    }

    /// Whether row `row` is declared a split half row (#363, #437).
    pub fn is_split_half(&self, row: u8) -> bool {
        self.split_rows.contains_key(&row)
    }

    /// Whether `row` and the row after it are both declared half rows, so a
    /// legacy adjacent split declaration for `row` can be carried. The second
    /// row is at most the last parameter row (31): a split at row 31 would
    /// declare `Location 32`, past the last parameter target.
    pub(super) fn split_pair(&self, row: u8) -> bool {
        self.is_half(row)
            && row
                .checked_add(1)
                .is_some_and(|next| next <= MAX_PARAM_LOC && self.is_half(next))
    }

    /// The rows declared split, for the vertex/mesh check that the program
    /// writes dwords 2 and 3 of each (#363).
    pub(super) fn splits(&self) -> impl Iterator<Item = u8> + '_ {
        self.split_rows.keys().copied()
    }

    /// This set with the caller's hardware-initialized VGPR count (#351):
    /// the stage hardware-loads VGPRs `0..n` at wave start.
    pub fn with_hardware_vgprs(mut self, n: u32) -> Self {
        self.hardware_vgprs = Some(n);
        self
    }

    /// The caller's hardware-initialized VGPR count, if supplied (#351).
    pub(super) fn hardware_vgprs(&self) -> Option<u32> {
        self.hardware_vgprs
    }

    /// Allow raw reads of perspective-centre barycentrics `(i, j)` via
    /// SPIR-V `BaryCoordKHR` (issue #373). Default `false`: when off, every
    /// raw barycentric read refuses as `"raw barycentric read"` and existing
    /// modules stay word-identical.
    pub fn with_raw_barycentrics(mut self, enabled: bool) -> Self {
        self.raw_barycentrics = enabled;
        self
    }

    /// Whether raw reads of perspective-centre barycentrics are allowed (#373).
    pub(super) fn raw_barycentrics(&self) -> bool {
        self.raw_barycentrics
    }

    /// Supplies the `pos1..pos3` output semantic layout for Vertex and Mesh
    /// stages. Default `None` preserves existing `pos1..pos3` refusals and
    /// word-identical SPIR-V output.
    pub fn with_position_outputs(mut self, outputs: PositionOutputs) -> Self {
        self.position_outputs = Some(outputs);
        self
    }

    /// Configured `pos1..pos3` output semantic layout, if any.
    pub(super) fn position_outputs(&self) -> Option<&PositionOutputs> {
        self.position_outputs.as_ref()
    }
}

/// Resolve and record ownership of the primary Vulkan `Location` (`slot 0`) for
/// console parameter `row`.
pub(super) fn resolve_primary(
    widths: &ParamWidths,
    loc_owner: &mut BTreeMap<u8, (u8, u8)>,
    row: u8,
    off: usize,
) -> Result<u8, ShaderError> {
    let loc = widths.primary_location(row);
    need(
        row <= MAX_PARAM_LOC && loc <= MAX_PARAM_LOC,
        off,
        "param location",
    )?;
    for (&other, _) in &widths.split_rows {
        if other != row && widths.raw_split_location(other) == Some(loc) {
            return err(off, "split half row conflict");
        }
    }
    if let Some(&(prev_row, prev_slot)) = loc_owner.get(&loc)
        && (prev_row, prev_slot) != (row, 0)
    {
        return err(
            off,
            if prev_slot == 1 {
                "split half row conflict"
            } else {
                "param location conflict"
            },
        );
    }
    loc_owner.insert(loc, (row, 0));
    Ok(loc)
}

/// Resolve and record ownership of the secondary Vulkan `Location` (`slot 1`)
/// for split console parameter `row`.
pub(super) fn resolve_split_second(
    widths: &ParamWidths,
    loc_owner: &mut BTreeMap<u8, (u8, u8)>,
    row: u8,
    off: usize,
) -> Result<u8, ShaderError> {
    let loc1 = widths
        .split_target_effective(row)
        .map_err(|what| ShaderError::Unsupported { offset: off, what })?
        .ok_or(ShaderError::Unsupported {
            offset: off,
            what: "16-bit row dword",
        })?;
    let loc0 = widths.primary_location(row);
    need(loc1 != loc0, off, "split half row conflict")?;
    if let Some(&(prev_row, prev_slot)) = loc_owner.get(&loc1)
        && (prev_row, prev_slot) != (row, 1)
    {
        return err(off, "split half row conflict");
    }
    loc_owner.insert(loc1, (row, 1));
    Ok(loc1)
}

/// Maps each console dword `c in 0..4` of a row with per-dword 16-bit mask
/// `half_mask` (bits 0..=3) to `(slot, base_component)` with non-straddling
/// packing:
/// - `slot` is `0` (primary `Location`) or `1` (secondary `Location`).
/// - `base_component` is `0..=3` for a 32-bit dword (1 component) and `0..=2`
///   for a 16-bit dword (2 consecutive components: `base_component` = low half,
///   `base_component + 1` = high half).
pub(in crate::spirv) fn row_channel_layout(half_mask: u8) -> [(u8, u8); 4] {
    let mut out = [(0u8, 0u8); 4];
    let mut slot = 0u8;
    let mut comp = 0u8;
    for c in 0..4u8 {
        let width = if (half_mask >> c) & 1 != 0 { 2 } else { 1 };
        if comp + width > 4 {
            slot += 1;
            comp = 0;
        }
        out[usize::from(c)] = (slot, comp);
        comp += width;
    }
    out
}

pub(super) struct ParamExportPlan {
    pub(super) loc0: u8,
    pub(super) en0: u8,
    pub(super) write_slot0: bool,
    pub(super) loc1: Option<u8>,
    pub(super) en1: u8,
    pub(super) uses_half: bool,
}

/// Validates and plans a Vertex or Mesh `exp param<row>` across mixed-width,
/// compressed, and split-row layouts.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_param_export(
    widths: &ParamWidths,
    loc_owner: &mut BTreeMap<u8, (u8, u8)>,
    split_written: &mut BTreeSet<u8>,
    row: u8,
    src: &[Option<Operand>; 4],
    compr: bool,
    compr_err: &'static str,
    off: usize,
) -> Result<ParamExportPlan, ShaderError> {
    let half_mask = widths.half_mask(row);
    need(half_mask & !0xF == 0, off, "half row mask")?;
    if compr && half_mask == 0 {
        return err(off, compr_err);
    }
    let loc0 = resolve_primary(widths, loc_owner, row, off)?;
    let layout = row_channel_layout(half_mask);
    if compr {
        need(
            src.chunks_exact(2)
                .all(|p| p[0].is_some() == p[1].is_some()),
            off,
            "compressed export enable",
        )?;
        let mut en0 = 0u8;
        let mut uses_half = false;
        for d in 0..2usize {
            if src[2 * d].is_some() {
                need((half_mask >> d) & 1 != 0, off, compr_err)?;
                let (slot, base) = layout[d];
                debug_assert_eq!(slot, 0);
                en0 |= 0b11 << base;
                uses_half = true;
            }
        }
        return Ok(ParamExportPlan {
            loc0,
            en0,
            write_slot0: true,
            loc1: None,
            en1: 0,
            uses_half,
        });
    }
    let mut en = [0u8; 2];
    let mut loc1 = None;
    let mut uses_half = false;
    for (c, op) in src.iter().enumerate() {
        if op.is_none() {
            continue;
        }
        let (slot, base) = layout[c];
        let dword_half = (half_mask >> c) & 1 != 0;
        if slot == 1 && loc1.is_none() {
            loc1 = Some(resolve_split_second(widths, loc_owner, row, off)?);
            split_written.insert(row);
        }
        let bits = if dword_half {
            uses_half = true;
            0b11
        } else {
            0b01
        };
        en[usize::from(slot)] |= bits << base;
    }
    Ok(ParamExportPlan {
        loc0,
        en0: en[0],
        write_slot0: loc1.is_none() || en[0] != 0,
        loc1,
        en1: en[1],
        uses_half,
    })
}

/// The device-free vertex/pixel width contract (RFC 0015 section 7.3): the
/// first row of `rows` (the pixel stage's declared inputs) whose per-dword
/// `half_mask`, primary `Location`, or split `Location` `vs` and `fs` disagree
/// on is `Unsupported("param width mismatch")`. Also validates half masks,
/// bounds, and injectivity across `rows`.
///
/// `VkHost` cannot see this, since both stages' interface variables are
/// `vec4<f32>`; the caller builds both [`ParamWidths`] from one signature and
/// calls this.
pub fn check_param_link(
    vs: &ParamWidths,
    fs: &ParamWidths,
    rows: &[u8],
) -> Result<(), ShaderError> {
    vs.validate_half_masks()?;
    fs.validate_half_masks()?;
    let mut loc_owner: BTreeMap<u8, (u8, u8)> = BTreeMap::new();
    for &row in rows {
        need(
            vs.half_mask(row) == fs.half_mask(row)
                && vs.primary_location(row) == fs.primary_location(row)
                && vs.is_split_half(row) == fs.is_split_half(row),
            0,
            "param width mismatch",
        )?;
        let loc0 = vs.primary_location(row);
        need(
            row <= MAX_PARAM_LOC && loc0 <= MAX_PARAM_LOC,
            0,
            "param location",
        )?;
        let loc1_vs = vs
            .split_target_effective(row)
            .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        let loc1_fs = fs
            .split_target_effective(row)
            .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        need(loc1_vs == loc1_fs, 0, "param width mismatch")?;
        // Legacy `#363` callers pass `rows = &[r, r + 1]` where `r` uses
        // `SplitTarget::Adjacent` and `r + 1` is only the unremapped half-row
        // placeholder; skip slot-0 ownership for that placeholder row.
        let legacy_placeholder = row.checked_sub(1).is_some_and(|prev| {
            vs.split_rows.get(&prev) == Some(&SplitTarget::Adjacent)
                && !vs.param_locations.contains_key(&row)
                && !vs.is_split_half(row)
        });
        if !legacy_placeholder {
            if let Some(&(prev_row, prev_slot)) = loc_owner.get(&loc0)
                && (prev_row, prev_slot) != (row, 0)
            {
                return err(
                    0,
                    if prev_slot == 1 {
                        "split half row conflict"
                    } else {
                        "param location conflict"
                    },
                );
            }
            loc_owner.insert(loc0, (row, 0));
        }
        if let Some(loc1) = loc1_vs {
            need(loc1 != loc0, 0, "split half row conflict")?;
            if let Some(&(prev_row, prev_slot)) = loc_owner.get(&loc1)
                && (prev_row, prev_slot) != (row, 1)
            {
                return err(0, "split half row conflict");
            }
            loc_owner.insert(loc1, (row, 1));
        }
    }
    Ok(())
}

fn root_mode<'a>(block: &'a RootBlock, bindings: &'a [(u8, SgprBinding)]) -> RootMode<'a> {
    RootMode::Root(StageRoot { block, bindings })
}

/// Emit a Vertex SPIR-V module using an RFC 0008 [`RootBlock`] and user-SGPR
/// [`SgprBinding`]s.
pub fn emit_vertex_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    options: VertexOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_vertex_root_with(
        program,
        io,
        root,
        bindings,
        options,
        &ParamWidths::default(),
    )
}

/// [`emit_vertex_root`] with the caller's [`ParamWidths`] (RFC 0015): a
/// compressed export, or a plain export of packed halves, to a half row writes
/// each enabled half widened exactly into the row's `Location`. With
/// `ParamWidths::default()` this is `emit_vertex_root`.
pub fn emit_vertex_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    options: VertexOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        root_mode(root, bindings),
        StageConfig::Vertex,
        options,
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

/// Emit a Fragment SPIR-V module using an RFC 0008 [`RootBlock`] and user-SGPR
/// [`SgprBinding`]s.
pub fn emit_fragment_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
) -> Result<SpirvModule, ShaderError> {
    emit_fragment_root_with(program, io, root, bindings, &ParamWidths::default())
}

/// [`emit_fragment_root`] with the caller's [`ParamWidths`] (RFC 0015): a
/// `v_interp_p1ll_f16` / `v_interp_p2_f16` pair on a half row reads the row's
/// `Location`, rounds the interpolated f32 once to f16 and writes the half
/// `op_sel[3]` selects. With `ParamWidths::default()` this is
/// `emit_fragment_root`.
pub fn emit_fragment_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        root_mode(root, bindings),
        StageConfig::Fragment,
        VertexOptions::default(),
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

fn err<T>(offset: usize, what: &'static str) -> Result<T, ShaderError> {
    Err(ShaderError::Unsupported { offset, what })
}
fn need(c: bool, off: usize, what: &'static str) -> Result<(), ShaderError> {
    if c { Ok(()) } else { err(off, what) }
}
fn req<T>(o: Option<T>, off: usize, what: &'static str) -> Result<T, ShaderError> {
    o.ok_or(ShaderError::Unsupported { offset: off, what })
}

fn bary_decs(kind: Barycentric, off: usize) -> Result<&'static [u32], ShaderError> {
    Ok(match kind {
        Barycentric::PerspectiveCenter => &[],
        Barycentric::PerspectiveCentroid => &[16],
        Barycentric::PerspectiveSample => &[17],
        Barycentric::LinearCenter => &[13],
        Barycentric::LinearCentroid => &[13, 16],
        Barycentric::LinearSample => &[13, 17],
        Barycentric::PerspectivePullModel => return err(off, "pull model barycentric"),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct InterpHalf {
    kind: Barycentric,
    attr: u8,
    chan: u8,
    /// The f16 pair's half of the row's dword (`attr_word`); `None` for the
    /// 32-bit pair.
    word: Option<u8>,
    exec: Option<Value>,
}

impl InterpHalf {
    fn loc(self, widths: &ParamWidths) -> u8 {
        widths.channel_loc_comp(self.attr, self.chan).0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum VarKey {
    Builtin(u32),
    InLoc(u8),
    OutLoc(u8),
}
pub(super) struct GfxVar {
    pub(super) id: u32,
    pub(super) kind: u8,
    decs: &'static [u32],
} // 0=InU32,1=InBool,2=InV4,3=OutV4,4=OutF32,5=InV3,6=InPerVertexV4,7=OutI32,8=OutClipArray,9=OutCullArray

#[derive(Default)]
pub(super) struct GraphicsPlan {
    pub(super) vars: BTreeMap<VarKey, GfxVar>,
    scalar_loads: Vec<(VarKey, Value)>,
    v4_loads: Vec<(VarKey, Value, u8)>,
    pub(super) bary_loads: Vec<(Value, u8)>,
    pub(super) barycentrics: HashMap<Value, (Barycentric, u8)>,
    p1_halves: HashMap<Value, InterpHalf>,
    pub(super) per_vertex_locs: BTreeSet<u8>,
    pub(super) uses_per_vertex: bool,
    pub(super) uses_p1lv: bool,
    pub(super) per_vertex_live: Vec<Value>,
    pub(super) per_vertex_sites: HashSet<(usize, usize)>,
    pub(super) bary_center_vals: HashSet<Value>,
    pub(super) extra_u32_consts: Vec<u32>,
    pub(super) extra_f32_consts: Vec<u32>,
    in_f32_ptr: Option<u32>,
    pub(super) uses_demote: bool,
    pub(super) demote_helper: Option<u32>,
    pub(super) uses_sample_rate: bool,
    pub(super) uses_unpack_half: bool,
    /// The program carries an f16 interpolation, so its two default mode
    /// writes (`check_half_modes`) are accepted as no-ops.
    pub(super) uses_f16_interp: bool,
    /// The program has a flat `v_interp_mov_f32` on a 16-bit channel (RFC 0015 F3),
    /// requiring `F32ToF16` RNE repack constants without relaxing `s_round_mode`.
    pub(super) uses_half_mov: bool,
    /// Entry barycentric inputs feeding transparent copies without `BaryCoordKHR`.
    pub(super) bary_copy_inputs: HashSet<Value>,
    /// The caller's half rows (vertex stage only).
    widths: ParamWidths,
    /// A vertex export writes a half row, so the exact f16 widening's
    /// constants are needed.
    pub(super) uses_half_export: bool,
    /// Split rows whose dwords 2/3 some plain export writes (#363): a
    /// declaration for any other split row is refused at the end of `build`.
    split_written: BTreeSet<u8>,
    /// Active Vulkan `Location` -> `(console_row, slot)` ownership map (#437).
    loc_owner: BTreeMap<u8, (u8, u8)>,
    /// Vertex `OutLoc(loc)` write tracking `(write_count, any_partial_mask)` (#437).
    out_loc_writes: BTreeMap<u8, (usize, bool)>,
    /// True if any Vertex `OutLoc` has `write_count > 1 && any_partial_mask`.
    pub(super) has_partial_multi_out_loc: bool,
    /// `OpTypePointer Output f32` ID reserved when `has_partial_multi_out_loc`
    /// or `ClipDistance`/`CullDistance` arrays are declared.
    out_f32_ptr: Option<u32>,
    /// Vertex `pos1..pos3` write tracking `(write_count, any_partial_mask)` (#455).
    pos_slot_writes: [(usize, bool); 3],
    pub(super) clip_distance_len: u32,
    pub(super) cull_distance_len: u32,
    pub(super) uses_layer: bool,
    pub(super) uses_viewport_index: bool,
    pub(super) uses_i32_output: bool,
    pub(super) uses_uvec4_output: bool,
    pub(super) uses_ivec4_output: bool,
    color_output_kinds: [crate::ColorOutputKind; 8],
    uses_packed_layer: bool,
    uses_packed_viewport: bool,
    has_pos_aux_entry_init: bool,
    pub(super) depth_out: Option<u32>,
    pub(super) defined_vgprs: HashSet<Value>,
    /// Values carrying a declared barycentric input's bits (the taint of
    /// `build`), kept for the f16 p2's kept-half check at emission (#351).
    pub(super) bary_tainted: HashSet<Value>,
}

fn parse_vintrp(inst: &Inst) -> Result<(u8, &Operand, u8, u8), ShaderError> {
    let off = inst.machine.offset;
    let Fields::Vintrp { dst, src, attr } = &inst.fields else {
        return err(off, inst.name());
    };
    let Operand::Vector { reg, dwords: 1 } = *dst else {
        return err(off, inst.name());
    };
    let Operand::Attr { index, chan, high } = *attr else {
        return err(off, "interp attr");
    };
    need(!high, off, "interp f16")?;
    need(chan < 4, off, "interp channel")?;
    Ok((reg, src, index, chan))
}

/// A decoded `v_interp_p1ll_f16`, `v_interp_p1lv_f16`, or `v_interp_p2_f16` (RFC 0015 section 9).
struct InterpF16 {
    dst: u8,
    /// The I (p1) or J (p2) VGPR operand.
    ij: Operand,
    attr: u8,
    chan: u8,
    word: u8,
    /// `op_sel[3]`: the p2 writes the high half of its destination.
    high: bool,
    /// The p2's source 2, the p1 result it completes.
    p1: Option<u8>,
    /// `v_interp_p1lv_f16` source 2 (`P0` packed half selected by `word`).
    src2: Option<Operand>,
}

fn parse_interp_f16(inst: &Inst) -> Result<InterpF16, ShaderError> {
    parse_interp_f16_with(inst, false)
}

/// Decode an f16 interpolation and refuse what the lowering cannot carry:
/// `v_interp_p1lv_f16` without `raw_barycentrics` (section 9.4), a modifier
/// (section 9.5: `neg`, `abs`, `clamp`, `omod`, `op_sel[0..2]`, and `op_sel[3]`
/// on the p1, whose result is a whole f32 dword), and a channel past dword 1
/// of a half row (section 7.1).
fn parse_interp_f16_with(inst: &Inst, raw_barycentrics: bool) -> Result<InterpF16, ShaderError> {
    let (off, name) = (inst.machine.offset, inst.name());
    let p1lv = name == "v_interp_p1lv_f16";
    need(!p1lv || raw_barycentrics, off, "interp p1lv")?;
    let Fields::Valu(v) = &inst.fields else {
        return err(off, name);
    };
    let p2 = name == "v_interp_p2_f16";
    let opsel_mask = if p2 { 7 } else { 15 };
    let clean = v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.omod == 0
        && v.opsel & opsel_mask == 0
        && v.sdwa.is_none()
        && v.dpp.is_none();
    need(clean, off, "interp f16 modifier")?;
    let Some(Operand::Vector {
        reg: dst,
        dwords: 1,
    }) = v.dst
    else {
        return err(off, name);
    };
    let Some(&Operand::Attr { index, chan, high }) = v.src.first() else {
        return err(off, "interp attr");
    };
    need(chan < 4, off, "interp f16 channel")?;
    let barycentric = if p2 {
        "interp p2 barycentric"
    } else {
        "interp p1 barycentric"
    };
    let ij = *req(v.src.get(1), off, barycentric)?;
    let p1 = if p2 {
        let Some(&Operand::Vector { reg, dwords: 1 }) = v.src.get(2) else {
            return err(off, "unpaired interp p2");
        };
        Some(reg)
    } else {
        None
    };
    let src2 = if p1lv {
        Some(*req(v.src.get(2), off, name)?)
    } else {
        None
    };
    Ok(InterpF16 {
        dst,
        ij,
        attr: index,
        chan,
        word: u8::from(high),
        high: p2 && v.opsel & 8 != 0,
        p1,
        src2,
    })
}

/// The `Location` and base component an f16 interpolation reads (#363, #437,
/// #471): resolves `(slot, base)` via [`row_channel_layout`], mapping `slot 0`
/// to `primary_location(f.attr)` and `slot 1` to `split_location(f.attr)`.
fn interp_f16_loc(
    widths: &ParamWidths,
    loc_owner: &mut BTreeMap<u8, (u8, u8)>,
    f: &InterpF16,
    off: usize,
) -> Result<(u8, u8), ShaderError> {
    let half_mask = widths.half_mask(f.attr);
    need(half_mask & !0xF == 0, off, "half row mask")?;
    let loc0 = resolve_primary(widths, loc_owner, f.attr, off)?;
    let (slot, base) = row_channel_layout(half_mask)[usize::from(f.chan)];
    let chan_half = (half_mask >> f.chan) & 1 != 0;
    if !chan_half {
        if half_mask == 0 && f.chan >= 2 {
            if widths.is_split_half(f.attr) {
                resolve_split_second(widths, loc_owner, f.attr, off)?;
            }
            return err(off, "interp f16 channel");
        }
        return err(off, "interp f16 on a 32-bit row");
    }
    if slot == 1 {
        need(widths.is_split_half(f.attr), off, "interp f16 channel")?;
        let loc1 = resolve_split_second(widths, loc_owner, f.attr, off)?;
        return Ok((loc1, base));
    }
    Ok((loc0, base))
}

/// The `Location` and component an f32 or `mov` interpolation reads (#437,
/// #471, RFC 0015 F3): refuses 16-bit channels on `p1`/`p2` as
/// `"interp f32 on a 16-bit row"` (while accepting `v_interp_mov_f32` on 16-bit
/// channels) and `slot == 1` channels without a split target as
/// `"split half row"`.
fn interp_f32_loc(
    widths: &ParamWidths,
    loc_owner: &mut BTreeMap<u8, (u8, u8)>,
    attr: u8,
    chan: u8,
    mov: bool,
    off: usize,
) -> Result<(u8, u8), ShaderError> {
    let half_mask = widths.half_mask(attr);
    need(half_mask & !0xF == 0, off, "half row mask")?;
    let loc0 = resolve_primary(widths, loc_owner, attr, off)?;
    let chan_half = (half_mask >> chan) & 1 != 0;
    need(!chan_half || mov, off, "interp f32 on a 16-bit row")?;
    let (slot, base) = row_channel_layout(half_mask)[usize::from(chan)];
    if slot == 1 {
        need(widths.is_split_half(attr), off, "split half row")?;
        let loc1 = resolve_split_second(widths, loc_owner, attr, off)?;
        return Ok((loc1, base));
    }
    Ok((loc0, base))
}

/// Refuse a program whose round or denormal mode is not the nearest-even,
/// denormals-allowed setting an f16 interpolation assumes (RFC 0015 section
/// 9.5): any `s_round_mode` but 0 (every precision to nearest even) and any
/// `s_denorm_mode` but 0xF (every precision allows input and output
/// denormals). The two default encodings are then the no-ops the emitter
/// accepts in such a program; everywhere else both stay refused by name.
fn check_half_modes(program: &Program) -> Result<(), ShaderError> {
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Sopp { imm } = inst.fields else {
            continue;
        };
        let default = match inst.name() {
            "s_round_mode" => imm == 0,
            "s_denorm_mode" => imm == 0xF,
            _ => true,
        };
        need(default, inst.machine.offset, "interp f16 round mode")?;
    }
    Ok(())
}

/// Whether `reg` is the register an f16 p2 names as its source 2.
fn reads_p1_operand(inst: &Inst, reg: Reg) -> bool {
    matches!(&inst.fields, Fields::Valu(v)
        if matches!(v.src.get(2), Some(Operand::Vector { reg: s, .. }) if reg == Reg::V(*s)))
}

fn valu_plain_no_mods(inst: &Inst) -> Option<&crate::gfx10::Valu> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    (v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.omod == 0
        && v.opsel == 0
        && v.sdwa.is_none()
        && v.dpp.is_none())
    .then_some(v)
}

fn wqm_same_exec(wqm: &WqmState, a: Value, b: Value) -> bool {
    wqm.same_exec_wqm(a, b)
}

fn propagate_copy_interp_half(
    uses_exec: bool,
    wqm: &WqmState,
    all_active: &HashSet<Value>,
    h: InterpHalf,
    cur_exec: Option<Value>,
) -> Option<InterpHalf> {
    if !uses_exec || cur_exec == h.exec {
        return Some(h);
    }
    let (Some(a), Some(b)) = (h.exec, cur_exec) else {
        return None;
    };
    let a_all = all_active.contains(&a);
    let b_all = all_active.contains(&b);
    if a_all && b_all {
        if !wqm_same_exec(wqm, a, b) && wqm.is_exact(b) {
            Some(InterpHalf {
                exec: cur_exec,
                ..h
            })
        } else {
            Some(h)
        }
    } else if a_all && !b_all {
        (wqm.is_exact(b) || wqm_same_exec(wqm, a, b)).then_some(InterpHalf {
            exec: cur_exec,
            ..h
        })
    } else if !a_all && b_all {
        Some(h)
    } else {
        None
    }
}

fn interp_exec_compatible(
    uses_exec: bool,
    wqm: &WqmState,
    all_active: &HashSet<Value>,
    p1_exec: Option<Value>,
    p2_exec: Option<Value>,
    f16_distinct_dst: bool,
) -> bool {
    if !uses_exec || p1_exec == p2_exec {
        return true;
    }
    let (Some(a), Some(b)) = (p1_exec, p2_exec) else {
        return false;
    };
    if !all_active.contains(&a) {
        return false;
    }
    if all_active.contains(&b) {
        return wqm_same_exec(wqm, a, b);
    }
    f16_distinct_dst && (wqm.is_exact(b) || wqm_same_exec(wqm, a, b))
}

fn read_bary(
    inst: &Inst,
    src: &Operand,
    want: u8,
    bs: &HashMap<Value, (Barycentric, u8)>,
    what: &'static str,
) -> Result<Barycentric, ShaderError> {
    let off = inst.machine.offset;
    let Operand::Vector { reg, dwords: 1 } = *src else {
        return err(off, what);
    };
    let &(kind, idx) = req(bs.get(&req(inst.read(Reg::V(reg)), off, what)?), off, what)?;
    need(idx == want, off, what)?;
    Ok(kind)
}

fn propagate_bary_copies(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    seeds: &HashMap<Value, (Barycentric, u8)>,
) -> HashMap<Value, (Barycentric, u8)> {
    let mut copies = seeds.clone();
    if copies.is_empty() {
        return copies;
    }
    while {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if copies.contains_key(&phi.value) {
                    continue;
                }
                let mut common: Option<(Barycentric, u8)> = None;
                let mut ok = !phi.args.is_empty() || (entry_preheader && bi == 0);
                if entry_preheader && bi == 0 {
                    if let Some(&(_, arg)) = program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                        && let Some(&b) = copies.get(&arg)
                    {
                        common = Some(b);
                    } else {
                        ok = false;
                    }
                }
                if ok {
                    for &arg in &phi.args {
                        if arg == phi.value {
                            continue;
                        }
                        match (common, copies.get(&arg).copied()) {
                            (None, Some(b)) => common = Some(b),
                            (Some(prev), Some(b)) if prev == b => {}
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok && let Some(b) = common {
                    changed |= copies.insert(phi.value, b).is_none();
                }
            }
            for inst in &block.insts {
                let Some(v) = valu_plain_no_mods(inst) else {
                    continue;
                };
                let Some(Operand::Vector {
                    reg: dst_reg,
                    dwords: 1,
                }) = v.dst
                else {
                    continue;
                };
                let Some(dst_val) = inst.write(Reg::V(dst_reg)) else {
                    continue;
                };
                if copies.contains_key(&dst_val) {
                    continue;
                }
                let src_bary = match inst.name() {
                    "v_mov_b32" => v
                        .src
                        .first()
                        .and_then(|s| match *s {
                            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                            _ => None,
                        })
                        .and_then(|val| copies.get(&val).copied()),
                    "v_cndmask_b32" => {
                        let s0 = v.src.first().and_then(|s| match *s {
                            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                            _ => None,
                        });
                        let s1 = v.src.get(1).and_then(|s| match *s {
                            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                            _ => None,
                        });
                        match (
                            s0.and_then(|val| copies.get(&val).copied()),
                            s1.and_then(|val| copies.get(&val).copied()),
                        ) {
                            (Some(b0), Some(b1)) if b0 == b1 => Some(b0),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(b) = src_bary
                    && (exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
                        || inst
                            .read(Reg::V(dst_reg))
                            .and_then(|old| copies.get(&old).copied())
                            == Some(b))
                {
                    changed |= copies.insert(dst_val, b).is_none();
                }
            }
        }
        changed
    } {}
    copies
}

fn is_bary_copy_inst(inst: &Inst, bary_copies: &HashMap<Value, (Barycentric, u8)>) -> bool {
    matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32")
        && valu_plain_no_mods(inst).is_some()
        && inst
            .writes
            .iter()
            .any(|&(w, dst_val)| matches!(w, Reg::V(_)) && bary_copies.contains_key(&dst_val))
}

fn can_promote_custom_bary(
    program: &Program,
    raw_bary: bool,
    inst: &Inst,
    op: &Operand,
    defined_vgprs: &HashSet<Value>,
    barycentrics: &HashMap<Value, (Barycentric, u8)>,
    bary_copies: &HashMap<Value, (Barycentric, u8)>,
) -> bool {
    if !raw_bary {
        return false;
    }
    match *op {
        Operand::Vector { reg, dwords: 1 } => {
            let Some(val) = inst.read(Reg::V(reg)) else {
                return false;
            };
            if is_undefined_vgpr_input(program, defined_vgprs, barycentrics, Reg::V(reg), val) {
                return false;
            }
            bary_copies
                .get(&val)
                .is_none_or(|&(kind, _)| kind == Barycentric::PerspectiveCenter)
        }
        Operand::Scalar { code, dwords: 1 } => {
            !is_exec_reg(Reg::S(code)) && code != crate::ir::M0 && inst.read(Reg::S(code)).is_some()
        }
        _ => crate::spirv::inline_bits(op).is_some(),
    }
}

fn exp_var_key(stage: Stage, target: u8, off: usize) -> Result<VarKey, ShaderError> {
    match (stage, target) {
        (Stage::Vertex, 12) => Ok(VarKey::Builtin(0)),
        (Stage::Vertex, 32..=63) => Ok(VarKey::OutLoc(target - 32)),
        (Stage::Vertex, _) => err(off, "vertex export target"),
        (Stage::Fragment, 0..=7) => Ok(VarKey::OutLoc(target)),
        (Stage::Fragment, 8) => Ok(VarKey::Builtin(22)),
        _ => err(off, "fragment export target"),
    }
}

fn parse_exp(inst: &Inst) -> Result<(u8, [Option<Operand>; 4], bool, bool), ShaderError> {
    let Fields::Exp {
        target,
        src,
        compr,
        done,
        ..
    } = inst.fields
    else {
        return err(inst.machine.offset, inst.name());
    };
    Ok((target, src, compr, done))
}

impl GraphicsPlan {
    fn ensure(&mut self, key: VarKey, kind: u8) {
        self.vars.entry(key).or_insert(GfxVar {
            id: 0,
            kind,
            decs: &[],
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        program: &Program,
        io: &Io,
        stage: Stage,
        wqm: &WqmState,
        all_active: &HashSet<Value>,
        hi_all_active: &HashSet<Value>,
        uses_exec: bool,
        entry_preheader: bool,
        _live: &HashSet<Value>,
        half_live: &crate::spirv::half_live::HalfLive,
        widths: &ParamWidths,
        color_output_kinds: [crate::ColorOutputKind; 8],
    ) -> Result<Self, ShaderError> {
        widths.validate_half_masks()?;
        let mut p = Self {
            widths: widths.clone(),
            color_output_kinds,
            ..Self::default()
        };
        let (is_vs, is_fs) = (stage == Stage::Vertex, stage == Stage::Fragment);
        let is_mesh = stage == Stage::Mesh;
        let (vs_e, fs_e) = (
            "vertex input in non-vertex stage",
            "fragment input in non-fragment stage",
        );
        for &(val, input) in &io.inputs {
            match input {
                Input::ThreadIdInGroup(_) | Input::GroupId(_) | Input::GroupInfo => continue,
                Input::VertexId | Input::InstanceId => {
                    need(is_vs, 0, vs_e)?;
                    let k = VarKey::Builtin(if input == Input::VertexId { 42 } else { 43 });
                    p.ensure(k, 0);
                    p.scalar_loads.push((k, val));
                }
                Input::Attribute { row, channel } => {
                    need(is_vs, 0, vs_e)?;
                    need(channel < 4, 0, "vertex attribute channel")?;
                    p.ensure(VarKey::InLoc(row), 2);
                    p.v4_loads.push((VarKey::InLoc(row), val, channel));
                }
                Input::Position(ch) => {
                    need(is_fs, 0, fs_e)?;
                    need(ch < 4, 0, "frag coord channel")?;
                    p.ensure(VarKey::Builtin(15), 2);
                    p.v4_loads.push((VarKey::Builtin(15), val, ch));
                }
                Input::FrontFace => {
                    need(is_fs, 0, fs_e)?;
                    p.ensure(VarKey::Builtin(17), 1);
                    p.scalar_loads.push((VarKey::Builtin(17), val));
                }
                Input::Barycentric { kind, index } => {
                    need(is_fs, 0, fs_e)?;
                    bary_decs(kind, 0)?;
                    need(index < 2, 0, "barycentric index")?;
                    p.barycentrics.insert(val, (kind, index));
                    continue;
                }
                // RFC 0014: the mesh stage defines these two itself
                // (`emit_mesh_inputs`).
                Input::MeshGroup | Input::MergedWaveInfo => {
                    need(is_mesh, 0, "mesh input in non-mesh stage")?;
                }
                _ => return err(0, "unsupported input"),
            }
            p.defined_vgprs.insert(val);
        }
        need(
            is_fs || io.interps.is_empty(),
            0,
            "interp in non-fragment stage",
        )?;
        need(
            !io.interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            0,
            "weighted interpolation",
        )?;
        if is_vs && let Some(pos) = p.widths.position_outputs() {
            pos.validate(false)?;
        }

        let raw_bary = p.widths.raw_barycentrics();
        let bary_copies = propagate_bary_copies(
            program,
            entry_preheader,
            uses_exec,
            all_active,
            hi_all_active,
            &p.barycentrics,
        );
        let mut per_vertex_locs: BTreeSet<u8> = BTreeSet::new();
        let mut uses_f16_interp = false;
        for inst in program.blocks.iter().flat_map(|b| &b.insts) {
            let (name, off) = (inst.name(), inst.machine.offset);
            if name.starts_with("v_interp_") {
                need(is_fs, off, "interp in non-fragment stage")?;
                need(
                    matches!(
                        name,
                        "v_interp_p1_f32"
                            | "v_interp_p2_f32"
                            | "v_interp_mov_f32"
                            | "v_interp_p1ll_f16"
                            | "v_interp_p1lv_f16"
                            | "v_interp_p2_f16"
                    ),
                    off,
                    "interp f16",
                )?;
            }
            if name == "v_interp_p1_f32" {
                let (dst_reg, src, attr, chan) = parse_vintrp(inst)?;
                let (loc, _) = interp_f32_loc(&p.widths, &mut p.loc_owner, attr, chan, false, off)?;
                match read_bary(inst, src, 0, &bary_copies, "interp p1 barycentric") {
                    Ok(kind) => {
                        let exec = inst.read(Reg::S(crate::ir::EXEC));
                        p.p1_halves.insert(
                            req(inst.write(Reg::V(dst_reg)), off, name)?,
                            InterpHalf {
                                kind,
                                attr,
                                chan,
                                word: None,
                                exec,
                            },
                        );
                    }
                    Err(e) => {
                        if !can_promote_custom_bary(
                            program,
                            raw_bary,
                            inst,
                            src,
                            &p.defined_vgprs,
                            &p.barycentrics,
                            &bary_copies,
                        ) {
                            return Err(e);
                        }
                        per_vertex_locs.insert(loc);
                    }
                }
            }
            if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                let f = parse_interp_f16_with(inst, raw_bary)?;
                let (loc, _) = interp_f16_loc(&p.widths, &mut p.loc_owner, &f, off)?;
                match read_bary(inst, &f.ij, 0, &bary_copies, "interp p1 barycentric") {
                    Ok(kind) => {
                        if name == "v_interp_p1lv_f16" {
                            need(kind == Barycentric::PerspectiveCenter, off, "interp p1lv")?;
                            per_vertex_locs.insert(loc);
                            p.uses_p1lv = true;
                        } else {
                            let exec = inst.read(Reg::S(crate::ir::EXEC));
                            p.p1_halves.insert(
                                req(inst.write(Reg::V(f.dst)), off, name)?,
                                InterpHalf {
                                    kind,
                                    attr: f.attr,
                                    chan: f.chan,
                                    word: Some(f.word),
                                    exec,
                                },
                            );
                        }
                    }
                    Err(e) => {
                        if !can_promote_custom_bary(
                            program,
                            raw_bary,
                            inst,
                            &f.ij,
                            &p.defined_vgprs,
                            &p.barycentrics,
                            &bary_copies,
                        ) {
                            return Err(e);
                        }
                        per_vertex_locs.insert(loc);
                        if name == "v_interp_p1lv_f16" {
                            p.uses_p1lv = true;
                        }
                    }
                }
            }
            if name == "v_interp_p2_f16" {
                let f = parse_interp_f16_with(inst, raw_bary)?;
                interp_f16_loc(&p.widths, &mut p.loc_owner, &f, off)?;
            }
            uses_f16_interp |= name.ends_with("_f16") && name.starts_with("v_interp_");
        }
        if uses_f16_interp {
            check_half_modes(program)?;
            p.uses_f16_interp = true;
        }
        while {
            let mut ch = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                // Block 0's synthetic entry edge is never a `p1` placeholder.
                if entry_preheader && bi == 0 {
                    continue;
                }
                for phi in &block.phis {
                    if p.p1_halves.contains_key(&phi.value) || phi.args.is_empty() {
                        continue;
                    }
                    let mut common = None;
                    if phi.args.iter().filter(|&&a| a != phi.value).all(|a| {
                        match (common, p.p1_halves.get(a).copied()) {
                            (None, Some(h)) => {
                                common = Some(h);
                                true
                            }
                            (Some(prev), Some(h)) => prev == h,
                            _ => false,
                        }
                    }) && let Some(h) = common
                    {
                        ch |= p.p1_halves.insert(phi.value, h).is_none();
                    }
                }
                for inst in &block.insts {
                    let cur_exec = inst.read(Reg::S(crate::ir::EXEC));
                    let Some(v) = valu_plain_no_mods(inst) else {
                        continue;
                    };
                    let Some(Operand::Vector {
                        reg: dst_reg,
                        dwords: 1,
                    }) = v.dst
                    else {
                        continue;
                    };
                    let Some(dst_val) = inst.write(Reg::V(dst_reg)) else {
                        continue;
                    };
                    if p.p1_halves.contains_key(&dst_val) {
                        continue;
                    }
                    let src_half = match inst.name() {
                        "v_mov_b32" => v
                            .src
                            .first()
                            .and_then(|s| match *s {
                                Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                                _ => None,
                            })
                            .and_then(|val| p.p1_halves.get(&val).copied()),
                        "v_cndmask_b32" => {
                            let s0 = v.src.first().and_then(|s| match *s {
                                Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                                _ => None,
                            });
                            let s1 = v.src.get(1).and_then(|s| match *s {
                                Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                                _ => None,
                            });
                            match (
                                s0.and_then(|val| p.p1_halves.get(&val).copied()),
                                s1.and_then(|val| p.p1_halves.get(&val).copied()),
                            ) {
                                (Some(h0), Some(h1)) if h0 == h1 => Some(h0),
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some(h) = src_half
                        && let Some(next_h) =
                            propagate_copy_interp_half(uses_exec, wqm, all_active, h, cur_exec)
                    {
                        ch |= p.p1_halves.insert(dst_val, next_h).is_none();
                    }
                }
            }
            ch
        } {}

        let (mut p1_tainted, mut p1_inactive_tainted, mut p1_origins) = propagate_p1_taint(
            program,
            uses_exec,
            all_active,
            hi_all_active,
            &p.p1_halves,
            &p.widths,
        );
        for inst in program.blocks.iter().flat_map(|b| &b.insts) {
            let (off, name) = (inst.machine.offset, inst.name());
            if name == "v_interp_p2_f16" {
                // The pair is found by the p2's source 2 (section 9.2).
                let f = parse_interp_f16_with(inst, raw_bary)?;
                let jk = match read_bary(inst, &f.ij, 1, &bary_copies, "interp p2 barycentric") {
                    Ok(kind) => Some(kind),
                    Err(e) => {
                        if !can_promote_custom_bary(
                            program,
                            raw_bary,
                            inst,
                            &f.ij,
                            &p.defined_vgprs,
                            &p.barycentrics,
                            &bary_copies,
                        ) {
                            return Err(e);
                        }
                        None
                    }
                };
                // Channels 2 and 3 of a split row read its secondary
                // `Location` (#363, #437).
                let (loc, _) = interp_f16_loc(&p.widths, &mut p.loc_owner, &f, off)?;
                let p1_reg = req(f.p1, off, "unpaired interp p2")?;
                let p1_val = inst.read(Reg::V(p1_reg));
                match p1_val.and_then(|v| p.p1_halves.get(&v).copied()) {
                    Some(h) if h.word.is_some() => {
                        if let Some(jk) = jk {
                            need(h.kind == jk, off, "interp barycentric mismatch")?;
                            let same = (h.attr, h.chan, h.word) == (f.attr, f.chan, Some(f.word));
                            need(same, off, "interp attribute mismatch")?;
                            let same_exec = interp_exec_compatible(
                                uses_exec,
                                wqm,
                                all_active,
                                h.exec,
                                inst.read(Reg::S(crate::ir::EXEC)),
                                f.dst != p1_reg,
                            );
                            if !same_exec {
                                if raw_bary && jk == Barycentric::PerspectiveCenter {
                                    per_vertex_locs.insert(loc);
                                } else {
                                    return err(off, "interp pair exec mismatch");
                                }
                            }
                        } else {
                            need(
                                h.kind == Barycentric::PerspectiveCenter,
                                off,
                                "conflicting interpolation mode",
                            )?;
                            per_vertex_locs.insert(loc);
                            per_vertex_locs.insert(h.loc(&p.widths));
                        }
                    }
                    Some(h) => {
                        if raw_bary
                            && jk.is_none_or(|k| k == Barycentric::PerspectiveCenter)
                            && h.kind == Barycentric::PerspectiveCenter
                        {
                            per_vertex_locs.insert(loc);
                            per_vertex_locs.insert(h.loc(&p.widths));
                        } else {
                            return err(off, "unpaired interp p2");
                        }
                    }
                    None => {
                        let v = req(p1_val, off, "unpaired interp p2")?;
                        need(
                            !is_undefined_vgpr_input(
                                program,
                                &p.defined_vgprs,
                                &p.barycentrics,
                                Reg::V(p1_reg),
                                v,
                            ),
                            off,
                            "unpaired interp p2",
                        )?;
                        let origins_ok = p1_origins
                            .get(&v)
                            .is_none_or(|origins| origins.values().all(|&ok| ok));
                        if raw_bary
                            && jk.is_none_or(|k| k == Barycentric::PerspectiveCenter)
                            && origins_ok
                        {
                            per_vertex_locs.insert(loc);
                        } else {
                            return err(off, "unpaired interp p2");
                        }
                    }
                }
            } else if matches!(name, "v_interp_p2_f32" | "v_interp_mov_f32") {
                let (dst_reg, src, attr, chan) = parse_vintrp(inst)?;
                let (loc, _) = interp_f32_loc(
                    &p.widths,
                    &mut p.loc_owner,
                    attr,
                    chan,
                    name == "v_interp_mov_f32",
                    off,
                )?;
                if name == "v_interp_mov_f32" {
                    need(*src == Operand::Const(2), off, "interp mov vertex")?;
                    p.uses_half_mov |= (p.widths.half_mask(attr) >> chan) & 1 != 0;
                } else {
                    let jk = match read_bary(inst, src, 1, &bary_copies, "interp p2 barycentric") {
                        Ok(kind) => Some(kind),
                        Err(e) => {
                            if !can_promote_custom_bary(
                                program,
                                raw_bary,
                                inst,
                                src,
                                &p.defined_vgprs,
                                &p.barycentrics,
                                &bary_copies,
                            ) {
                                return Err(e);
                            }
                            None
                        }
                    };
                    let old = req(inst.read(Reg::V(dst_reg)), off, "unpaired interp p2")?;
                    match p.p1_halves.get(&old).copied() {
                        Some(h) if h.word.is_none() => {
                            if let Some(jk) = jk {
                                need(h.kind == jk, off, "interp barycentric mismatch")?;
                                let same = (h.attr, h.chan) == (attr, chan);
                                need(same, off, "interp attribute mismatch")?;
                                let same_exec = interp_exec_compatible(
                                    uses_exec,
                                    wqm,
                                    all_active,
                                    h.exec,
                                    inst.read(Reg::S(crate::ir::EXEC)),
                                    false,
                                );
                                if !same_exec {
                                    if raw_bary && jk == Barycentric::PerspectiveCenter {
                                        per_vertex_locs.insert(loc);
                                    } else {
                                        return err(off, "interp pair exec mismatch");
                                    }
                                }
                            } else {
                                need(
                                    h.kind == Barycentric::PerspectiveCenter,
                                    off,
                                    "conflicting interpolation mode",
                                )?;
                                per_vertex_locs.insert(loc);
                                per_vertex_locs.insert(h.loc(&p.widths));
                            }
                        }
                        Some(h) => {
                            if raw_bary
                                && jk.is_none_or(|k| k == Barycentric::PerspectiveCenter)
                                && h.kind == Barycentric::PerspectiveCenter
                            {
                                per_vertex_locs.insert(loc);
                                per_vertex_locs.insert(h.loc(&p.widths));
                            } else {
                                return err(off, "unpaired interp p2");
                            }
                        }
                        None => {
                            need(
                                !is_undefined_vgpr_input(
                                    program,
                                    &p.defined_vgprs,
                                    &p.barycentrics,
                                    Reg::V(dst_reg),
                                    old,
                                ),
                                off,
                                "unpaired interp p2",
                            )?;
                            let origins_ok = p1_origins
                                .get(&old)
                                .is_none_or(|origins| origins.values().all(|&ok| ok));
                            if raw_bary
                                && jk.is_none_or(|k| k == Barycentric::PerspectiveCenter)
                                && origins_ok
                            {
                                per_vertex_locs.insert(loc);
                            } else {
                                return err(off, "unpaired interp p2");
                            }
                        }
                    }
                }
            } else if name == "exp" && !is_mesh {
                p.record_exp(inst, stage, wqm, uses_exec)?;
            }
            if !p1_tainted.is_empty() {
                check_p1_reads_inst(
                    program,
                    inst,
                    &p.p1_halves,
                    &p1_tainted,
                    &p1_inactive_tainted,
                    &p1_origins,
                    uses_exec,
                    all_active,
                    raw_bary,
                    Some(&mut per_vertex_locs),
                )?;
            }
        }

        let mut promoted_bary_vals: HashSet<Value> = HashSet::new();
        if !per_vertex_locs.is_empty() {
            p.p1_halves
                .retain(|_, h| !per_vertex_locs.contains(&h.loc(&p.widths)));
            (p1_tainted, p1_inactive_tainted, p1_origins) = propagate_p1_taint(
                program,
                uses_exec,
                all_active,
                hi_all_active,
                &p.p1_halves,
                &p.widths,
            );
            check_p1_reads(
                program,
                &p.p1_halves,
                &p1_tainted,
                &p1_inactive_tainted,
                &p1_origins,
                uses_exec,
                all_active,
                false,
                None,
            )?;
            for (bi, block) in program.blocks.iter().enumerate() {
                for (ii, inst) in block.insts.iter().enumerate() {
                    let (off, name) = (inst.machine.offset, inst.name());
                    match name {
                        "v_interp_p1_f32" | "v_interp_p2_f32" => {
                            let (dst_reg, src, attr, chan) = parse_vintrp(inst)?;
                            let (loc, _) = p.widths.channel_loc_comp(attr, chan);
                            if !per_vertex_locs.contains(&loc) {
                                continue;
                            }
                            p.per_vertex_sites.insert((bi, ii));
                            let idx = u8::from(name == "v_interp_p2_f32");
                            match read_bary(
                                inst,
                                src,
                                idx,
                                &bary_copies,
                                if idx == 0 {
                                    "interp p1 barycentric"
                                } else {
                                    "interp p2 barycentric"
                                },
                            ) {
                                Ok(kind) => {
                                    need(
                                        kind == Barycentric::PerspectiveCenter,
                                        off,
                                        "conflicting interpolation mode",
                                    )?;
                                }
                                Err(e) => {
                                    if let Operand::Vector { reg, dwords: 1 } = *src
                                        && let Some(val) = inst.read(Reg::V(reg))
                                        && let Some(&(kind, _)) = bary_copies.get(&val)
                                        && kind != Barycentric::PerspectiveCenter
                                    {
                                        return err(off, "conflicting interpolation mode");
                                    }
                                    if !can_promote_custom_bary(
                                        program,
                                        raw_bary,
                                        inst,
                                        src,
                                        &p.defined_vgprs,
                                        &p.barycentrics,
                                        &bary_copies,
                                    ) {
                                        return Err(e);
                                    }
                                }
                            }
                            if let Some(bits) = crate::spirv::inline_bits(src) {
                                p.extra_f32_consts.push(bits);
                            }
                            if let Operand::Vector { reg, .. } = *src
                                && let Some(val) = inst.read(Reg::V(reg))
                                && matches!(
                                    bary_copies.get(&val),
                                    Some((Barycentric::PerspectiveCenter, _))
                                )
                            {
                                promoted_bary_vals.insert(val);
                            }
                            if name == "v_interp_p2_f32"
                                && let Some(old) = inst.read(Reg::V(dst_reg))
                            {
                                p.per_vertex_live.push(old);
                                if matches!(
                                    bary_copies.get(&old),
                                    Some((Barycentric::PerspectiveCenter, _))
                                ) {
                                    promoted_bary_vals.insert(old);
                                }
                            }
                        }
                        "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16" => {
                            let f = parse_interp_f16_with(inst, raw_bary)?;
                            let (loc, _) = p.widths.channel_loc_comp(f.attr, f.chan);
                            if !per_vertex_locs.contains(&loc) {
                                continue;
                            }
                            p.per_vertex_sites.insert((bi, ii));
                            let idx = u8::from(name == "v_interp_p2_f16");
                            match read_bary(
                                inst,
                                &f.ij,
                                idx,
                                &bary_copies,
                                if idx == 0 {
                                    "interp p1 barycentric"
                                } else {
                                    "interp p2 barycentric"
                                },
                            ) {
                                Ok(kind) => {
                                    need(
                                        kind == Barycentric::PerspectiveCenter,
                                        off,
                                        "conflicting interpolation mode",
                                    )?;
                                }
                                Err(e) => {
                                    if let Operand::Vector { reg, dwords: 1 } = f.ij
                                        && let Some(val) = inst.read(Reg::V(reg))
                                        && let Some(&(kind, _)) = bary_copies.get(&val)
                                        && kind != Barycentric::PerspectiveCenter
                                    {
                                        return err(off, "conflicting interpolation mode");
                                    }
                                    if !can_promote_custom_bary(
                                        program,
                                        raw_bary,
                                        inst,
                                        &f.ij,
                                        &p.defined_vgprs,
                                        &p.barycentrics,
                                        &bary_copies,
                                    ) {
                                        return Err(e);
                                    }
                                }
                            }
                            if let Some(bits) = crate::spirv::inline_bits(&f.ij) {
                                p.extra_f32_consts.push(bits);
                            }
                            if let Operand::Vector { reg, .. } = f.ij
                                && let Some(val) = inst.read(Reg::V(reg))
                                && matches!(
                                    bary_copies.get(&val),
                                    Some((Barycentric::PerspectiveCenter, _))
                                )
                            {
                                promoted_bary_vals.insert(val);
                            }
                            if let Some(src2) = f.src2 {
                                if let Operand::Vector { reg, .. } = src2
                                    && let Some(sv) = inst.read(Reg::V(reg))
                                    && matches!(
                                        bary_copies.get(&sv),
                                        Some((Barycentric::PerspectiveCenter, _))
                                    )
                                {
                                    promoted_bary_vals.insert(sv);
                                }
                                if let Some(half) = crate::spirv::half::half_constant(&src2) {
                                    p.extra_u32_consts.push(half);
                                }
                                if let Operand::Literal(bits) = src2 {
                                    p.extra_u32_consts.push(bits >> 16);
                                }
                                if let Some(bits) = crate::spirv::inline_bits(&src2) {
                                    p.extra_u32_consts.push(bits);
                                }
                            }
                            if name == "v_interp_p2_f16" {
                                if let Some(p1_reg) = f.p1
                                    && let Some(pv) = inst.read(Reg::V(p1_reg))
                                    && matches!(
                                        bary_copies.get(&pv),
                                        Some((Barycentric::PerspectiveCenter, _))
                                    )
                                {
                                    promoted_bary_vals.insert(pv);
                                }
                                if let Some(ov) = inst.read(Reg::V(f.dst))
                                    && matches!(
                                        bary_copies.get(&ov),
                                        Some((Barycentric::PerspectiveCenter, _))
                                    )
                                {
                                    promoted_bary_vals.insert(ov);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            p.uses_per_vertex = true;
            p.per_vertex_locs = per_vertex_locs.clone();
            p.bary_center_vals = p
                .barycentrics
                .iter()
                .filter_map(|(&v, &(k, _))| (k == Barycentric::PerspectiveCenter).then_some(v))
                .collect();
            p.extra_u32_consts.extend([0, 1, 2, 3]);
            if p.uses_p1lv {
                p.extra_u32_consts.extend(MIX_U32S);
                p.extra_u32_consts.push(16);
                p.extra_f32_consts.push(MIX_SUBNORMAL_SCALE);
            }
            for &loc in &per_vertex_locs {
                p.vars.insert(
                    VarKey::InLoc(loc),
                    GfxVar {
                        id: 0,
                        kind: 6,
                        decs: &[],
                    },
                );
            }
        }
        let _ = (p1_tainted, p1_inactive_tainted, p1_origins);

        let bary_seeds: Vec<Value> = if raw_bary {
            p.barycentrics
                .iter()
                .filter(|(_, (kind, _))| *kind != Barycentric::PerspectiveCenter)
                .map(|(&val, _)| val)
                .collect()
        } else {
            p.barycentrics.keys().copied().collect()
        };
        let bary_tainted = propagate_bary_taint(
            program,
            entry_preheader,
            uses_exec,
            all_active,
            hi_all_active,
            &p.p1_halves,
            &p.defined_vgprs,
            &bary_copies,
            half_live,
            bary_seeds,
        );
        if raw_bary {
            for &(val, input) in &io.inputs {
                let Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                } = input
                else {
                    continue;
                };
                let tainted = propagate_bary_taint(
                    program,
                    entry_preheader,
                    uses_exec,
                    all_active,
                    hi_all_active,
                    &p.p1_halves,
                    &p.defined_vgprs,
                    &bary_copies,
                    half_live,
                    [val],
                );
                if raw_bary_is_read(
                    program,
                    &tainted,
                    &p.p1_halves,
                    &p.per_vertex_sites,
                    &bary_copies,
                    half_live,
                ) || promoted_bary_vals.contains(&val)
                {
                    p.defined_vgprs.insert(val);
                    p.bary_loads.push((val, index));
                    p.ensure(VarKey::Builtin(5286), 5);
                }
            }
        }
        if bary_copies.len() > p.barycentrics.len() {
            let loaded_bary: HashSet<Value> = p.bary_loads.iter().map(|&(v, _)| v).collect();
            let mut add_copy_root = |val: Value| {
                if p.barycentrics.contains_key(&val) && !loaded_bary.contains(&val) {
                    p.bary_copy_inputs.insert(val);
                }
            };
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if !bary_copies.contains_key(&phi.value) {
                        continue;
                    }
                    if entry_preheader
                        && bi == 0
                        && let Some(&(_, arg)) = program.inputs.iter().find(|(r, _)| *r == phi.reg)
                    {
                        add_copy_root(arg);
                    }
                    for &arg in &phi.args {
                        add_copy_root(arg);
                    }
                }
                for inst in &block.insts {
                    if is_bary_copy_inst(inst, &bary_copies) {
                        for &(_, val) in &inst.reads {
                            add_copy_root(val);
                        }
                    }
                }
            }
        }
        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let (off, name) = (inst.machine.offset, inst.name());
                if matches!(
                    name,
                    "v_interp_p2_f32" | "v_interp_mov_f32" | "v_interp_p2_f16"
                ) {
                    let (loc, ij_op) = if name == "v_interp_p2_f16" {
                        let f = parse_interp_f16_with(inst, raw_bary)?;
                        let (loc, _) = interp_f16_loc(&p.widths, &mut p.loc_owner, &f, off)?;
                        (loc, Some(f.ij))
                    } else {
                        let (_, src, attr, chan) = parse_vintrp(inst)?;
                        let (loc, _) = p.widths.channel_loc_comp(attr, chan);
                        (loc, (name != "v_interp_mov_f32").then_some(*src))
                    };
                    if !per_vertex_locs.contains(&loc) {
                        let decs = match ij_op {
                            None => &[14u32][..],
                            Some(op) => {
                                let jk =
                                    read_bary(inst, &op, 1, &bary_copies, "interp p2 barycentric")?;
                                bary_decs(jk, off)?
                            }
                        };
                        p.uses_sample_rate |= decs.contains(&17);
                        let g = GfxVar {
                            id: 0,
                            kind: 2,
                            decs,
                        };
                        let v = p.vars.entry(VarKey::InLoc(loc)).or_insert(g);
                        need(v.decs == decs, off, "conflicting interpolation mode")?;
                    }
                }
                if !bary_tainted.is_empty()
                    && inst.reads.iter().any(|(_, val)| bary_tainted.contains(val))
                {
                    let op_reads = crate::ir::operand_reads(program, inst);
                    let accum_dst = matches!(name, "v_fmac_f32" | "v_mac_f32");
                    let is_pv = p.per_vertex_sites.contains(&(bi, ii));
                    for &(reg, val) in &inst.reads {
                        if !bary_tainted.contains(&val) {
                            continue;
                        }
                        let interp_bary = !is_pv
                            && ((matches!(name, "v_interp_p1_f32" | "v_interp_p2_f32")
                                && matches!(&inst.fields, Fields::Vintrp { src: Operand::Vector { reg: s, .. }, .. } if reg == Reg::V(*s)))
                                || (matches!(name, "v_interp_p1ll_f16" | "v_interp_p2_f16")
                                    && matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.get(1), Some(Operand::Vector { reg: s, .. }) if reg == Reg::V(*s)))));
                        let interp_p2_half = (name == "v_interp_p2_f32"
                            && matches!(&inst.fields, Fields::Vintrp { dst: Operand::Vector { reg: d, .. }, .. } if reg == Reg::V(*d))
                            && p.p1_halves.contains_key(&val))
                            || (name == "v_interp_p2_f16"
                                && reads_p1_operand(inst, reg)
                                && p.p1_halves.contains_key(&val));
                        let transparent_bary_copy = is_bary_copy_inst(inst, &bary_copies)
                            && (op_reads.contains(&reg)
                                || (matches!(reg, Reg::V(_))
                                    && bary_copies.contains_key(&val)
                                    && inst.writes.iter().any(|&(w, dst_val)| {
                                        w == reg
                                            && bary_copies.get(&dst_val) == bary_copies.get(&val)
                                    })));
                        let old_dst_only = !op_reads.contains(&reg)
                            && !(accum_dst && inst.writes.iter().any(|&(w, _)| w == reg));
                        need(
                            interp_bary || interp_p2_half || transparent_bary_copy || old_dst_only,
                            off,
                            "raw barycentric read",
                        )?;
                    }
                }
            }
        }
        p.bary_tainted = bary_tainted;
        // #363: a split declaration the vertex program never writes (no
        // plain export of dwords 2/3 to that row) would leave the pixel
        // side's second row without an output, so declaration and program
        // must agree. The mesh stage checks the same in its plan.
        if stage == Stage::Vertex {
            for row in p.widths.splits() {
                need(p.split_written.contains(&row), 0, "split half row")?;
            }
            if let Some(&pos) = p.widths.position_outputs() {
                let used_slots = [
                    p.pos_slot_writes[0].0 > 0,
                    p.pos_slot_writes[1].0 > 0,
                    p.pos_slot_writes[2].0 > 0,
                ];
                let summary = pos.active_summary(used_slots);
                p.clip_distance_len = summary.clip_distance_len;
                p.cull_distance_len = summary.cull_distance_len;
                p.uses_layer = summary.uses_layer;
                p.uses_viewport_index = summary.uses_viewport_index;
                p.uses_i32_output = summary.uses_layer || summary.uses_viewport_index;
                p.uses_packed_layer = summary.uses_packed_layer;
                p.uses_packed_viewport = summary.uses_packed_viewport;
                if summary.uses_point_size {
                    p.ensure(VarKey::Builtin(1), 4);
                }
                if summary.uses_layer {
                    p.ensure(VarKey::Builtin(9), 7);
                }
                if summary.uses_viewport_index {
                    p.ensure(VarKey::Builtin(10), 7);
                }
                if summary.clip_distance_len > 0 {
                    p.ensure(VarKey::Builtin(3), 8);
                }
                if summary.cull_distance_len > 0 {
                    p.ensure(VarKey::Builtin(4), 9);
                }
                p.has_pos_aux_entry_init = pos.needs_entry_init(p.pos_slot_writes, summary);
            }
        }
        Ok(p)
    }

    fn pos_slot_multi_partial(&self, slot_idx: usize) -> bool {
        let (n, partial) = self.pos_slot_writes[slot_idx];
        n > 1 && partial
    }

    pub(super) fn pos_output_u32_consts(&self) -> Vec<u32> {
        let mut consts = Vec::new();
        if self.clip_distance_len > 0 {
            consts.extend(0..=self.clip_distance_len);
        }
        if self.cull_distance_len > 0 {
            consts.extend(0..=self.cull_distance_len);
        }
        if self.uses_packed_layer {
            consts.push(0x7FF);
        }
        if self.uses_packed_viewport {
            consts.extend([16, 0xF]);
        }
        consts
    }

    fn record_out_loc_write(&mut self, loc: u8, comp_mask: u8) {
        let entry = self.out_loc_writes.entry(loc).or_insert((0, false));
        entry.0 += 1;
        entry.1 |= comp_mask != 0xF;
        if entry.0 > 1 && entry.1 {
            self.has_partial_multi_out_loc = true;
        }
    }

    fn multi_partial(&self, loc: u8) -> bool {
        self.out_loc_writes
            .get(&loc)
            .is_some_and(|&(n, partial)| n > 1 && partial)
    }

    fn record_exp(
        &mut self,
        inst: &Inst,
        stage: Stage,
        wqm: &WqmState,
        uses_exec: bool,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let (target, src, compr, done) = parse_exp(inst)?;
        need(stage != Stage::Compute, off, "exp in compute stage")?;
        let ex = inst.read(Reg::S(crate::ir::EXEC));
        let narrow = uses_exec && ex.is_some_and(|v| !wqm.all_active.contains(&v));
        if stage == Stage::Fragment && done && narrow {
            self.uses_demote = true;
            self.demote_helper.get_or_insert(0);
        }
        if stage == Stage::Fragment && target == 9 {
            return Ok(());
        }
        if stage == Stage::Vertex
            && (13..=15).contains(&target)
            && self
                .widths
                .position_outputs()
                .and_then(|pos| pos.slot(target - 12))
                .is_some()
        {
            need(!compr, off, "compressed export")?;
            let comp_mask = (0..4).fold(0u8, |m, c| m | (u8::from(src[c].is_some()) << c));
            let entry = &mut self.pos_slot_writes[usize::from(target - 13)];
            entry.0 += 1;
            entry.1 |= comp_mask != 0xF;
            return Ok(());
        }
        if stage == Stage::Vertex && (32..=63).contains(&target) {
            let row = target - 32;
            let plan = plan_param_export(
                &self.widths,
                &mut self.loc_owner,
                &mut self.split_written,
                row,
                &src,
                compr,
                "16-bit export on a 32-bit row",
                off,
            )?;
            self.uses_half_export |= plan.uses_half;
            self.ensure(VarKey::OutLoc(plan.loc0), 3);
            if plan.write_slot0 {
                self.record_out_loc_write(plan.loc0, plan.en0);
            }
            if let Some(loc1) = plan.loc1 {
                self.ensure(VarKey::OutLoc(loc1), 3);
                self.record_out_loc_write(loc1, plan.en1);
            }
            return Ok(());
        }
        let key = exp_var_key(stage, target, off)?;
        let depth = stage == Stage::Fragment && target == 8;
        if compr && (stage != Stage::Fragment || depth) {
            return err(
                off,
                if depth {
                    "compressed depth export"
                } else {
                    "compressed export"
                },
            );
        }
        if depth {
            let hi_none = src[1..].iter().all(Option::is_none);
            need(hi_none, off, "stencil/coverage export")?;
            need(src[0].is_some(), off, "empty depth export")?;
            self.depth_out.get_or_insert(0);
            self.ensure(key, 4);
        } else if stage == Stage::Fragment && target < 8 {
            let out_kind = self.color_output_kinds[usize::from(target)];
            match out_kind {
                crate::ColorOutputKind::Float => {
                    self.uses_unpack_half |= compr && src.iter().any(Option::is_some);
                    self.ensure(key, 3);
                }
                crate::ColorOutputKind::Uint => {
                    self.uses_uvec4_output = true;
                    if compr && src.iter().any(Option::is_some) {
                        self.extra_u32_consts.push(0xFFFF);
                        self.extra_u32_consts.push(16);
                    }
                    self.ensure(key, 10);
                }
                crate::ColorOutputKind::Sint => {
                    self.uses_uvec4_output = true;
                    self.uses_ivec4_output = true;
                    self.uses_i32_output = true;
                    if compr && src.iter().any(Option::is_some) {
                        self.extra_u32_consts.push(16);
                    }
                    self.ensure(key, 11);
                }
            }
        } else {
            if stage == Stage::Fragment {
                self.uses_unpack_half |= compr && src.iter().any(Option::is_some);
            }
            self.ensure(key, 3);
        }
        Ok(())
    }

    pub(super) fn reserve_ids(&mut self, w: &mut Writer) {
        for v in self.vars.values_mut() {
            v.id = w.id();
        }
        self.depth_out = self.vars.get(&VarKey::Builtin(22)).map(|v| v.id);
        if let Some(id) = &mut self.demote_helper {
            *id = w.id();
        }
        if self.has_partial_multi_out_loc
            || self.clip_distance_len > 0
            || self.cull_distance_len > 0
        {
            self.out_f32_ptr = Some(w.id());
        }
        if self.uses_per_vertex {
            self.in_f32_ptr = Some(w.id());
        }
    }

    pub(super) fn decorate(&self, w: &mut Writer) {
        for (&key, v) in &self.vars {
            match key {
                VarKey::Builtin(bi) => w.op(OP_DECORATE, &[v.id, 11, bi]),
                VarKey::InLoc(l) | VarKey::OutLoc(l) => {
                    w.op(OP_DECORATE, &[v.id, 30, u32::from(l)])
                }
            }
            if v.kind == 6 {
                w.op(OP_DECORATE, &[v.id, DECORATION_PER_VERTEX_KHR]);
            }
            for &dec in v.decs {
                w.op(OP_DECORATE, &[v.id, dec]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_decls(
        &self,
        w: &mut Writer,
        u32p: Option<u32>,
        v3f: Option<u32>,
        v4f: Option<u32>,
        uvec4: Option<u32>,
        ivec4: Option<u32>,
        f32_ty: u32,
        i32_ty: Option<u32>,
        bool_ty: u32,
        void: u32,
        three: Option<u32>,
        u32_consts: &HashMap<u32, u32>,
    ) -> Option<u32> {
        let mut ptrs = [u32p, None, None, None, None, None, None, None, None, None, None, None];
        let demote = self.demote_helper.map(|_| {
            let id = w.id();
            w.op(33, &[id, void, bool_ty]);
            id
        });
        let v3 = v3f.unwrap_or(f32_ty);
        let v4 = v4f.unwrap_or(f32_ty);
        for (k, sc, ty) in [
            (1, 1, bool_ty),
            (2, 1, v4),
            (3, 3, v4),
            (4, 3, f32_ty),
            (5, 1, v3),
        ] {
            if self.vars.values().any(|v| usize::from(v.kind) == k) {
                let id = w.id();
                w.op(32, &[id, sc, ty]);
                ptrs[k] = Some(id);
            }
        }
        if self.vars.values().any(|v| v.kind == 6) {
            let arr = w.id();
            w.op(OP_TYPE_ARRAY, &[arr, v4, three.expect("per-vertex 3")]);
            let ptr = w.id();
            w.op(32, &[ptr, 1, arr]);
            ptrs[6] = Some(ptr);
        }
        if self.vars.values().any(|v| v.kind == 7) {
            let id = w.id();
            w.op(32, &[id, 3, i32_ty.expect("i32 out")]);
            ptrs[7] = Some(id);
        }
        let mut clip_arr_ty = None;
        if self.clip_distance_len > 0 {
            let arr = w.id();
            w.op(
                OP_TYPE_ARRAY,
                &[arr, f32_ty, u32_consts[&self.clip_distance_len]],
            );
            clip_arr_ty = Some(arr);
            let ptr = w.id();
            w.op(32, &[ptr, 3, arr]);
            ptrs[8] = Some(ptr);
        }
        if self.cull_distance_len > 0 {
            let arr = if self.clip_distance_len == self.cull_distance_len
                && let Some(existing) = clip_arr_ty
            {
                existing
            } else {
                let arr = w.id();
                w.op(
                    OP_TYPE_ARRAY,
                    &[arr, f32_ty, u32_consts[&self.cull_distance_len]],
                );
                arr
            };
            let ptr = w.id();
            w.op(32, &[ptr, 3, arr]);
            ptrs[9] = Some(ptr);
        }
        if let Some(id) = self.out_f32_ptr {
            w.op(32, &[id, 3, f32_ty]);
        }
        if let Some(id) = self.in_f32_ptr {
            w.op(32, &[id, 1, f32_ty]);
        }
        if self.vars.values().any(|v| v.kind == 10) {
            let id = w.id();
            w.op(32, &[id, 3, uvec4.expect("uvec4 out")]);
            ptrs[10] = Some(id);
        }
        if self.vars.values().any(|v| v.kind == 11) {
            let id = w.id();
            w.op(32, &[id, 3, ivec4.expect("ivec4 out")]);
            ptrs[11] = Some(id);
        }
        for v in self.vars.values() {
            let sc = if matches!(v.kind, 3 | 4 | 7 | 8 | 9 | 10 | 11) {
                3
            } else {
                1
            };
            w.op(
                OP_VARIABLE,
                &[ptrs[usize::from(v.kind)].expect("gfx ptr"), v.id, sc],
            );
        }
        demote
    }
}

fn is_relative_dst_write(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32"
    )
}

fn exec_is_all_active(
    program: &Program,
    inst: &Inst,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> bool {
    crate::spirv::exec::exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
}

fn is_undefined_vgpr_input(
    program: &Program,
    defined_vgprs: &HashSet<Value>,
    barycentrics: &HashMap<Value, (Barycentric, u8)>,
    reg: Reg,
    val: Value,
) -> bool {
    program.inputs.iter().any(|&(r, v)| r == reg && v == val)
        && !defined_vgprs.contains(&val)
        && !matches!(
            barycentrics.get(&val),
            Some((Barycentric::PerspectiveCenter, _))
        )
}

#[allow(clippy::too_many_arguments)]
fn check_p1_reads(
    program: &Program,
    p1_halves: &HashMap<Value, InterpHalf>,
    p1_tainted: &HashSet<Value>,
    p1_inactive_tainted: &HashSet<Value>,
    p1_origins: &HashMap<Value, BTreeMap<u8, bool>>,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    raw_bary: bool,
    mut per_vertex_locs: Option<&mut BTreeSet<u8>>,
) -> Result<(), ShaderError> {
    if p1_tainted.is_empty() {
        return Ok(());
    }
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        check_p1_reads_inst(
            program,
            inst,
            p1_halves,
            p1_tainted,
            p1_inactive_tainted,
            p1_origins,
            uses_exec,
            all_active,
            raw_bary,
            per_vertex_locs.as_deref_mut(),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_p1_reads_inst(
    program: &Program,
    inst: &Inst,
    p1_halves: &HashMap<Value, InterpHalf>,
    p1_tainted: &HashSet<Value>,
    p1_inactive_tainted: &HashSet<Value>,
    p1_origins: &HashMap<Value, BTreeMap<u8, bool>>,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    raw_bary: bool,
    mut per_vertex_locs: Option<&mut BTreeSet<u8>>,
) -> Result<(), ShaderError> {
    let (off, name) = (inst.machine.offset, inst.name());
    if !inst.reads.iter().any(|(_, val)| p1_tainted.contains(val)) {
        return Ok(());
    }
    let op_reads = crate::ir::operand_reads(program, inst);
    let cur_exec = inst.read(Reg::S(crate::ir::EXEC));
    for &(reg, val) in &inst.reads {
        if !p1_tainted.contains(&val) {
            continue;
        }
        let direct_half = p1_halves.get(&val).copied();
        let direct_f32 = direct_half.filter(|h| h.word.is_none());
        let direct_f16 = direct_half.filter(|h| h.word.is_some());
        let paired_f32 = direct_f32.is_some()
            && name == "v_interp_p2_f32"
            && matches!(
                &inst.fields,
                Fields::Vintrp { dst: Operand::Vector { reg: d, .. }, .. }
                    if reg == Reg::V(*d)
            );
        let paired_src2 =
            direct_f16.is_some() && name == "v_interp_p2_f16" && reads_p1_operand(inst, reg);
        // RFC 0015 section 9.3: cross-pair `v_interp_p2_f16`
        // writing `vdst != src2` over a clean-inactive direct
        // f16 `p1` placeholder whose active lanes cover `EXEC`.
        let cross_pair_dst = direct_f16.is_some_and(|h_old| {
            name == "v_interp_p2_f16"
                && matches!(parse_interp_f16_with(inst, raw_bary), Ok(f) if Reg::V(f.dst) == reg)
                && !op_reads.contains(&reg)
                && !p1_inactive_tainted.contains(&val)
                && (!uses_exec
                    || h_old.exec == cur_exec
                    || h_old.exec.is_some_and(|e| all_active.contains(&e)))
        });
        let transparent_copy = direct_half.is_some()
            && matches!(name, "v_mov_b32" | "v_cndmask_b32")
            && valu_plain_no_mods(inst).is_some()
            && inst
                .writes
                .iter()
                .any(|&(w, dst_val)| matches!(w, Reg::V(_)) && p1_halves.contains_key(&dst_val))
            && op_reads.contains(&reg);
        let dead_overwrite = !op_reads.contains(&reg)
            && !matches!(reg, Reg::V(r) if reads_old_destination_reg(inst, r))
            && inst.writes.iter().any(|&(w, _)| w == reg);
        if !(paired_f32 || paired_src2 || cross_pair_dst || transparent_copy || dead_overwrite) {
            if raw_bary
                && let Some(locs) = per_vertex_locs.as_deref_mut()
                && let Some(origins) = p1_origins.get(&val)
                && !origins.is_empty()
                && origins.values().all(|&ok| ok)
            {
                locs.extend(origins.keys().copied());
            } else {
                return err(off, "unpaired interp p1");
            }
        }
    }
    Ok(())
}

/// Propagates f32 and f16 `p1` placeholder taint across mixed `Phi`s,
/// narrowed-`EXEC` / partial-DPP / relative-dst overwrites, transparent copies,
/// and `v_interp_p1*` / `v_interp_p2_*` writes, while tracking inactive-lane `p1`
/// taint on `p1_halves` values written under narrowed `EXEC` over an earlier
/// tainted value and recording origin `(loc, kind)` pairs.
#[allow(clippy::type_complexity)]
fn propagate_p1_taint(
    program: &Program,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    p1_halves: &HashMap<Value, InterpHalf>,
    widths: &ParamWidths,
) -> (
    HashSet<Value>,
    HashSet<Value>,
    HashMap<Value, BTreeMap<u8, bool>>,
) {
    let mut p1_tainted: HashSet<Value> = p1_halves.keys().copied().collect();
    let mut p1_inactive_tainted: HashSet<Value> = HashSet::new();
    let mut p1_origins: HashMap<Value, BTreeMap<u8, bool>> = HashMap::new();
    for (&val, &h) in p1_halves {
        let entry = p1_origins
            .entry(val)
            .or_default()
            .entry(h.loc(widths))
            .or_insert(true);
        *entry &= h.kind == Barycentric::PerspectiveCenter;
    }
    let merge_origins =
        |origins: &mut HashMap<Value, BTreeMap<u8, bool>>, src: Value, dst: Value| -> bool {
            let Some(src_map) = origins.get(&src).cloned() else {
                return false;
            };
            let dst_map = origins.entry(dst).or_default();
            let mut changed = false;
            for (loc, ok) in src_map {
                match dst_map.get_mut(&loc) {
                    Some(prev) => {
                        let next = *prev & ok;
                        if next != *prev {
                            *prev = next;
                            changed = true;
                        }
                    }
                    None => {
                        dst_map.insert(loc, ok);
                        changed = true;
                    }
                }
            }
            changed
        };
    if p1_tainted.is_empty() {
        return (p1_tainted, p1_inactive_tainted, p1_origins);
    }
    while {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if p1_halves.contains_key(&phi.value) {
                    if !p1_inactive_tainted.contains(&phi.value)
                        && phi
                            .args
                            .iter()
                            .any(|a| *a != phi.value && p1_inactive_tainted.contains(a))
                    {
                        changed |= p1_inactive_tainted.insert(phi.value);
                    }
                    for &a in &phi.args {
                        if a != phi.value && p1_tainted.contains(&a) {
                            changed |= merge_origins(&mut p1_origins, a, phi.value);
                        }
                    }
                } else {
                    for &a in &phi.args {
                        if a != phi.value && p1_tainted.contains(&a) {
                            changed |= p1_tainted.insert(phi.value);
                            changed |= merge_origins(&mut p1_origins, a, phi.value);
                        }
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let cur_exec = inst.read(Reg::S(crate::ir::EXEC));
                let cur_all =
                    exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active);
                match name {
                    "v_interp_p1ll_f16" | "v_interp_p1_f32" => {
                        if !cur_all {
                            for &(reg, dst_val) in &inst.writes {
                                if matches!(reg, Reg::V(_))
                                    && let Some(old) =
                                        inst.read(reg).filter(|old| p1_tainted.contains(old))
                                {
                                    changed |= p1_inactive_tainted.insert(dst_val);
                                    changed |= merge_origins(&mut p1_origins, old, dst_val);
                                }
                            }
                        }
                    }
                    "v_interp_p2_f32" => {
                        for &(reg, dst_val) in &inst.writes {
                            if matches!(reg, Reg::V(_))
                                && let Some(old) = inst
                                    .read(reg)
                                    .filter(|old| p1_inactive_tainted.contains(old))
                            {
                                changed |= p1_tainted.insert(dst_val);
                                changed |= merge_origins(&mut p1_origins, old, dst_val);
                            }
                        }
                    }
                    "v_interp_p2_f16" => {
                        for &(reg, dst_val) in &inst.writes {
                            if !matches!(reg, Reg::V(_)) {
                                continue;
                            }
                            let Some(old) = inst.read(reg) else {
                                continue;
                            };
                            if !p1_tainted.contains(&old) {
                                continue;
                            }
                            let direct_clean = p1_halves.get(&old).is_some_and(|h_old| {
                                h_old.word.is_some()
                                    && !p1_inactive_tainted.contains(&old)
                                    && (!uses_exec
                                        || h_old.exec == cur_exec
                                        || (cur_all
                                            && h_old.exec.is_some_and(|e| all_active.contains(&e))))
                            });
                            if !direct_clean {
                                changed |= p1_tainted.insert(dst_val);
                                changed |= merge_origins(&mut p1_origins, old, dst_val);
                            }
                        }
                    }
                    _ => {
                        let copy_srcs_inactive_tainted = matches!(
                            name,
                            "v_mov_b32" | "v_cndmask_b32"
                        ) && matches!(&inst.fields, Fields::Valu(v) if {
                            let n = if name == "v_mov_b32" { 1 } else { 2 };
                            v.src.iter().take(n).any(|s| {
                                matches!(*s, Operand::Vector { reg, dwords: 1 }
                                    if inst.read(Reg::V(reg)).is_some_and(|sv| p1_inactive_tainted.contains(&sv)))
                            })
                        });
                        let old_flows =
                            old_value_flows(program, inst, uses_exec, all_active, hi_all_active)
                                || is_relative_dst_write(inst);
                        if old_flows || copy_srcs_inactive_tainted {
                            for &(reg, dst_val) in &inst.writes {
                                if !matches!(reg, Reg::V(_)) {
                                    continue;
                                }
                                if let Some(h_dst) = p1_halves.get(&dst_val) {
                                    let old_dirty = !cur_all
                                        && inst
                                            .read(reg)
                                            .is_some_and(|old| p1_tainted.contains(&old));
                                    let src_dirty =
                                        cur_exec != h_dst.exec && copy_srcs_inactive_tainted;
                                    if old_dirty || src_dirty {
                                        changed |= p1_inactive_tainted.insert(dst_val);
                                        if old_dirty && let Some(old) = inst.read(reg) {
                                            changed |= merge_origins(&mut p1_origins, old, dst_val);
                                        }
                                        if src_dirty && let Fields::Valu(v) = &inst.fields {
                                            let n = if name == "v_mov_b32" { 1 } else { 2 };
                                            for s in v.src.iter().take(n) {
                                                if let Operand::Vector { reg: sr, dwords: 1 } = *s
                                                    && let Some(sv) = inst.read(Reg::V(sr))
                                                    && p1_inactive_tainted.contains(&sv)
                                                {
                                                    changed |=
                                                        merge_origins(&mut p1_origins, sv, dst_val);
                                                }
                                            }
                                        }
                                    }
                                } else if old_flows
                                    && let Some(old) =
                                        inst.read(reg).filter(|old| p1_tainted.contains(old))
                                {
                                    changed |= p1_tainted.insert(dst_val);
                                    changed |= merge_origins(&mut p1_origins, old, dst_val);
                                }
                            }
                        }
                    }
                }
            }
        }
        changed
    } {}
    (p1_tainted, p1_inactive_tainted, p1_origins)
}

#[allow(clippy::too_many_arguments)]
fn propagate_bary_taint(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    p1_halves: &HashMap<Value, InterpHalf>,
    defined_vgprs: &HashSet<Value>,
    bary_copies: &HashMap<Value, (Barycentric, u8)>,
    half_live: &crate::spirv::half_live::HalfLive,
    seeds: impl IntoIterator<Item = Value>,
) -> HashSet<Value> {
    let mut tainted: HashSet<Value> = seeds.into_iter().collect();
    if tainted.is_empty() {
        return tainted;
    }
    while {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if tainted.contains(&phi.value) {
                    continue;
                }
                let entry_tainted = entry_preheader
                    && bi == 0
                    && program
                        .inputs
                        .iter()
                        .any(|(reg, arg)| *reg == phi.reg && tainted.contains(arg));
                if entry_tainted
                    || phi
                        .args
                        .iter()
                        .any(|a| *a != phi.value && tainted.contains(a))
                {
                    changed |= tainted.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if is_bary_copy_inst(inst, bary_copies)
                    && let Fields::Valu(v) = &inst.fields
                {
                    let n = if inst.name() == "v_mov_b32" { 1 } else { 2 };
                    let src_tainted = v.src.iter().take(n).any(|s| {
                        matches!(*s, Operand::Vector { reg, dwords: 1 }
                            if inst.read(Reg::V(reg)).is_some_and(|sv| tainted.contains(&sv)))
                    });
                    if src_tainted {
                        for &(reg, dst_val) in &inst.writes {
                            if matches!(reg, Reg::V(_)) {
                                changed |= tainted.insert(dst_val);
                            }
                        }
                    }
                }
                // The shared keep-old predicate (#351): a kept half,
                // an SDWA preserve or an accumulator carries the old
                // value in every lane, as do writes under a narrowed
                // EXEC or a DPP destination mask. The f16 p2 keeps
                // half of its old destination, so a derived (written
                // or phi-carried) tainted old value taints its
                // result too (#351 round 3); a direct program-input
                // old value is left to emission, which refuses it as
                // `"old value is not defined"`, and a p1 placeholder
                // (when both p1 and p2 run under all-active EXEC) or a
                // loaded input is clean.
                let p2 = inst.name() == "v_interp_p2_f16";
                if !p2 && !old_value_flows(program, inst, uses_exec, all_active, hi_all_active) {
                    continue;
                }
                let cur_all =
                    exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active);
                for &(reg, dst_val) in &inst.writes {
                    let Reg::V(r) = reg else {
                        continue;
                    };
                    if half_live.kept_half_dead_write(inst, r, dst_val) {
                        continue;
                    }
                    let Some(old) = inst.read(reg) else {
                        continue;
                    };
                    if !tainted.contains(&old) {
                        continue;
                    }
                    let clean_p1 = p1_halves.get(&old).is_some_and(|h_old| {
                        !uses_exec
                            || (cur_all && h_old.exec.is_some_and(|e| all_active.contains(&e)))
                    });
                    let taint = !p2
                        || (!clean_p1
                            && !defined_vgprs.contains(&old)
                            && !program.inputs.iter().any(|(r, v)| *r == reg && *v == old));
                    if taint {
                        changed |= tainted.insert(dst_val);
                    }
                }
            }
        }
        changed
    } {}
    tainted
}

fn raw_bary_is_read(
    program: &Program,
    tainted: &HashSet<Value>,
    p1_halves: &HashMap<Value, InterpHalf>,
    per_vertex_sites: &HashSet<(usize, usize)>,
    bary_copies: &HashMap<Value, (Barycentric, u8)>,
    half_live: &crate::spirv::half_live::HalfLive,
) -> bool {
    if tainted.is_empty() {
        return false;
    }
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let op_reads = crate::ir::operand_reads(program, inst);
            let old_read = reads_old_destination(inst);
            let is_pv = per_vertex_sites.contains(&(bi, ii));
            for &(reg, val) in &inst.reads {
                if !tainted.contains(&val) {
                    continue;
                }
                let interp_bary = !is_pv
                    && ((matches!(name, "v_interp_p1_f32" | "v_interp_p2_f32")
                        && matches!(&inst.fields, Fields::Vintrp { src: Operand::Vector { reg: s, .. }, .. } if reg == Reg::V(*s)))
                        || (matches!(name, "v_interp_p1ll_f16" | "v_interp_p2_f16")
                            && matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.get(1), Some(Operand::Vector { reg: s, .. }) if reg == Reg::V(*s)))));
                let interp_p2_half = !is_pv
                    && ((name == "v_interp_p2_f32"
                        && matches!(&inst.fields, Fields::Vintrp { dst: Operand::Vector { reg: d, .. }, .. } if reg == Reg::V(*d))
                        && p1_halves.contains_key(&val))
                        || (name == "v_interp_p2_f16"
                            && reads_p1_operand(inst, reg)
                            && p1_halves.contains_key(&val)));
                let transparent_copy =
                    is_bary_copy_inst(inst, bary_copies) && op_reads.contains(&reg);
                let pv_p2_old = is_pv
                    && name == "v_interp_p2_f32"
                    && matches!(&inst.fields, Fields::Vintrp { dst: Operand::Vector { reg: d, .. }, .. } if reg == Reg::V(*d));
                let old_dst_read = old_read
                    && matches!(reg, Reg::V(r) if inst.writes.iter().any(|&(w, dst_val)| {
                        w == reg && !half_live.kept_half_dead_write(inst, r, dst_val)
                    }))
                    && !interp_p2_half;
                let ignored_old = !op_reads.contains(&reg) && !old_dst_read && !pv_p2_old;
                if (!interp_bary && !interp_p2_half && !transparent_copy && !ignored_old)
                    || old_dst_read
                    || pv_p2_old
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn emit_demote_helper(w: &mut Writer, f: u32, fty: u32, void: u32, bool_ty: u32) {
    let (k, e, d, m) = (w.id(), w.id(), w.id(), w.id());
    w.op(OP_FUNCTION, &[void, f, FN_CONTROL_DONT_INLINE, fty]);
    w.op(OP_FUNCTION_PARAMETER, &[bool_ty, k]);
    w.op(OP_LABEL, &[e]);
    w.op(OP_SELECTION_MERGE, &[m, 0]);
    w.op(OP_BRANCH_CONDITIONAL, &[k, m, d]);
    w.op(OP_LABEL, &[d]);
    w.op(5380, &[]);
    w.op(OP_BRANCH, &[m]);
    w.op(OP_LABEL, &[m]);
    w.op(OP_RETURN, &[]);
    w.op(OP_FUNCTION_END, &[]);
}

impl StageEmit<'_> {
    fn load_v4_chan(&self, w: &mut Writer, vec: u32, ch: u8, target: u32) {
        let (f, c) = (w.id(), u32::from(ch));
        w.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, f, vec, c]);
        w.op(OP_BITCAST, &[self.u32_type, target, f]);
    }

    pub(super) fn emit_graphics_inputs(
        &self,
        w: &mut Writer,
        def: &mut HashSet<Value>,
    ) -> Result<(), ShaderError> {
        let mut ff: Option<u32> = None;
        for &(key, val) in &self.graphics.scalar_loads {
            let (var, slot) = (self.graphics.vars[&key].id, self.slot(val, 0)?);
            if key == VarKey::Builtin(17) {
                let b = *ff.get_or_insert_with(|| {
                    let id = w.id();
                    w.op(OP_LOAD, &[self.bool_type, id, var]);
                    id
                });
                let ones = self.constant(Ty::U32, u32::MAX, 0)?;
                w.op(OP_SELECT, &[self.u32_type, slot, b, ones, self.zero]);
            } else {
                w.op(OP_LOAD, &[self.u32_type, slot, var]);
            }
            def.insert(val);
        }
        let mut loaded: HashMap<VarKey, u32> = HashMap::new();
        for &(key, val, ch) in &self.graphics.v4_loads {
            let vec = *loaded.entry(key).or_insert_with(|| {
                let (id, v4) = (w.id(), self.v4float_type.expect("v4 in"));
                w.op(OP_LOAD, &[v4, id, self.graphics.vars[&key].id]);
                id
            });
            self.load_v4_chan(w, vec, ch, self.slot(val, 0)?);
            def.insert(val);
        }
        if !self.graphics.bary_loads.is_empty() {
            let bary_var = self.graphics.vars[&VarKey::Builtin(5286)].id;
            let v3 = self.v3float_type.expect("v3 bary");
            let vec = w.id();
            w.op(OP_LOAD, &[v3, vec, bary_var]);
            for &(val, index) in &self.graphics.bary_loads {
                // Perspective-centre (i, j) are BaryCoordKHR.y and .z.
                self.load_v4_chan(w, vec, index + 1, self.slot(val, 0)?);
                def.insert(val);
            }
        }
        if !self.keeps_old {
            for &val in &self.graphics.bary_copy_inputs {
                if def.insert(val) {
                    let slot = self.slot(val, 0)?;
                    w.op(OP_UNDEF, &[self.u32_type, slot]);
                }
            }
        }
        if self.graphics.has_partial_multi_out_loc {
            let v4f = self.v4float_type.expect("v4 out");
            let f0 = self.constant(Ty::F32, 0, 0)?;
            let zero_v4 = w.id();
            w.op(OP_COMPOSITE_CONSTRUCT, &[v4f, zero_v4, f0, f0, f0, f0]);
            for (&key, v) in &self.graphics.vars {
                if let VarKey::OutLoc(loc) = key
                    && self.graphics.multi_partial(loc)
                {
                    w.op(OP_STORE, &[v.id, zero_v4]);
                }
            }
        }
        if self.stage == Stage::Vertex
            && self.graphics.has_pos_aux_entry_init
            && let Some(pos) = self.graphics.widths.position_outputs()
        {
            let f0 = self.constant(Ty::F32, 0, 0)?;
            let summary = pos.active_summary([
                self.graphics.pos_slot_writes[0].0 > 0,
                self.graphics.pos_slot_writes[1].0 > 0,
                self.graphics.pos_slot_writes[2].0 > 0,
            ]);
            pos.try_for_each_entry_init_channel(self.graphics.pos_slot_writes, summary, |ch| {
                self.store_pos_channel_zero(w, ch, f0)
            })?;
        }
        Ok(())
    }

    fn load_pv(
        &self,
        w: &mut Writer,
        loc: u8,
        vtx: u32,
        chan: u8,
        off: usize,
    ) -> Result<u32, ShaderError> {
        let var = self.graphics.vars[&VarKey::InLoc(loc)].id;
        let ptr_ty = self.graphics.in_f32_ptr.expect("in f32 ptr");
        let vtx_id = self.constant(Ty::U32, vtx, off)?;
        let chan_id = self.constant(Ty::U32, u32::from(chan), off)?;
        let ptr = w.id();
        w.op(OP_ACCESS_CHAIN, &[ptr_ty, ptr, var, vtx_id, chan_id]);
        let val = w.id();
        w.op(OP_LOAD, &[self.f32_type, val, ptr]);
        Ok(val)
    }

    fn finish_pv_f32(
        &self,
        w: &mut Writer,
        def: &mut HashSet<Value>,
        inst: &Inst,
        dst: Value,
        res_f32: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        if self.uses_exec {
            let bits = w.id();
            w.op(OP_BITCAST, &[self.u32_type, bits, res_f32]);
            self.finish_vector(w, def, inst, dst, bits, Ty::U32)
        } else {
            let slot = self.slot(dst, off)?;
            w.op(OP_BITCAST, &[self.u32_type, slot, res_f32]);
            self.finish_vector(w, def, inst, dst, slot, Ty::U32)
        }
    }

    fn finish_half_mov(
        &self,
        w: &mut Writer,
        def: &mut HashSet<Value>,
        inst: &Inst,
        dst: Value,
        c0: u32,
        c1: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        let lo = self.f32_to_f16_bits(w, c0, false, off)?;
        let hi = self.f32_to_f16_bits(w, c1, false, off)?;
        let packed = self.pack(w, lo, hi, off)?;
        if !self.uses_exec {
            let slot = self.slot(dst, off)?;
            w.op(OP_COPY_OBJECT, &[self.u32_type, slot, packed]);
        }
        self.finish_vector(w, def, inst, dst, packed, Ty::U32)
    }

    pub(super) fn interp_inst(
        &self,
        w: &mut Writer,
        def: &mut HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let (off, name) = (inst.machine.offset, inst.name());
        if matches!(
            name,
            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
        ) {
            return self.interp_f16_inst(w, def, inst, site);
        }
        let (dst_reg, src, attr_idx, chan) = parse_vintrp(inst)?;
        let dst = req(inst.write(Reg::V(dst_reg)), off, name)?;
        let (loc, comp) = self.graphics.widths.channel_loc_comp(attr_idx, chan);
        let chan_half = (self.graphics.widths.half_mask(attr_idx) >> chan) & 1 != 0;
        if self.graphics.per_vertex_locs.contains(&loc) {
            if name == "v_interp_mov_f32" && chan_half {
                let c0 = self.load_pv(w, loc, 0, comp, off)?;
                let c1 = self.load_pv(w, loc, 0, comp + 1, off)?;
                return self.finish_half_mov(w, def, inst, dst, c0, c1, off);
            }
            let res = match name {
                "v_interp_p1_f32" => {
                    let p0 = self.load_pv(w, loc, 0, comp, off)?;
                    let p1 = self.load_pv(w, loc, 1, comp, off)?;
                    let p10 = w.id();
                    w.op(OP_F_SUB, &[self.f32_type, p10, p1, p0]);
                    let s = self.operand(w, def, *src, Ty::F32, inst)?;
                    let res = w.id();
                    w.op(
                        OP_EXT_INST,
                        &[self.f32_type, res, self.glsl, GLSL_FMA, p10, s, p0],
                    );
                    res
                }
                "v_interp_p2_f32" => {
                    let p0 = self.load_pv(w, loc, 0, comp, off)?;
                    let p2 = self.load_pv(w, loc, 2, comp, off)?;
                    let p20 = w.id();
                    w.op(OP_F_SUB, &[self.f32_type, p20, p2, p0]);
                    let s = self.operand(w, def, *src, Ty::F32, inst)?;
                    let old_u32 = self.old_dst(w, def, inst, dst_reg)?;
                    let old_f32 = self.coerce(w, old_u32, Ty::U32, Ty::F32);
                    let res = w.id();
                    w.op(
                        OP_EXT_INST,
                        &[self.f32_type, res, self.glsl, GLSL_FMA, p20, s, old_f32],
                    );
                    res
                }
                "v_interp_mov_f32" => self.load_pv(w, loc, 0, comp, off)?,
                _ => return err(off, name),
            };
            return self.finish_pv_f32(w, def, inst, dst, res, off);
        }
        if name == "v_interp_p1_f32" {
            if !self.uses_exec && self.live.contains(&dst) {
                let slot = self.slot(dst, off)?;
                w.op(OP_COPY_OBJECT, &[self.u32_type, slot, self.zero]);
            }
            return self.finish_vector(w, def, inst, dst, self.zero, Ty::U32);
        }
        need(
            matches!(name, "v_interp_p2_f32" | "v_interp_mov_f32"),
            off,
            name,
        )?;
        let var = self.graphics.vars[&VarKey::InLoc(loc)].id;
        let (v4f, loaded) = (self.v4float_type.expect("v4 attr"), w.id());
        w.op(OP_LOAD, &[v4f, loaded, var]);
        if chan_half {
            let c0 = w.id();
            w.op(
                OP_COMPOSITE_EXTRACT,
                &[self.f32_type, c0, loaded, u32::from(comp)],
            );
            let c1 = w.id();
            w.op(
                OP_COMPOSITE_EXTRACT,
                &[self.f32_type, c1, loaded, u32::from(comp + 1)],
            );
            return self.finish_half_mov(w, def, inst, dst, c0, c1, off);
        }
        let target = if self.uses_exec {
            w.id()
        } else {
            self.slot(dst, off)?
        };
        self.load_v4_chan(w, loaded, comp, target);
        self.finish_vector(w, def, inst, dst, target, Ty::U32)
    }

    /// `v_interp_p1ll_f16`, `v_interp_p1lv_f16`, and `v_interp_p2_f16` (RFC
    /// 0015 section 9). On non-promoted locations, `p1` writes a zero
    /// placeholder and `p2` loads the interpolated component and rounds once to
    /// f16. On `PerVertexKHR`-promoted locations, `p1ll`/`p1lv` compute full
    /// 32-bit `f32` via `(P1 - P0) * I + P0` (`P0` from vertex 0 or
    /// `(S2 >> (attr_word * 16)).f16`) and `p2` adds `(P2 - P0) * J`, rounds
    /// once to f16, and preserves the actual opposite half of `old_dst`.
    fn interp_f16_inst(
        &self,
        w: &mut Writer,
        def: &mut HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let (off, name) = (inst.machine.offset, inst.name());
        let f = parse_interp_f16_with(inst, self.graphics.widths.raw_barycentrics())?;
        let dst = req(inst.write(Reg::V(f.dst)), off, name)?;
        let (loc, base) = self.graphics.widths.channel_loc_comp(f.attr, f.chan);
        let dead_kept = self.half_live.kept_half_dead_write(inst, f.dst, dst);
        let bary_old = inst.read(Reg::V(f.dst)).is_some_and(|old| {
            !self.graphics.defined_vgprs.contains(&old) && self.graphics.bary_tainted.contains(&old)
        });
        let comp = base + f.word;
        if self.graphics.per_vertex_locs.contains(&loc) {
            if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                let p0 = self.load_pv(w, loc, 0, comp, off)?;
                let p1 = self.load_pv(w, loc, 1, comp, off)?;
                let p10 = w.id();
                w.op(OP_F_SUB, &[self.f32_type, p10, p1, p0]);
                let ij = self.operand(w, def, f.ij, Ty::F32, inst)?;
                let addend = if name == "v_interp_p1lv_f16" {
                    let s2_bits = self.src_half(w, def, inst, 2, f.word != 0)?;
                    self.half_to_f32(w, s2_bits, false, off)?
                } else {
                    p0
                };
                let res = w.id();
                w.op(
                    OP_EXT_INST,
                    &[self.f32_type, res, self.glsl, GLSL_FMA, p10, ij, addend],
                );
                return self.finish_pv_f32(w, def, inst, dst, res, off);
            }
            let p0 = self.load_pv(w, loc, 0, comp, off)?;
            let p2 = self.load_pv(w, loc, 2, comp, off)?;
            let p20 = w.id();
            w.op(OP_F_SUB, &[self.f32_type, p20, p2, p0]);
            let ij = self.operand(w, def, f.ij, Ty::F32, inst)?;
            let s2_op = Operand::Vector {
                reg: f.p1.expect("p2 src2"),
                dwords: 1,
            };
            let s2 = self.operand(w, def, s2_op, Ty::F32, inst)?;
            let sum = w.id();
            w.op(
                OP_EXT_INST,
                &[self.f32_type, sum, self.glsl, GLSL_FMA, p20, ij, s2],
            );
            let rtz = self.rtz_interp_p2.contains(&site);
            let half = self.round_to_half(w, sum, rtz, off)?;
            let old = if dead_kept
                || (bary_old && self.helper_lane_policy == HelperLanePolicy::Approximate)
            {
                self.zero
            } else if bary_old {
                return Err(ShaderError::Unsupported {
                    offset: off,
                    what: "old value is not defined",
                });
            } else {
                self.old_dst(w, def, inst, f.dst)?
            };
            let bits = self.insert_half(w, old, half, f.high, off)?;
            if !self.uses_exec {
                let slot = self.slot(dst, off)?;
                w.op(OP_COPY_OBJECT, &[self.u32_type, slot, bits]);
            }
            return self.finish_vector(w, def, inst, dst, bits, Ty::U32);
        }
        let bits = if name == "v_interp_p1ll_f16" {
            self.zero
        } else {
            let var = self.graphics.vars[&VarKey::InLoc(loc)].id;
            let (v4f, loaded, comp_id) = (self.v4float_type.expect("v4 attr"), w.id(), w.id());
            w.op(OP_LOAD, &[v4f, loaded, var]);
            let component = u32::from(comp);
            w.op(
                OP_COMPOSITE_EXTRACT,
                &[self.f32_type, comp_id, loaded, component],
            );
            let rtz = self.rtz_interp_p2.contains(&site);
            let half = self.round_to_half(w, comp_id, rtz, off)?;
            // The destination is usually the p1's own register, whose value
            // is the zero placeholder (section 9.3): read that as the zero
            // it is rather than through the p1's slot.
            let placeholder = inst
                .read(Reg::V(f.dst))
                .is_some_and(|old| self.graphics.p1_halves.contains_key(&old));
            let old = if placeholder
                || dead_kept
                || (bary_old && self.helper_lane_policy == HelperLanePolicy::Approximate)
            {
                self.zero
            } else if bary_old {
                return Err(ShaderError::Unsupported {
                    offset: off,
                    what: "old value is not defined",
                });
            } else {
                self.old_dst(w, def, inst, f.dst)?
            };
            self.insert_half(w, old, half, f.high, off)?
        };
        if !self.uses_exec {
            let slot = self.slot(dst, off)?;
            w.op(OP_COPY_OBJECT, &[self.u32_type, slot, bits]);
        }
        self.finish_vector(w, def, inst, dst, bits, Ty::U32)
    }

    /// Widens/places each enabled dword of `exp param<row>` into `slots[0]`
    /// (primary `Location`) and `slots[1]` (secondary `Location`), returning
    /// `(slots, en, loc1, write_slot0)`. Every 16-bit dword is widened via
    /// `half_to_f32` (never `UnpackHalf2x16`); every 32-bit dword is read as
    /// `Ty::F32`.
    pub(super) fn widen_row_slots(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
        row: u8,
        src: &[Option<Operand>; 4],
        compr: bool,
        widths: &ParamWidths,
    ) -> Result<([[u32; 4]; 2], [u8; 2], Option<u8>, bool), ShaderError> {
        let off = inst.machine.offset;
        let f0 = self.constant(Ty::F32, 0, off)?;
        let mut slots = [[f0; 4]; 2];
        let mut en = [0u8; 2];
        let half_mask = widths.half_mask(row);
        let layout = row_channel_layout(half_mask);
        if compr {
            for d in 0..2usize {
                let Some(op) = src[2 * d].or(src[2 * d + 1]) else {
                    continue;
                };
                let (slot, base) = layout[d];
                debug_assert_eq!(slot, 0);
                let packed = self.operand(w, def, op, Ty::U32, inst)?;
                for half in 0..2usize {
                    slots[0][usize::from(base) + half] =
                        self.half_to_f32(w, packed, half == 1, off)?;
                }
                en[0] |= 0b11 << base;
            }
            return Ok((slots, en, None, true));
        }
        let mut loc1 = None;
        for (c, &op_opt) in src.iter().enumerate() {
            let Some(op) = op_opt else {
                continue;
            };
            let (slot, base) = layout[c];
            let s = usize::from(slot);
            let b = usize::from(base);
            if slot == 1 && loc1.is_none() {
                loc1 = Some(widths.split_location(row).expect("validated split"));
            }
            if (half_mask >> c) & 1 != 0 {
                let packed = self.operand(w, def, op, Ty::U32, inst)?;
                for half in 0..2usize {
                    slots[s][b + half] = self.half_to_f32(w, packed, half == 1, off)?;
                }
                en[s] |= 0b11 << base;
            } else {
                slots[s][b] = self.operand(w, def, op, Ty::F32, inst)?;
                en[s] |= 0b01 << base;
            }
        }
        let write_slot0 = loc1.is_none() || en[0] != 0;
        Ok((slots, en, loc1, write_slot0))
    }

    pub(super) fn exp_inst(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let (target, src, compr, done) = parse_exp(inst)?;
        let ex = inst.read(Reg::S(crate::ir::EXEC));
        if self.stage == Stage::Fragment
            && done
            && self.uses_exec
            && ex.is_some_and(|v| !self.wqm.all_active.contains(&v))
        {
            let (h, call) = (self.graphics.demote_helper.expect("demote"), w.id());
            let exec_val = ex.expect("exec");
            if !def.contains(&exec_val) {
                return Err(ShaderError::Unsupported {
                    offset: off,
                    what: "exec mask is not defined",
                });
            }
            let ex_id = self.fragment_side_effect_guard_id(w, def, exec_val, false, off)?;
            w.op(OP_FUNCTION_CALL, &[self.void_type, call, h, ex_id]);
        }
        if self.stage == Stage::Fragment && target == 9 {
            return Ok(());
        }
        if self.stage == Stage::Vertex && (13..=15).contains(&target) {
            return self.emit_pos_aux_exp(w, def, inst, target, &src, compr);
        }
        let store_out_loc = |w: &mut Writer,
                             loc: u8,
                             var: u32,
                             comp_mask: u8,
                             vals: [u32; 4]|
         -> Result<(), ShaderError> {
            if self.graphics.multi_partial(loc) {
                let ptr_ty = self.graphics.out_f32_ptr.expect("out f32 ptr");
                for (comp, &val) in vals.iter().enumerate() {
                    if (comp_mask >> comp) & 1 != 0 {
                        let idx = self.constant(Ty::U32, comp as u32, off)?;
                        let ptr = w.id();
                        w.op(OP_ACCESS_CHAIN, &[ptr_ty, ptr, var, idx]);
                        w.op(OP_STORE, &[ptr, val]);
                    }
                }
            } else {
                let v4f = self.v4float_type.expect("v4 out");
                let out = w.id();
                w.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[v4f, out, vals[0], vals[1], vals[2], vals[3]],
                );
                w.op(OP_STORE, &[var, out]);
            }
            Ok(())
        };
        if self.stage == Stage::Vertex && (32..=63).contains(&target) {
            let row = target - 32;
            let (slots, en, loc1, write_slot0) =
                self.widen_row_slots(w, def, inst, row, &src, compr, &self.graphics.widths)?;
            if write_slot0 {
                let loc0 = self.graphics.widths.primary_location(row);
                let var0 = self.graphics.vars[&VarKey::OutLoc(loc0)].id;
                store_out_loc(w, loc0, var0, en[0], slots[0])?;
            }
            if let Some(loc1) = loc1 {
                let var1 = self.graphics.vars[&VarKey::OutLoc(loc1)].id;
                store_out_loc(w, loc1, var1, en[1], slots[1])?;
            }
            return Ok(());
        }
        let key = exp_var_key(self.stage, target, off)?;
        if self.stage == Stage::Fragment && target < 8 {
            let out_kind = self.graphics.color_output_kinds[usize::from(target)];
            if out_kind != crate::ColorOutputKind::Float {
                let mut cu = [self.zero; 4];
                if compr {
                    let c16 = self.constant(Ty::U32, 16, off)?;
                    let cmask = if out_kind == crate::ColorOutputKind::Uint {
                        Some(self.constant(Ty::U32, 0xFFFF, off)?)
                    } else {
                        None
                    };
                    for (p, pair) in src.chunks_exact(2).enumerate() {
                        if let Some(op) = pair[0].or(pair[1]) {
                            let pk = self.operand(w, def, op, Ty::U32, inst)?;
                            if pair[0].is_some() {
                                let lo = if let Some(mask) = cmask {
                                    let id = w.id();
                                    w.op(OP_BITWISE_AND, &[self.u32_type, id, pk, mask]);
                                    id
                                } else {
                                    let shl = w.id();
                                    w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, shl, pk, c16]);
                                    let sar = w.id();
                                    w.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, sar, shl, c16]);
                                    sar
                                };
                                cu[p * 2] = lo;
                            }
                            if pair[1].is_some() {
                                let hi = w.id();
                                let op_sh = if cmask.is_some() {
                                    OP_SHIFT_RIGHT_LOGICAL
                                } else {
                                    OP_SHIFT_RIGHT_ARITHMETIC
                                };
                                w.op(op_sh, &[self.u32_type, hi, pk, c16]);
                                cu[p * 2 + 1] = hi;
                            }
                        }
                    }
                } else {
                    for (ch, op) in cu.iter_mut().zip(src.iter()) {
                        if let Some(op) = *op {
                            *ch = self.operand(w, def, op, Ty::U32, inst)?;
                        }
                    }
                }
                let var = self.graphics.vars[&key].id;
                let u4 = self.uvec4_type.expect("uvec4 out");
                let out_u4 = w.id();
                w.op(OP_COMPOSITE_CONSTRUCT, &[u4, out_u4, cu[0], cu[1], cu[2], cu[3]]);
                let store_val = if out_kind == crate::ColorOutputKind::Sint {
                    let i4 = self.ivec4_type.expect("ivec4 out");
                    let out_i4 = w.id();
                    w.op(OP_BITCAST, &[i4, out_i4, out_u4]);
                    out_i4
                } else {
                    out_u4
                };
                w.op(OP_STORE, &[var, store_val]);
                return Ok(());
            }
        }
        let mut c = [self.constant(Ty::F32, 0, off)?; 4];
        if compr {
            for (p, pair) in src.chunks_exact(2).enumerate() {
                if let Some(op) = pair[0].or(pair[1]) {
                    let v2f = self.v2float_type.expect("v2float");
                    let (u, pk) = (w.id(), self.operand(w, def, op, Ty::U32, inst)?);
                    w.op(OP_EXT_INST, &[v2f, u, self.glsl, 62, pk]);
                    for (s, pres) in pair.iter().enumerate() {
                        if pres.is_some() {
                            let e = w.id();
                            w.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, e, u, s as u32]);
                            c[p * 2 + s] = e;
                        }
                    }
                }
            }
        } else {
            for (ch, op) in c.iter_mut().zip(src.iter()) {
                if let Some(op) = *op {
                    *ch = self.operand(w, def, op, Ty::F32, inst)?;
                }
            }
        }
        if self.stage == Stage::Vertex && target == 12 && self.flip_y {
            let neg = w.id();
            w.op(127, &[self.f32_type, neg, c[1]]);
            c[1] = neg;
        }
        let var = self.graphics.vars[&key].id;
        if self.stage == Stage::Fragment && target == 8 {
            w.op(OP_STORE, &[var, c[0]]);
            return Ok(());
        }
        let v4f = self.v4float_type.expect("v4 out");
        let out = w.id();
        w.op(OP_COMPOSITE_CONSTRUCT, &[v4f, out, c[0], c[1], c[2], c[3]]);
        w.op(OP_STORE, &[var, out]);
        Ok(())
    }

    fn store_distance(
        &self,
        w: &mut Writer,
        key: VarKey,
        index: u8,
        val_f32: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        let var = self.graphics.vars[&key].id;
        let ptr_ty = self.graphics.out_f32_ptr.expect("out f32 ptr");
        let idx = self.constant(Ty::U32, u32::from(index), off)?;
        let ptr = w.id();
        w.op(OP_ACCESS_CHAIN, &[ptr_ty, ptr, var, idx]);
        w.op(OP_STORE, &[ptr, val_f32]);
        Ok(())
    }

    fn store_pos_channel_zero(
        &self,
        w: &mut Writer,
        ch: PosChannel,
        f0: u32,
    ) -> Result<(), ShaderError> {
        match ch {
            PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
            PosChannel::Scalar(PosSemantic::PointSize) => {
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(1)].id, f0]);
            }
            PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                self.store_distance(w, VarKey::Builtin(3), idx, f0, 0)?;
            }
            PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                self.store_distance(w, VarKey::Builtin(4), idx, f0, 0)?;
            }
            PosChannel::ClipAndCull { clip, cull } => {
                self.store_distance(w, VarKey::Builtin(3), clip, f0, 0)?;
                self.store_distance(w, VarKey::Builtin(4), cull, f0, 0)?;
            }
            PosChannel::Scalar(PosSemantic::Layer) => {
                let i0 = self.i32_constants[&0];
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, i0]);
            }
            PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                let i0 = self.i32_constants[&0];
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(10)].id, i0]);
            }
            PosChannel::PackedLayerViewport { layer, viewport } => {
                if !layer && !viewport {
                    return Ok(());
                }
                let i0 = self.i32_constants[&0];
                if layer {
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, i0]);
                }
                if viewport {
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(10)].id, i0]);
                }
            }
        }
        Ok(())
    }

    fn emit_pos_aux_exp(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
        target: u8,
        src: &[Option<Operand>; 4],
        compr: bool,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let Some(channels) = self
            .graphics
            .widths
            .position_outputs()
            .and_then(|pos| pos.slot(target - 12))
        else {
            return err(off, "vertex export target");
        };
        need(!compr, off, "compressed export")?;
        let multi_partial = self
            .graphics
            .pos_slot_multi_partial(usize::from(target - 13));
        for (ch_idx, &ch) in channels.iter().enumerate() {
            let op_opt = src[ch_idx];
            if op_opt.is_none() {
                if !multi_partial {
                    let f0 = self.constant(Ty::F32, 0, off)?;
                    self.store_pos_channel_zero(w, ch, f0)?;
                }
                continue;
            }
            let op = op_opt.expect("checked");
            match ch {
                PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
                PosChannel::Scalar(PosSemantic::PointSize) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(1)].id, val]);
                }
                PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(3), idx, val, off)?;
                }
                PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(4), idx, val, off)?;
                }
                PosChannel::ClipAndCull { clip, cull } => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(3), clip, val, off)?;
                    self.store_distance(w, VarKey::Builtin(4), cull, val, off)?;
                }
                PosChannel::Scalar(PosSemantic::Layer) => {
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    let val = w.id();
                    w.op(OP_BITCAST, &[i32_ty, val, raw]);
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, val]);
                }
                PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    let val = w.id();
                    w.op(OP_BITCAST, &[i32_ty, val, raw]);
                    w.op(
                        OP_STORE,
                        &[self.graphics.vars[&VarKey::Builtin(10)].id, val],
                    );
                }
                PosChannel::PackedLayerViewport { layer, viewport } => {
                    if !layer && !viewport {
                        continue;
                    }
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    if layer {
                        let mask = self.constant(Ty::U32, 0x7FF, off)?;
                        let masked = w.id();
                        w.op(OP_BITWISE_AND, &[self.u32_type, masked, raw, mask]);
                        let val = w.id();
                        w.op(OP_BITCAST, &[i32_ty, val, masked]);
                        w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, val]);
                    }
                    if viewport {
                        let shift = self.constant(Ty::U32, 16, off)?;
                        let shifted = w.id();
                        w.op(
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[self.u32_type, shifted, raw, shift],
                        );
                        let mask = self.constant(Ty::U32, 0xF, off)?;
                        let masked = w.id();
                        w.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, mask]);
                        let val = w.id();
                        w.op(OP_BITCAST, &[i32_ty, val, masked]);
                        w.op(
                            OP_STORE,
                            &[self.graphics.vars[&VarKey::Builtin(10)].id, val],
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
