//! Vertex options, parameter row widths/locations (`ParamWidths`), channel
//! layout (`row_channel_layout`), and parameter export/link planning.
use super::*;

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

    pub(in crate::spirv::emit_stage) fn validate_half_masks(&self) -> Result<(), ShaderError> {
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

    pub(in crate::spirv::emit_stage) fn channel_loc_comp(&self, row: u8, chan: u8) -> (u8, u8) {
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
    pub(in crate::spirv::emit_stage) fn split_pair(&self, row: u8) -> bool {
        self.is_half(row)
            && row
                .checked_add(1)
                .is_some_and(|next| next <= MAX_PARAM_LOC && self.is_half(next))
    }

    /// The rows declared split, for the vertex/mesh check that the program
    /// writes dwords 2 and 3 of each (#363).
    pub(in crate::spirv::emit_stage) fn splits(&self) -> impl Iterator<Item = u8> + '_ {
        self.split_rows.keys().copied()
    }

    /// This set with the caller's hardware-initialized VGPR count (#351):
    /// the stage hardware-loads VGPRs `0..n` at wave start.
    pub fn with_hardware_vgprs(mut self, n: u32) -> Self {
        self.hardware_vgprs = Some(n);
        self
    }

    /// The caller's hardware-initialized VGPR count, if supplied (#351).
    pub(in crate::spirv::emit_stage) fn hardware_vgprs(&self) -> Option<u32> {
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
    pub(in crate::spirv::emit_stage) fn raw_barycentrics(&self) -> bool {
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
    pub(in crate::spirv::emit_stage) fn position_outputs(&self) -> Option<&PositionOutputs> {
        self.position_outputs.as_ref()
    }
}

/// Resolve and record ownership of the primary Vulkan `Location` (`slot 0`) for
/// console parameter `row`.
pub(in crate::spirv::emit_stage) fn resolve_primary(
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
pub(in crate::spirv::emit_stage) fn resolve_split_second(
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

pub(in crate::spirv::emit_stage) struct ParamExportPlan {
    pub(in crate::spirv::emit_stage) loc0: u8,
    pub(in crate::spirv::emit_stage) en0: u8,
    pub(in crate::spirv::emit_stage) write_slot0: bool,
    pub(in crate::spirv::emit_stage) loc1: Option<u8>,
    pub(in crate::spirv::emit_stage) en1: u8,
    pub(in crate::spirv::emit_stage) uses_half: bool,
}

/// Validates and plans a Vertex or Mesh `exp param<row>` across mixed-width,
/// compressed, and split-row layouts.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn plan_param_export(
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
