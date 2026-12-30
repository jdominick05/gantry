use super::*;

pub(in crate::spirv::emit_stage) fn is_root_ptr_arithmetic(name: &str) -> bool {
    alu_spec(name).is_some()
        || compare_spec(name).is_some()
        || crate::spirv::half::is_half_op(name)
        || crate::spirv::wide::is_wide_op(name)
        || crate::spirv::emit_stage::is_dot_op(name)
        || crate::spirv::emit_stage::is_wide_media_op(name)
        || matches!(
            name,
            "v_cndmask_b32"
                | "s_cselect_b32"
                | "s_cselect_b64"
                | "v_fmac_f32"
                | "v_fmac_legacy_f32"
                | "v_mac_f32"
                | "v_fma_mix_f32"
        )
        || name.starts_with("s_bfe")
        || name.starts_with("s_absdiff")
        || name.starts_with("s_andn2")
        || name.starts_with("s_orn2")
        || name.starts_with("s_nand")
        || name.starts_with("s_nor")
        || name.starts_with("s_xnor")
        || name.starts_with("s_addk")
        || name.starts_with("s_mulk")
        || name.starts_with("s_cmpk")
        || name.starts_with("s_cmov")
        || name.starts_with("s_bitcmp")
        || name.starts_with("s_bitset")
}

/// What a root-block pointer value is: a descriptor-table base, the low SGPR
/// of a heap root (RFC 0013 section 6.3) or the high SGPR of a two-SGPR heap
/// root. The payload is the push-block member the pointer was resolved to.
/// A class is never mixed with another: a phi that meets two classes is not a
/// pointer, and a pointer on a phi that is not one is refused as data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::spirv::emit_stage) enum PtrClass {
    Table(usize),
    Heap(usize),
    HeapHi(usize),
}

impl PtrClass {
    /// The refusal for a read that is not a pointer use.
    pub(in crate::spirv::emit_stage) fn read_as_data(self) -> &'static str {
        match self {
            PtrClass::Table(_) => "table pointer read as data",
            PtrClass::Heap(_) | PtrClass::HeapHi(_) => "heap pointer read as data",
        }
    }

    /// The refusal for arithmetic, a compare or a register offset.
    pub(in crate::spirv::emit_stage) fn arithmetic(self) -> &'static str {
        match self {
            PtrClass::Table(_) => "table pointer arithmetic",
            PtrClass::Heap(_) | PtrClass::HeapHi(_) => "heap pointer arithmetic",
        }
    }

    /// The refusal for a pair whose high dword is not a program constant.
    pub(in crate::spirv::emit_stage) fn high_word(self) -> &'static str {
        match self {
            PtrClass::Table(_) => "table pointer high word",
            PtrClass::Heap(_) | PtrClass::HeapHi(_) => "heap pointer high word",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PtrState {
    Top,
    Ptr(PtrClass),
    Bottom,
}

/// Per-constant-lane root-pointer provenance inside a VGPR SSA value.
/// `Ptr(class)` means every reaching path placed the same root pointer `class`
/// in lane `k`; `Mixed(class)` means lane `k` may hold a root pointer on some
/// path and ordinary data or a different pointer class on another path, or a
/// dynamic-lane write touched this VGPR while a lane was pointer-bearing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::spirv::emit_stage) enum LanePtrState {
    Ptr(PtrClass),
    Mixed(PtrClass),
}

impl LanePtrState {
    pub(in crate::spirv::emit_stage) fn class(self) -> PtrClass {
        match self {
            LanePtrState::Ptr(c) | LanePtrState::Mixed(c) => c,
        }
    }
}

pub(in crate::spirv::emit_stage) type VgprLanePtrs = HashMap<Value, BTreeMap<u32, LanePtrState>>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LaneLat {
    Top,
    Ptr(PtrClass),
    Data,
    Mixed(PtrClass),
}

fn ptr_class_key(c: PtrClass) -> (u8, usize) {
    match c {
        PtrClass::Table(m) => (0, m),
        PtrClass::Heap(m) => (1, m),
        PtrClass::HeapHi(m) => (2, m),
    }
}

fn min_ptr_class(a: PtrClass, b: PtrClass) -> PtrClass {
    if ptr_class_key(a) <= ptr_class_key(b) {
        a
    } else {
        b
    }
}

fn meet_lane(a: LaneLat, b: LaneLat) -> LaneLat {
    match (a, b) {
        (LaneLat::Top, x) | (x, LaneLat::Top) => x,
        (LaneLat::Data, LaneLat::Data) => LaneLat::Data,
        (LaneLat::Ptr(c1), LaneLat::Ptr(c2)) if c1 == c2 => LaneLat::Ptr(c1),
        (LaneLat::Mixed(c1), LaneLat::Mixed(c2)) => LaneLat::Mixed(min_ptr_class(c1, c2)),
        (LaneLat::Mixed(c1), LaneLat::Ptr(c2)) | (LaneLat::Ptr(c2), LaneLat::Mixed(c1)) => {
            LaneLat::Mixed(min_ptr_class(c1, c2))
        }
        (LaneLat::Mixed(c), _) | (_, LaneLat::Mixed(c)) => LaneLat::Mixed(c),
        (LaneLat::Ptr(c1), LaneLat::Ptr(c2)) => LaneLat::Mixed(min_ptr_class(c1, c2)),
        (LaneLat::Ptr(c), _) | (_, LaneLat::Ptr(c)) => LaneLat::Mixed(c),
    }
}

fn ptr_to_lane(state: PtrState) -> LaneLat {
    match state {
        PtrState::Top => LaneLat::Top,
        PtrState::Ptr(c) => LaneLat::Ptr(c),
        PtrState::Bottom => LaneLat::Data,
    }
}

fn lane_to_ptr(state: LaneLat) -> PtrState {
    match state {
        LaneLat::Top => PtrState::Top,
        LaneLat::Ptr(c) => PtrState::Ptr(c),
        LaneLat::Data | LaneLat::Mixed(_) => PtrState::Bottom,
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct VgprLat {
    default: LaneLat,
    lanes: BTreeMap<u32, LaneLat>,
}

impl VgprLat {
    fn top() -> Self {
        Self {
            default: LaneLat::Top,
            lanes: BTreeMap::new(),
        }
    }

    fn data() -> Self {
        Self {
            default: LaneLat::Data,
            lanes: BTreeMap::new(),
        }
    }

    fn get(&self, lane: u32) -> LaneLat {
        self.lanes.get(&lane).copied().unwrap_or(self.default)
    }

    fn set(&mut self, lane: u32, state: LaneLat) {
        if state == self.default {
            self.lanes.remove(&lane);
        } else {
            self.lanes.insert(lane, state);
        }
    }

    fn meet(&self, other: &Self) -> Self {
        let default = meet_lane(self.default, other.default);
        let mut lanes = BTreeMap::new();
        for &k in self.lanes.keys().chain(other.lanes.keys()) {
            let m = meet_lane(self.get(k), other.get(k));
            if m != default {
                lanes.insert(k, m);
            }
        }
        Self { default, lanes }
    }

    fn promote_all_ptr_to_mixed(&mut self) {
        for state in self.lanes.values_mut() {
            if let LaneLat::Ptr(c) = *state {
                *state = LaneLat::Mixed(c);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LaneConstLat {
    Top,
    Const(u32),
    Bottom,
}

fn meet_lane_const(a: LaneConstLat, b: LaneConstLat) -> LaneConstLat {
    match (a, b) {
        (LaneConstLat::Top, x) | (x, LaneConstLat::Top) => x,
        (LaneConstLat::Const(x), LaneConstLat::Const(y)) if x == y => LaneConstLat::Const(x),
        _ => LaneConstLat::Bottom,
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct VgprConstLat {
    default: LaneConstLat,
    lanes: BTreeMap<u32, LaneConstLat>,
}

impl VgprConstLat {
    fn top() -> Self {
        Self {
            default: LaneConstLat::Top,
            lanes: BTreeMap::new(),
        }
    }

    fn uniform(bits: u32) -> Self {
        Self {
            default: LaneConstLat::Const(bits),
            lanes: BTreeMap::new(),
        }
    }

    fn bottom() -> Self {
        Self {
            default: LaneConstLat::Bottom,
            lanes: BTreeMap::new(),
        }
    }

    fn get(&self, lane: u32) -> LaneConstLat {
        self.lanes.get(&lane).copied().unwrap_or(self.default)
    }

    fn set(&mut self, lane: u32, state: LaneConstLat) {
        if state == self.default {
            self.lanes.remove(&lane);
        } else {
            self.lanes.insert(lane, state);
        }
    }

    fn meet(&self, other: &Self) -> Self {
        let default = meet_lane_const(self.default, other.default);
        let mut lanes = BTreeMap::new();
        for &k in self.lanes.keys().chain(other.lanes.keys()) {
            let m = meet_lane_const(self.get(k), other.get(k));
            if m != default {
                lanes.insert(k, m);
            }
        }
        Self { default, lanes }
    }
}

/// Whether `reg`/`dst_val` is an ordinary scalar destination that may hold a
/// root pointer (not VCC, EXEC, M0, or a `Ty::Bool` mask value).
pub(in crate::spirv::emit_stage) fn is_ordinary_root_ptr_dst(
    reg: Reg,
    dst_val: Value,
    types: &HashMap<Value, Ty>,
) -> bool {
    matches!(
        reg,
        Reg::S(dst) if !is_vcc_reg(Reg::S(dst)) && !is_exec_reg(Reg::S(dst)) && dst != crate::ir::M0
    ) && types.get(&dst_val).copied().unwrap_or(Ty::U32) != Ty::Bool
}

/// Resolve a constant scalar lane index `c & (W - 1)` for `v_writelane_b32`
/// and `v_readlane_b32` from an inline constant, literal, NULL, or `const_u32`.
pub(in crate::spirv::emit_stage) fn resolve_const_lane(
    inst: &Inst,
    op: &Operand,
    const_u32: &HashMap<Value, u32>,
    wave64: bool,
) -> Option<u32> {
    let raw = inline_bits(op).or_else(|| match *op {
        Operand::Literal(bits) => Some(bits),
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        Operand::Scalar { code, dwords: 1 }
            if !is_vcc_reg(Reg::S(code)) && !is_exec_reg(Reg::S(code)) && code != crate::ir::M0 =>
        {
            inst.read(Reg::S(code))
                .and_then(|v| const_u32.get(&v).copied())
        }
        _ => None,
    })?;
    let mask = if wave64 { 63 } else { 31 };
    Some(raw & mask)
}

fn meet_ptr(a: PtrState, b: PtrState) -> PtrState {
    match (a, b) {
        (PtrState::Top, x) | (x, PtrState::Top) => x,
        (PtrState::Ptr(m1), PtrState::Ptr(m2)) if m1 == m2 => PtrState::Ptr(m1),
        _ => PtrState::Bottom,
    }
}

#[allow(clippy::too_many_arguments)]
fn augment_root_const_u32(
    program: &Program,
    consts: &mut HashMap<Value, u32>,
    uninit_entry_sgprs: &std::collections::HashSet<Value>,
    entry_preheader: bool,
    uses_exec: bool,
    lo_all_active: &std::collections::HashSet<Value>,
    hi_all_active: &std::collections::HashSet<Value>,
    helper_lanes: bool,
) {
    // A `v_mov_b32` under the entry `EXEC` (`collect_const_u32`), or under an
    // `EXEC` that counts as all active, does not write the helper lanes of a
    // Fragment shader, and a lane read may pick one of those. With
    // `helper_lanes` set, only a written lane carries a constant into a scalar.
    let is_ord = |reg: Reg| -> bool {
        matches!(reg, Reg::S(code) if !is_vcc_reg(reg) && !is_exec_reg(reg) && code != crate::ir::M0)
    };
    let read_s32 = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>| -> Option<u32> {
        inline_bits(&op).or_else(|| match op {
            Operand::Literal(bits) => Some(bits),
            Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
            Operand::Scalar { code, dwords: 1 } if is_ord(Reg::S(code)) => {
                inst.read(Reg::S(code)).and_then(|v| c.get(&v).copied())
            }
            _ => None,
        })
    };
    let read_v32 = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>| -> Option<u32> {
        read_s32(inst, op, c).or_else(|| match op {
            Operand::Vector { reg, dwords: 1 } => {
                inst.read(Reg::V(reg)).and_then(|v| c.get(&v).copied())
            }
            _ => None,
        })
    };
    let read_sval = |inst: &Inst, op: Operand| -> Option<Value> {
        match op {
            Operand::Scalar { code, dwords: 1 }
                if code != crate::gfx10::NULL && is_ord(Reg::S(code)) =>
            {
                inst.read(Reg::S(code))
            }
            _ => None,
        }
    };
    let read_half64 =
        |inst: &Inst, op: Operand, i: usize, c: &HashMap<Value, u32>| -> Option<u32> {
            if let Some((lo, hi)) = crate::spirv::wide::inline_int64(&op) {
                return Some(if i == 0 { lo } else { hi });
            }
            match op {
                Operand::Literal(bits) => Some(if i == 0 { bits } else { 0 }),
                Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
                Operand::Scalar { code, dwords: 2 }
                    if !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
                {
                    inst.read(Reg::S(code + i as u8))
                        .and_then(|v| c.get(&v).copied())
                }
                _ => None,
            }
        };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            if bi > 0 || entry_preheader {
                let is_entry = entry_preheader && bi == 0;
                for phi in &block.phis {
                    if !is_ord(phi.reg) {
                        continue;
                    }
                    let mut common: Option<u32> = None;
                    let mut saw_real = false;
                    let mut ok = !phi.args.is_empty();
                    if is_entry {
                        if let Some(Some(entry_val)) = program.entry_edge(bi, phi.reg) {
                            if let Some(&bits) = consts.get(&entry_val) {
                                saw_real = true;
                                common = Some(bits);
                            } else if uninit_entry_sgprs.contains(&entry_val) {
                                common = Some(0);
                            } else {
                                ok = false;
                            }
                        } else {
                            common = Some(0);
                        }
                    }
                    if !ok {
                        continue;
                    }
                    for &arg in &phi.args {
                        if arg == phi.value {
                            continue;
                        }
                        let bits = if let Some(&bits) = consts.get(&arg) {
                            saw_real = true;
                            bits
                        } else if uninit_entry_sgprs.contains(&arg) {
                            0
                        } else {
                            ok = false;
                            break;
                        };
                        match common {
                            None => common = Some(bits),
                            Some(prev) if prev == bits => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok
                        && saw_real
                        && let Some(bits) = common
                        && consts.insert(phi.value, bits) != Some(bits)
                    {
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let sources = operands(inst);
                if matches!(
                    name,
                    "s_mov_b64"
                        | "s_and_b64"
                        | "s_andn2_b64"
                        | "s_xor_b64"
                        | "s_or_b64"
                        | "s_cselect_b64"
                ) {
                    let writes: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|&(r, _)| r != Reg::Scc)
                        .collect();
                    // The trap-temporary codes and parked scalars hold
                    // values like any SGPR, as in the dword folds below.
                    if writes.len() != 2 || !writes.iter().all(|&(r, _)| is_ord(r)) {
                        continue;
                    }
                    if name == "s_mov_b64" {
                        if let Some(&src) = sources.first() {
                            for (i, &(_, dv)) in writes.iter().enumerate() {
                                if let Some(k) = read_half64(inst, src, i, consts)
                                    && consts.insert(dv, k) != Some(k)
                                {
                                    changed = true;
                                }
                            }
                        }
                        continue;
                    }
                    if sources.len() < 2
                        || mask_flag(&sources[0])
                        || mask_flag(&sources[1])
                        || mask_operand(&sources[0]).is_some()
                        || mask_operand(&sources[1]).is_some()
                    {
                        continue;
                    }
                    let pair_regs = |op: Operand| -> Option<(u8, u8)> {
                        match op {
                            Operand::Scalar { code, dwords: 2 }
                                if code != crate::gfx10::NULL
                                    && !is_exec_reg(Reg::S(code))
                                    && !is_vcc_reg(Reg::S(code)) =>
                            {
                                Some((code, code + 1))
                            }
                            _ => None,
                        }
                    };
                    let p0 = pair_regs(sources[0]);
                    let p1 = pair_regs(sources[1]);
                    for (i, &(_, dv)) in writes.iter().enumerate() {
                        let c0 = read_half64(inst, sources[0], i, consts);
                        let c1 = read_half64(inst, sources[1], i, consts);
                        let same_val = p0.zip(p1).is_some_and(|(a, b)| {
                            let ra = Reg::S(if i == 0 { a.0 } else { a.1 });
                            let rb = Reg::S(if i == 0 { b.0 } else { b.1 });
                            inst.read(ra)
                                .zip(inst.read(rb))
                                .is_some_and(|(v0, v1)| v0 == v1)
                        });
                        let k = match (c0, c1) {
                            (Some(a), Some(b)) => match name {
                                "s_and_b64" => Some(a & b),
                                "s_andn2_b64" => Some(a & !b),
                                "s_or_b64" => Some(a | b),
                                "s_xor_b64" => Some(a ^ b),
                                "s_cselect_b64" if a == b => Some(a),
                                _ => None,
                            },
                            _ => match name {
                                "s_and_b64" if c0 == Some(0) || c1 == Some(0) => Some(0),
                                "s_andn2_b64"
                                    if c0 == Some(0) || c1 == Some(u32::MAX) || same_val =>
                                {
                                    Some(0)
                                }
                                "s_or_b64" if c0 == Some(u32::MAX) || c1 == Some(u32::MAX) => {
                                    Some(u32::MAX)
                                }
                                "s_xor_b64" if same_val => Some(0),
                                "s_cselect_b64" if same_val => c0.or(c1),
                                _ => None,
                            },
                        };
                        if let Some(bits) = k
                            && consts.insert(dv, bits) != Some(bits)
                        {
                            changed = true;
                        }
                    }
                    continue;
                }
                let Some(&(dst_reg, dst_val)) = inst.writes.iter().find(|&&(r, _)| r != Reg::Scc)
                else {
                    continue;
                };
                if !is_ord(dst_reg) {
                    continue;
                }
                match name {
                    "s_mov_b32" if !sources.is_empty() => {
                        if let Some(k) = read_s32(inst, sources[0], consts)
                            && consts.insert(dst_val, k) != Some(k)
                        {
                            changed = true;
                        }
                    }
                    "v_readfirstlane_b32" if valu_plain_no_mods(inst) && !sources.is_empty() => {
                        let source = if helper_lanes {
                            read_s32(inst, sources[0], consts)
                        } else {
                            read_v32(inst, sources[0], consts)
                        };
                        if let Some(k) = source
                            && consts.insert(dst_val, k) != Some(k)
                        {
                            changed = true;
                        }
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" if !sources.is_empty() => {
                        if let Fields::Sop { dst: Some(d), .. } = &inst.fields
                            && let Some(bit) = read_s32(inst, sources[0], consts)
                            && let Some(old) = read_s32(inst, *d, consts)
                        {
                            let bit = bit & 31;
                            let k = if name == "s_bitset1_b32" {
                                old | (1u32 << bit)
                            } else {
                                old & !(1u32 << bit)
                            };
                            if consts.insert(dst_val, k) != Some(k) {
                                changed = true;
                            }
                        }
                    }
                    _ if sources.len() >= 2 => {
                        let c0 = read_s32(inst, sources[0], consts);
                        let c1 = read_s32(inst, sources[1], consts);
                        let same_val = read_sval(inst, sources[0])
                            .zip(read_sval(inst, sources[1]))
                            .is_some_and(|(v0, v1)| v0 == v1);
                        let folded = match (c0, c1) {
                            (Some(a), Some(b)) => match name {
                                "s_bfm_b32" => Some(
                                    ((1u32.wrapping_shl(a & 31)).wrapping_sub(1))
                                        .wrapping_shl(b & 31),
                                ),
                                "s_lshl_b32" => Some(a.wrapping_shl(b & 31)),
                                "s_lshr_b32" => Some(a.wrapping_shr(b & 31)),
                                "s_ashr_i32" => Some(((a as i32).wrapping_shr(b & 31)) as u32),
                                "s_bfe_u32" | "s_bfe_i32" => {
                                    let off = b & 31;
                                    let width = (b >> 16) & 0x7F;
                                    if width == 0 {
                                        Some(0)
                                    } else {
                                        let end = (off + width).min(32);
                                        let eff = end - off;
                                        let ls = 32 - end;
                                        let rs = 32 - eff;
                                        let top = a.wrapping_shl(ls);
                                        if name == "s_bfe_i32" {
                                            Some(((top as i32).wrapping_shr(rs)) as u32)
                                        } else {
                                            Some(top.wrapping_shr(rs))
                                        }
                                    }
                                }
                                "s_sub_u32" | "s_sub_i32" => Some(a.wrapping_sub(b)),
                                "s_mul_i32" => Some(a.wrapping_mul(b)),
                                "s_and_b32" => Some(a & b),
                                "s_andn2_b32" => Some(a & !b),
                                "s_or_b32" => Some(a | b),
                                "s_xor_b32" => Some(a ^ b),
                                "s_cselect_b32" if a == b => Some(a),
                                _ => None,
                            },
                            _ => match name {
                                "s_and_b32" | "s_mul_i32" if c0 == Some(0) || c1 == Some(0) => {
                                    Some(0)
                                }
                                "s_andn2_b32"
                                    if c0 == Some(0) || c1 == Some(u32::MAX) || same_val =>
                                {
                                    Some(0)
                                }
                                "s_or_b32" if c0 == Some(u32::MAX) || c1 == Some(u32::MAX) => {
                                    Some(u32::MAX)
                                }
                                "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" if c0 == Some(0) => {
                                    Some(0)
                                }
                                "s_bfe_u32" | "s_bfe_i32"
                                    if c0 == Some(0)
                                        || c1.is_some_and(|b| ((b >> 16) & 0x7F) == 0) =>
                                {
                                    Some(0)
                                }
                                "s_xor_b32" | "s_sub_u32" | "s_sub_i32" if same_val => Some(0),
                                "s_cselect_b32" if same_val => c0.or(c1),
                                _ => None,
                            },
                        };
                        if let Some(bits) = folded
                            && consts.insert(dst_val, bits) != Some(bits)
                        {
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        // Per-VGPR constant-lane lattice: run to fixpoint before committing any
        // `v_readlane_b32` or uniform all-active `v_mov_b32` result into
        // `consts` so speculative intermediate loop values can never leak into
        // `consts`.
        let mut vgpr_consts: HashMap<Value, VgprConstLat> = HashMap::new();
        for block in &program.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_)) {
                    vgpr_consts.insert(phi.value, VgprConstLat::top());
                }
            }
            for inst in &block.insts {
                match inst.name() {
                    "v_writelane_b32" => {
                        let sources = operands(inst);
                        if sources.len() < 2 {
                            continue;
                        }
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                        {
                            vgpr_consts.insert(*dst_val, VgprConstLat::top());
                        }
                    }
                    "v_mov_b32"
                        if !helper_lanes
                            && valu_plain_no_mods(inst)
                            && exec_is_all_active(
                                program,
                                inst,
                                uses_exec,
                                lo_all_active,
                                hi_all_active,
                            ) =>
                    {
                        if let [(Reg::V(_), dst_val)] = inst.writes.as_slice() {
                            vgpr_consts.insert(*dst_val, VgprConstLat::top());
                        }
                    }
                    _ => {}
                }
            }
        }
        let vgpr_state_of =
            |states: &HashMap<Value, VgprConstLat>, c: &HashMap<Value, u32>, value: Value| {
                if let Some(state) = states.get(&value) {
                    state.clone()
                } else if let Some(&bits) = c.get(&value)
                    && !helper_lanes
                {
                    VgprConstLat::uniform(bits)
                } else {
                    VgprConstLat::bottom()
                }
            };
        if !vgpr_consts.is_empty() {
            let mut lane_changed = true;
            while lane_changed {
                lane_changed = false;
                for (bi, block) in program.blocks.iter().enumerate() {
                    let is_entry = entry_preheader && bi == 0;
                    for phi in &block.phis {
                        if !matches!(phi.reg, Reg::V(_)) {
                            continue;
                        }
                        let mut next = VgprConstLat::top();
                        if is_entry {
                            let entry_state = program
                                .entry_edge(bi, phi.reg)
                                .flatten()
                                .map_or_else(VgprConstLat::bottom, |val| {
                                    vgpr_state_of(&vgpr_consts, consts, val)
                                });
                            next = next.meet(&entry_state);
                        }
                        for &arg in &phi.args {
                            let arg_state = vgpr_state_of(&vgpr_consts, consts, arg);
                            next = next.meet(&arg_state);
                        }
                        if next != vgpr_state_of(&vgpr_consts, consts, phi.value) {
                            vgpr_consts.insert(phi.value, next);
                            lane_changed = true;
                        }
                    }
                    for inst in &block.insts {
                        match inst.name() {
                            "v_writelane_b32" => {
                                let sources = operands(inst);
                                if sources.len() < 2 {
                                    continue;
                                }
                                let Some(&(Reg::V(dst_vgpr), dst_val)) =
                                    inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                                else {
                                    continue;
                                };
                                let mut next = inst
                                    .read(Reg::V(dst_vgpr))
                                    .map_or_else(VgprConstLat::bottom, |old| {
                                        vgpr_state_of(&vgpr_consts, consts, old)
                                    });
                                if let Some(k) =
                                    resolve_const_lane(inst, &sources[1], consts, program.wave64)
                                {
                                    let src_state = if valu_plain_no_mods(inst) {
                                        read_s32(inst, sources[0], consts)
                                            .map_or(LaneConstLat::Bottom, LaneConstLat::Const)
                                    } else {
                                        LaneConstLat::Bottom
                                    };
                                    next.set(k, src_state);
                                } else {
                                    // Dynamic lane index may overwrite any lane: demote all lanes.
                                    next = VgprConstLat::bottom();
                                }
                                if next != vgpr_state_of(&vgpr_consts, consts, dst_val) {
                                    vgpr_consts.insert(dst_val, next);
                                    lane_changed = true;
                                }
                            }
                            "v_mov_b32"
                                if !helper_lanes
                                    && valu_plain_no_mods(inst)
                                    && exec_is_all_active(
                                        program,
                                        inst,
                                        uses_exec,
                                        lo_all_active,
                                        hi_all_active,
                                    ) =>
                            {
                                let [(Reg::V(_), dst_val)] = inst.writes.as_slice() else {
                                    continue;
                                };
                                let next = operands(inst).first().copied().map_or_else(
                                    VgprConstLat::bottom,
                                    |src| match src {
                                        Operand::Vector { reg, dwords: 1 } => inst
                                            .read(Reg::V(reg))
                                            .map_or_else(VgprConstLat::bottom, |sv| {
                                                let st = vgpr_state_of(&vgpr_consts, consts, sv);
                                                match st.default {
                                                    LaneConstLat::Top => VgprConstLat::top(),
                                                    LaneConstLat::Const(bits)
                                                        if st.lanes.is_empty() =>
                                                    {
                                                        VgprConstLat::uniform(bits)
                                                    }
                                                    _ => VgprConstLat::bottom(),
                                                }
                                            }),
                                        _ => read_s32(inst, src, consts).map_or_else(
                                            VgprConstLat::bottom,
                                            VgprConstLat::uniform,
                                        ),
                                    },
                                );
                                if next != vgpr_state_of(&vgpr_consts, consts, *dst_val) {
                                    vgpr_consts.insert(*dst_val, next);
                                    lane_changed = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let mut pending: Vec<(Value, u32)> = Vec::new();
        for (&val, lat) in &vgpr_consts {
            if let LaneConstLat::Const(bits) = lat.default
                && lat.lanes.is_empty()
            {
                pending.push((val, bits));
            }
        }
        for block in &program.blocks {
            for inst in &block.insts {
                if inst.name() != "v_readlane_b32" || !valu_plain_no_mods(inst) {
                    continue;
                }
                let sources = operands(inst);
                if sources.len() < 2 {
                    continue;
                }
                let Some(k) = resolve_const_lane(inst, &sources[1], consts, program.wave64) else {
                    continue;
                };
                let Operand::Vector { reg, dwords: 1 } = sources[0] else {
                    continue;
                };
                let Some(src_val) = inst.read(Reg::V(reg)) else {
                    continue;
                };
                let [(dst_reg, dst_val)] = inst.writes.as_slice() else {
                    continue;
                };
                if !is_ord(*dst_reg) {
                    continue;
                }
                if let LaneConstLat::Const(bits) =
                    vgpr_state_of(&vgpr_consts, consts, src_val).get(k)
                {
                    pending.push((*dst_val, bits));
                }
            }
        }
        for (dst_val, bits) in pending {
            if consts.insert(dst_val, bits) != Some(bits) {
                changed = true;
            }
        }
    }
}

/// Propagate root-block pointers (the 1-SGPR 32-bit table pointers
/// `TablePtr32`/`SamplerTablePtr32` and the heap roots of RFC 0013) across
/// `s_mov_b32`, ordinary-destination `s_mov_b64`, uniform scalar phis, and
/// constant-lane `v_writelane_b32` / `v_readlane_b32` SGPR spills (including
/// VGPR phis) via an optimistic combined scalar+lane lattice, and collect
/// constant SGPR/VGPR values via `collect_const_u32`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn analyze_root_ptrs(
    program: &Program,
    sgprs: &[(u8, Value, PushSource)],
    uninit_entry_sgprs: &std::collections::HashSet<Value>,
    types: &HashMap<Value, Ty>,
    entry_preheader: bool,
    uses_exec: bool,
    lo_all_active: &std::collections::HashSet<Value>,
    hi_all_active: &std::collections::HashSet<Value>,
    helper_lanes: bool,
) -> (HashMap<Value, PtrClass>, VgprLanePtrs, HashMap<Value, u32>) {
    let mut ptr_state: HashMap<Value, PtrState> = HashMap::new();
    let mut vgpr_state: HashMap<Value, VgprLat> = HashMap::new();
    let mut const_u32 = collect_const_u32(program, uses_exec);
    augment_root_const_u32(
        program,
        &mut const_u32,
        uninit_entry_sgprs,
        entry_preheader,
        uses_exec,
        lo_all_active,
        hi_all_active,
        helper_lanes,
    );
    for &(_, value, source) in sgprs {
        let class = match source {
            PushSource::TablePtr { member_index } => PtrClass::Table(member_index),
            PushSource::HeapPtr { member_index } => PtrClass::Heap(member_index),
            PushSource::HeapHi { member_index } => PtrClass::HeapHi(member_index),
            PushSource::Scalar { .. }
            | PushSource::Extract { .. }
            | PushSource::StaticSampler { .. } => continue,
        };
        ptr_state.insert(value, PtrState::Ptr(class));
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) {
                vgpr_state.insert(phi.value, VgprLat::top());
            } else {
                ptr_state.insert(phi.value, PtrState::Top);
            }
        }
        for inst in &block.insts {
            match inst.name() {
                "s_mov_b32" => {
                    let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() else {
                        continue;
                    };
                    if is_vcc_reg(Reg::S(*dst))
                        || is_exec_reg(Reg::S(*dst))
                        || *dst == crate::ir::M0
                    {
                        continue;
                    }
                    if let Some(Operand::Scalar { code, .. }) = operands(inst).first().copied()
                        && inst.read(Reg::S(code)).is_some()
                    {
                        ptr_state.insert(*dst_val, PtrState::Top);
                    }
                }
                "s_mov_b64" => {
                    let data: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|&(reg, _)| reg != Reg::Scc)
                        .collect();
                    if data.len() != 2
                        || !data
                            .iter()
                            .all(|&(reg, dst_val)| is_ordinary_root_ptr_dst(reg, dst_val, types))
                    {
                        continue;
                    }
                    if let Some(Operand::Scalar { code, dwords: 2 }) =
                        operands(inst).first().copied()
                        && code != crate::gfx10::NULL
                        && !is_exec_reg(Reg::S(code))
                        && code != crate::ir::VCC + 1
                        && let Some(hi) = code.checked_add(1)
                        && !is_exec_reg(Reg::S(hi))
                    {
                        for (src_code, &(_, dst_val)) in [code, hi].into_iter().zip(&data) {
                            if inst.read(Reg::S(src_code)).is_some() {
                                ptr_state.insert(dst_val, PtrState::Top);
                            }
                        }
                    }
                }
                "v_readlane_b32" => {
                    let sources = operands(inst);
                    if sources.len() < 2
                        || resolve_const_lane(inst, &sources[1], &const_u32, program.wave64)
                            .is_none()
                    {
                        continue;
                    }
                    let Operand::Vector { reg, dwords: 1 } = sources[0] else {
                        continue;
                    };
                    if inst.read(Reg::V(reg)).is_none() {
                        continue;
                    }
                    let [(dst_reg, dst_val)] = inst.writes.as_slice() else {
                        continue;
                    };
                    if is_ordinary_root_ptr_dst(*dst_reg, *dst_val, types) {
                        ptr_state.insert(*dst_val, PtrState::Top);
                    }
                }
                "v_writelane_b32" => {
                    let sources = operands(inst);
                    if sources.len() < 2 {
                        continue;
                    }
                    if let Some((_, dst_val)) =
                        inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                    {
                        vgpr_state.insert(*dst_val, VgprLat::top());
                    }
                }
                _ => {}
            }
        }
    }

    let state_of = |states: &HashMap<Value, PtrState>, value: Value| {
        states.get(&value).copied().unwrap_or(PtrState::Bottom)
    };
    let vgpr_state_of = |states: &HashMap<Value, VgprLat>, value: Value| {
        states.get(&value).cloned().unwrap_or_else(VgprLat::data)
    };
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for inst in &block.insts {
                match inst.name() {
                    "s_mov_b32" => {
                        let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() else {
                            continue;
                        };
                        if is_vcc_reg(Reg::S(*dst))
                            || is_exec_reg(Reg::S(*dst))
                            || *dst == crate::ir::M0
                        {
                            continue;
                        }
                        let Some(Operand::Scalar { code, .. }) = operands(inst).first().copied()
                        else {
                            continue;
                        };
                        if let Some(src_val) = inst.read(Reg::S(code)) {
                            let next = state_of(&ptr_state, src_val);
                            if next != state_of(&ptr_state, *dst_val) {
                                ptr_state.insert(*dst_val, next);
                                changed = true;
                            }
                        }
                    }
                    "s_mov_b64" => {
                        let data: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|&(reg, _)| reg != Reg::Scc)
                            .collect();
                        if data.len() != 2
                            || !data.iter().all(|&(reg, dst_val)| {
                                is_ordinary_root_ptr_dst(reg, dst_val, types)
                            })
                        {
                            continue;
                        }
                        let Some(Operand::Scalar { code, dwords: 2 }) =
                            operands(inst).first().copied()
                        else {
                            continue;
                        };
                        if code == crate::gfx10::NULL
                            || is_exec_reg(Reg::S(code))
                            || code == crate::ir::VCC + 1
                        {
                            continue;
                        }
                        let Some(hi) = code.checked_add(1) else {
                            continue;
                        };
                        if is_exec_reg(Reg::S(hi)) {
                            continue;
                        }
                        for (src_code, &(_, dst_val)) in [code, hi].into_iter().zip(&data) {
                            if let Some(src_val) = inst.read(Reg::S(src_code)) {
                                let next = state_of(&ptr_state, src_val);
                                if next != state_of(&ptr_state, dst_val) {
                                    ptr_state.insert(dst_val, next);
                                    changed = true;
                                }
                            }
                        }
                    }
                    "v_writelane_b32" => {
                        let sources = operands(inst);
                        if sources.len() < 2 {
                            continue;
                        }
                        let Some(&(Reg::V(dst_vgpr), dst_val)) =
                            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                        else {
                            continue;
                        };
                        let mut next = inst
                            .read(Reg::V(dst_vgpr))
                            .map_or_else(VgprLat::data, |old| vgpr_state_of(&vgpr_state, old));
                        if let Some(k) =
                            resolve_const_lane(inst, &sources[1], &const_u32, program.wave64)
                        {
                            let src_state = match sources[0] {
                                Operand::Scalar { code, dwords: 1 } => {
                                    inst.read(Reg::S(code)).map_or(LaneLat::Data, |sv| {
                                        ptr_to_lane(state_of(&ptr_state, sv))
                                    })
                                }
                                _ => LaneLat::Data,
                            };
                            next.set(k, src_state);
                        } else {
                            // Dynamic lane index: preserve and taint any live
                            // pointer provenance so downstream reads fail closed.
                            next.promote_all_ptr_to_mixed();
                        }
                        if next != vgpr_state_of(&vgpr_state, dst_val) {
                            vgpr_state.insert(dst_val, next);
                            changed = true;
                        }
                    }
                    "v_readlane_b32" => {
                        let sources = operands(inst);
                        if sources.len() < 2 {
                            continue;
                        }
                        let Some(k) =
                            resolve_const_lane(inst, &sources[1], &const_u32, program.wave64)
                        else {
                            continue;
                        };
                        let Operand::Vector { reg, dwords: 1 } = sources[0] else {
                            continue;
                        };
                        let Some(src_val) = inst.read(Reg::V(reg)) else {
                            continue;
                        };
                        let [(dst_reg, dst_val)] = inst.writes.as_slice() else {
                            continue;
                        };
                        if !is_ordinary_root_ptr_dst(*dst_reg, *dst_val, types) {
                            continue;
                        }
                        let next = lane_to_ptr(vgpr_state_of(&vgpr_state, src_val).get(k));
                        if next != state_of(&ptr_state, *dst_val) {
                            ptr_state.insert(*dst_val, next);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            let is_entry = entry_preheader && std::ptr::eq(block, &program.blocks[0]);
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_)) {
                    let mut next = VgprLat::top();
                    if is_entry {
                        let entry_state = program
                            .entry_edge(0, phi.reg)
                            .flatten()
                            .map_or_else(VgprLat::data, |val| vgpr_state_of(&vgpr_state, val));
                        next = next.meet(&entry_state);
                    }
                    for &arg in &phi.args {
                        let arg_state = vgpr_state_of(&vgpr_state, arg);
                        next = next.meet(&arg_state);
                    }
                    if next != vgpr_state_of(&vgpr_state, phi.value) {
                        vgpr_state.insert(phi.value, next);
                        changed = true;
                    }
                } else {
                    let mut next = PtrState::Top;
                    if is_entry {
                        let entry_state = program
                            .inputs
                            .iter()
                            .find(|(reg, _)| *reg == phi.reg)
                            .map_or(PtrState::Bottom, |&(_, val)| state_of(&ptr_state, val));
                        next = meet_ptr(next, entry_state);
                    }
                    for &arg in &phi.args {
                        next = meet_ptr(next, state_of(&ptr_state, arg));
                    }
                    if next != state_of(&ptr_state, phi.value) {
                        ptr_state.insert(phi.value, next);
                        changed = true;
                    }
                }
            }
        }
    }
    let root_ptrs = ptr_state
        .into_iter()
        .filter_map(|(value, state)| match state {
            PtrState::Ptr(class) => Some((value, class)),
            PtrState::Top | PtrState::Bottom => None,
        })
        .collect();
    let vgpr_lane_ptrs = vgpr_state
        .into_iter()
        .filter_map(|(value, lat)| {
            debug_assert!(matches!(lat.default, LaneLat::Top | LaneLat::Data));
            let lanes: BTreeMap<u32, LanePtrState> = lat
                .lanes
                .into_iter()
                .filter_map(|(k, s)| match s {
                    LaneLat::Ptr(c) => Some((k, LanePtrState::Ptr(c))),
                    LaneLat::Mixed(c) => Some((k, LanePtrState::Mixed(c))),
                    LaneLat::Top | LaneLat::Data => None,
                })
                .collect();
            (!lanes.is_empty()).then_some((value, lanes))
        })
        .collect();
    (root_ptrs, vgpr_lane_ptrs, const_u32)
}
