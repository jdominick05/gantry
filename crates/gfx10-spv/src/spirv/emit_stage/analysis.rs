use super::*;

pub(super) fn is_root_ptr_arithmetic(name: &str) -> bool {
    alu_spec(name).is_some()
        || compare_spec(name).is_some()
        || crate::spirv::half::is_half_op(name)
        || crate::spirv::wide::is_wide_op(name)
        || matches!(
            name,
            "v_cndmask_b32"
                | "s_cselect_b32"
                | "s_cselect_b64"
                | "v_fmac_f32"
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
        || name.starts_with("s_bitset")
}

/// What a root-block pointer value is: a descriptor-table base, the low SGPR
/// of a heap root (RFC 0013 section 6.3) or the high SGPR of a two-SGPR heap
/// root. The payload is the push-block member the pointer was resolved to.
/// A class is never mixed with another: a phi that meets two classes is not a
/// pointer, and a pointer on a phi that is not one is refused as data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PtrClass {
    Table(usize),
    Heap(usize),
    HeapHi(usize),
}

impl PtrClass {
    /// The refusal for a read that is not a pointer use.
    pub(super) fn read_as_data(self) -> &'static str {
        match self {
            PtrClass::Table(_) => "table pointer read as data",
            PtrClass::Heap(_) | PtrClass::HeapHi(_) => "heap pointer read as data",
        }
    }

    /// The refusal for arithmetic, a compare or a register offset.
    pub(super) fn arithmetic(self) -> &'static str {
        match self {
            PtrClass::Table(_) => "table pointer arithmetic",
            PtrClass::Heap(_) | PtrClass::HeapHi(_) => "heap pointer arithmetic",
        }
    }

    /// The refusal for a pair whose high dword is not a program constant.
    pub(super) fn high_word(self) -> &'static str {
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
pub(super) enum LanePtrState {
    Ptr(PtrClass),
    Mixed(PtrClass),
}

impl LanePtrState {
    pub(super) fn class(self) -> PtrClass {
        match self {
            LanePtrState::Ptr(c) | LanePtrState::Mixed(c) => c,
        }
    }
}

pub(super) type VgprLanePtrs = HashMap<Value, BTreeMap<u32, LanePtrState>>;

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
pub(super) fn is_ordinary_root_ptr_dst(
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
pub(super) fn resolve_const_lane(
    inst: &Inst,
    op: &Operand,
    const_u32: &HashMap<Value, u32>,
    wave64: bool,
) -> Option<u32> {
    let raw = inline_bits(op).or_else(|| match *op {
        Operand::Literal(bits) => Some(bits),
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        Operand::Scalar { code, dwords: 1 }
            if !is_vcc_reg(Reg::S(code))
                && !is_exec_reg(Reg::S(code))
                && code != crate::ir::M0 =>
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

/// #372: a static sampler's SGPR group may be read only as the exact
/// sampler operand of an image instruction. An image operand that overlaps
/// a group without being it is partly static and partly dynamic
/// (`"static sampler partially bound"`); any other read of a group SGPR —
/// an ALU operand, a copy, a T# operand, an address — is
/// `"static sampler read"`. The exemption is per operand, not per
/// instruction: an image instruction whose sampler operand is a bound
/// group still refuses when its other scalar operands (the T# `rsrc`, an
/// address operand) intersect any bound group, even the same one. Writes
/// are unrestricted: the image instruction ignores the group's values
/// entirely.
pub(super) fn check_static_sampler_reads(
    program: &Program,
    groups: &BTreeMap<u8, (usize, u32)>,
) -> Result<(), ShaderError> {
    if groups.is_empty() {
        return Ok(());
    }
    let base_of = |code: u8| -> Option<u8> {
        groups
            .keys()
            .copied()
            .find(|&base| code >= base && code < base + 4)
    };
    for block in &program.blocks {
        for inst in &block.insts {
            let sampler_base = match &inst.fields {
                Fields::Image {
                    sampler: Some(Operand::Scalar { code, dwords: 4 }),
                    ..
                } => Some(*code),
                _ => None,
            };
            if let Some(code) = sampler_base {
                let hits = (0..4u8)
                    .filter_map(|i| code.checked_add(i))
                    .filter(|c| base_of(*c).is_some())
                    .count();
                if hits > 0 && !(hits == 4 && groups.contains_key(&code)) {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: "static sampler partially bound",
                    });
                }
            }
            // The exemption above is for the sampler operand only: the
            // instruction's other scalar operands (the T# `rsrc` with its
            // dword count, and any scalar address operand) must not touch
            // a bound group either — including the sampler's own group,
            // whose placeholder values are not a T#.
            let other_scalar_intersects = |operand: &Operand| match operand {
                Operand::Scalar { code, dwords } => {
                    (0..*dwords).any(|i| code.checked_add(i).is_some_and(|c| base_of(c).is_some()))
                }
                _ => false,
            };
            if let Fields::Image { addr, rsrc, .. } = &inst.fields {
                if other_scalar_intersects(rsrc)
                    || addr.iter().any(|operand| other_scalar_intersects(operand))
                {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: "static sampler read",
                    });
                }
            }
            for &(reg, _) in &inst.reads {
                if let Reg::S(code) = reg
                    && let Some(base) = base_of(code)
                    && sampler_base != Some(base)
                {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: "static sampler read",
                    });
                }
            }
        }
    }
    Ok(())
}

fn augment_root_const_u32(
    program: &Program,
    consts: &mut HashMap<Value, u32>,
    uninit_entry_sgprs: &std::collections::HashSet<Value>,
    entry_preheader: bool,
) {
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
            if bi > 0 {
                for phi in &block.phis {
                    if !is_ord(phi.reg) {
                        continue;
                    }
                    let mut common: Option<u32> = None;
                    let mut saw_real = false;
                    let mut ok = !phi.args.is_empty();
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
                    if writes.len() != 2
                        || !writes
                            .iter()
                            .all(|&(r, _)| matches!(r, Reg::S(c) if c < crate::ir::VCC))
                    {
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
                                "s_xor_b64" if same_val => Some(0),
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
                        if let Some(k) = read_v32(inst, sources[0], consts)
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
                                "s_xor_b32" | "s_sub_u32" | "s_sub_i32" if same_val => Some(0),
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
        // `v_readlane_b32` result into `consts` so speculative intermediate loop
        // values can never leak into `consts`.
        let mut vgpr_consts: HashMap<Value, VgprConstLat> = HashMap::new();
        for block in &program.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_)) {
                    vgpr_consts.insert(phi.value, VgprConstLat::top());
                }
            }
            for inst in &block.insts {
                if inst.name() == "v_writelane_b32" {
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
            }
        }
        let vgpr_state_of = |states: &HashMap<Value, VgprConstLat>,
                             c: &HashMap<Value, u32>,
                             value: Value| {
            if let Some(state) = states.get(&value) {
                state.clone()
            } else if let Some(&bits) = c.get(&value) {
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
                                .inputs
                                .iter()
                                .find(|(reg, _)| *reg == phi.reg)
                                .map_or_else(VgprConstLat::bottom, |&(_, val)| {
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
                        if inst.name() != "v_writelane_b32" {
                            continue;
                        }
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
                }
            }
        }
        let mut pending: Vec<(Value, u32)> = Vec::new();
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
pub(super) fn analyze_root_ptrs(
    program: &Program,
    sgprs: &[(u8, Value, PushSource)],
    uninit_entry_sgprs: &std::collections::HashSet<Value>,
    types: &HashMap<Value, Ty>,
    entry_preheader: bool,
    uses_exec: bool,
) -> (HashMap<Value, PtrClass>, VgprLanePtrs, HashMap<Value, u32>) {
    let mut ptr_state: HashMap<Value, PtrState> = HashMap::new();
    let mut vgpr_state: HashMap<Value, VgprLat> = HashMap::new();
    let mut const_u32 = collect_const_u32(program, uses_exec);
    augment_root_const_u32(program, &mut const_u32, uninit_entry_sgprs, entry_preheader);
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
                                Operand::Scalar { code, dwords: 1 } => inst
                                    .read(Reg::S(code))
                                    .map_or(LaneLat::Data, |sv| {
                                        ptr_to_lane(state_of(&ptr_state, sv))
                                    }),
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
                            .inputs
                            .iter()
                            .find(|(reg, _)| *reg == phi.reg)
                            .map_or_else(VgprLat::data, |&(_, val)| {
                                vgpr_state_of(&vgpr_state, val)
                            });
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScratchRange {
    Bounded(u32, u32),
    Unbounded,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeLookup {
    Pending,
    Known(ScratchRange),
}

fn union_scratch_range(a: ScratchRange, b: ScratchRange) -> ScratchRange {
    match (a, b) {
        (ScratchRange::Bounded(a0, a1), ScratchRange::Bounded(b0, b1)) => {
            ScratchRange::Bounded(a0.min(b0), a1.max(b1))
        }
        _ => ScratchRange::Unbounded,
    }
}

fn join_range_lookup(a: RangeLookup, b: RangeLookup) -> RangeLookup {
    match (a, b) {
        (RangeLookup::Known(ScratchRange::Unbounded), _)
        | (_, RangeLookup::Known(ScratchRange::Unbounded)) => {
            RangeLookup::Known(ScratchRange::Unbounded)
        }
        (RangeLookup::Pending, _) | (_, RangeLookup::Pending) => RangeLookup::Pending,
        (RangeLookup::Known(ra), RangeLookup::Known(rb)) => {
            RangeLookup::Known(union_scratch_range(ra, rb))
        }
    }
}

fn record_range(
    ranges: &mut HashMap<Value, ScratchRange>,
    val: Value,
    next: ScratchRange,
    widen: bool,
    changed: &mut bool,
) {
    let prev = ranges.get(&val).copied();
    let merged = match prev {
        Some(p) => {
            let u = union_scratch_range(p, next);
            if widen && u != p {
                ScratchRange::Unbounded
            } else {
                u
            }
        }
        None => next,
    };
    if prev != Some(merged) {
        ranges.insert(val, merged);
        *changed = true;
    }
}

pub(in crate::spirv) fn valu_plain_no_mods(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.sdwa.is_none()
                && v.dpp.is_none()
                && v.abs == 0
                && v.neg == 0
                && !v.clamp
                && v.omod == 0
                && v.opsel == 0
                && v.opsel_hi == 0
                && v.neg_hi == 0
        }
        _ => true,
    }
}

/// Augments `wqm.all_active` with `saveexec` saved masks and restored
/// `EXEC` / saved-mask values (`s_mov_b64`, `s_or_b64`, `s_and_b64`, and `_b32`
/// forms), returning `(lo, hi)` where `lo` holds all-ones low mask dwords
/// (excluding `mask_high`, `EXEC + 1`, and `VCC + 1`) and `hi` (populated only
/// in `wave64`) holds all-ones high mask dwords (`EXEC_HI` and high pair
/// dwords). Kept separate from `wqm.all_active` so `record_exp` / `exp_inst`
/// demote lowering stays untouched.
pub(super) fn augment_all_active(
    program: &Program,
    base: &std::collections::HashSet<Value>,
    mask_high: &std::collections::HashSet<Value>,
    entry_preheader: bool,
) -> (
    std::collections::HashSet<Value>,
    std::collections::HashSet<Value>,
) {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let vcc_hi = Reg::S(crate::ir::VCC + 1);
    let is_high_reg = |reg: Reg| reg == exec_hi || reg == vcc_hi;
    let mut high_values = mask_high.clone();
    for &(reg, val) in &program.inputs {
        if is_high_reg(reg) {
            high_values.insert(val);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if is_high_reg(phi.reg) {
                high_values.insert(phi.value);
            }
        }
        for inst in &block.insts {
            for &(reg, val) in &inst.writes {
                if is_high_reg(reg) {
                    high_values.insert(val);
                }
            }
        }
    }
    let mut all_active: std::collections::HashSet<Value> = base
        .iter()
        .copied()
        .filter(|v| !high_values.contains(v))
        .collect();
    let mut hi_all_active: std::collections::HashSet<Value> = if program.wave64 {
        base.iter()
            .copied()
            .filter(|v| high_values.contains(v))
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    while {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                let entry_in_lo = entry_preheader
                    && bi == 0
                    && program
                        .inputs
                        .iter()
                        .any(|(r, v)| *r == phi.reg && all_active.contains(v));
                if matches!(phi.reg, Reg::S(c) if c != crate::ir::M0)
                    && phi.reg != Reg::Scc
                    && !is_high_reg(phi.reg)
                    && !high_values.contains(&phi.value)
                    && (!entry_preheader || bi != 0 || entry_in_lo)
                    && !phi.args.is_empty()
                    && phi.args.iter().all(|a| {
                        *a == phi.value || (!high_values.contains(a) && all_active.contains(a))
                    })
                {
                    changed |= all_active.insert(phi.value);
                }
                if program.wave64
                    && matches!(phi.reg, Reg::S(c) if c != crate::ir::M0)
                    && phi.reg != Reg::Scc
                    && (is_high_reg(phi.reg) || high_values.contains(&phi.value))
                {
                    let entry_in_hi = entry_preheader
                        && bi == 0
                        && program
                            .inputs
                            .iter()
                            .any(|(r, v)| *r == phi.reg && hi_all_active.contains(v));
                    if (!entry_preheader || bi != 0 || entry_in_hi)
                        && !phi.args.is_empty()
                        && phi
                            .args
                            .iter()
                            .all(|a| *a == phi.value || hi_all_active.contains(a))
                    {
                        changed |= hi_all_active.insert(phi.value);
                    }
                }
            }
        }
        for inst in program.blocks.iter().flat_map(|b| &b.insts) {
            let name = inst.name();
            let src = match &inst.fields {
                Fields::Sop { src, .. } => src,
                _ => continue,
            };
            let in_set = |set: &std::collections::HashSet<Value>, op: &Operand| match *op {
                Operand::Scalar { code, .. } => {
                    let reg = Reg::S(code);
                    !is_high_reg(reg)
                        && inst
                            .read(reg)
                            .is_some_and(|v| !high_values.contains(&v) && set.contains(&v))
                }
                _ => false,
            };
            let in_lo_mask =
                |set: &std::collections::HashSet<Value>, op: &Operand, is_b32: bool| {
                    in_set(set, op)
                        || matches!(*op, Operand::Const(193))
                        || (is_b32 && matches!(*op, Operand::Literal(u32::MAX)))
                };
            let in_hi =
                |hi: &std::collections::HashSet<Value>, op: &Operand, is_b32: bool| -> bool {
                    match *op {
                        Operand::Const(193) => true,
                        Operand::Literal(u32::MAX) => is_b32,
                        Operand::Scalar { code, dwords: 2 } => {
                            inst.read(Reg::S(code + 1)).is_some_and(|v| hi.contains(&v))
                        }
                        Operand::Scalar { code, dwords: 1 } => {
                            inst.read(Reg::S(code)).is_some_and(|v| hi.contains(&v))
                        }
                        _ => false,
                    }
                };
            let insert_low_saved = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .find(|&&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc)
                    .is_some_and(|&(reg, val)| {
                        !is_high_reg(reg) && !high_values.contains(&val) && set.insert(val)
                    })
            };
            let insert_high_saved = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .filter(|&&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc)
                    .nth(1)
                    .is_some_and(|&(_, val)| set.insert(val))
            };
            let insert_low_dst = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .find(|&&(reg, _)| reg != Reg::Scc)
                    .is_some_and(|&(reg, val)| {
                        !is_high_reg(reg) && !high_values.contains(&val) && set.insert(val)
                    })
            };
            let insert_high_dst = |set: &mut std::collections::HashSet<Value>| -> bool {
                let mut writes = inst.writes.iter().filter(|&&(reg, _)| reg != Reg::Scc);
                let first = writes.next();
                let second = writes.next();
                if let Some(&(_, val)) = second {
                    set.insert(val)
                } else if let Some(&(reg, val)) = first
                    && (reg == exec_hi || high_values.contains(&val))
                {
                    set.insert(val)
                } else {
                    false
                }
            };
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                let old_lo = inst.read(exec_lo).is_some_and(|v| all_active.contains(&v));
                let old_hi = !program.wave64
                    || inst
                        .read(exec_hi)
                        .is_some_and(|v| hi_all_active.contains(&v));
                let old_all = old_lo && old_hi;
                if old_all {
                    changed |= insert_low_saved(&mut all_active);
                    if program.wave64 && !is_b32 {
                        changed |= insert_high_saved(&mut hi_all_active);
                    }
                }
                let src_all = src.first().is_some_and(|s| {
                    in_lo_mask(&all_active, s, is_b32)
                        && (!program.wave64 || is_b32 || in_hi(&hi_all_active, s, false))
                });
                let new_exec_all = match op {
                    crate::spirv::exec::SaveExecOp::Or => old_all || src_all,
                    crate::spirv::exec::SaveExecOp::And => old_all && src_all,
                    crate::spirv::exec::SaveExecOp::OrN2 => src_all,
                    crate::spirv::exec::SaveExecOp::Xor
                    | crate::spirv::exec::SaveExecOp::AndN2
                    | crate::spirv::exec::SaveExecOp::Nand
                    | crate::spirv::exec::SaveExecOp::Nor
                    | crate::spirv::exec::SaveExecOp::Xnor
                    | crate::spirv::exec::SaveExecOp::AndN1
                    | crate::spirv::exec::SaveExecOp::OrN1 => false,
                };
                if new_exec_all {
                    for &(reg, val) in &inst.writes {
                        if reg == exec_lo && !high_values.contains(&val) {
                            changed |= all_active.insert(val);
                        } else if program.wave64 && !is_b32 && reg == exec_hi {
                            changed |= hi_all_active.insert(val);
                        }
                    }
                }
                continue;
            }
            match name {
                "s_mov_b64" => {
                    if src.first().is_some_and(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.first().is_some_and(|s| in_hi(&hi_all_active, s, false))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_mov_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.first().is_some_and(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.first().is_some_and(|s| in_hi(&hi_all_active, s, true))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_or_b64" => {
                    if src.iter().any(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.iter().any(|s| in_hi(&hi_all_active, s, false)) {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_or_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.iter().any(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.iter().any(|s| in_hi(&hi_all_active, s, true)) {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_and_b64" => {
                    if src.len() >= 2 && src[..2].iter().all(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.len() >= 2
                        && src[..2].iter().all(|s| in_hi(&hi_all_active, s, false))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_and_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.len() >= 2
                        && src[..2].iter().all(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.len() >= 2
                        && src[..2].iter().all(|s| in_hi(&hi_all_active, s, true))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                _ => {}
            }
        }
        changed
    } {}
    (all_active, hi_all_active)
}

fn analyze_exec_all_active(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    is_graphics: bool,
) -> std::collections::HashSet<Value> {
    let mut all_active = std::collections::HashSet::new();
    if !uses_exec {
        return all_active;
    }
    let is_plain_scalar_phi =
        |reg: Reg| matches!(reg, Reg::S(c) if !is_vcc_reg(Reg::S(c)) && c != crate::ir::M0);
    for &(reg, val) in &program.inputs {
        if is_exec_reg(reg) {
            all_active.insert(val);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if is_plain_scalar_phi(phi.reg) {
                all_active.insert(phi.value);
            }
        }
        for inst in &block.insts {
            let name = inst.name();
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                for &(reg, val) in &inst.writes {
                    if reg == Reg::Scc {
                        continue;
                    }
                    let seed = if is_exec_reg(reg) {
                        matches!(
                            op,
                            crate::spirv::exec::SaveExecOp::Or
                                | crate::spirv::exec::SaveExecOp::OrN2
                        )
                    } else {
                        true
                    };
                    if seed {
                        all_active.insert(val);
                    }
                }
            } else if matches!(name, "s_mov_b64" | "s_or_b64") {
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        all_active.insert(val);
                    }
                }
            }
        }
    }

    // An integer pair source (#379) is not all-active however uniform its
    // dword is: bit `lane` of it varies by lane. Only a boolean (mask)
    // dword can carry the all-active property into an `s_mov_b64`/`s_or_b64`
    // result.
    let mask_high = mask_high_values(program, is_graphics);
    let types = value_types(
        program,
        &std::collections::HashSet::new(),
        is_graphics,
        &mask_high,
    );
    let scalar_all_active =
        |active: &std::collections::HashSet<Value>, inst: &Inst, op: Operand| -> bool {
            match op {
                Operand::Scalar { code, dwords } => {
                    let lo_ok = inst
                        .read(Reg::S(code))
                        .is_some_and(|v| active.contains(&v) && types.get(&v) == Some(&Ty::Bool));
                    let hi_ok = dwords < 2
                        || !program.wave64
                        || inst.read(Reg::S(code + 1)).is_some_and(|v| {
                            active.contains(&v) && types.get(&v) == Some(&Ty::Bool)
                        });
                    lo_ok && hi_ok
                }
                _ => false,
            }
        };

    loop {
        let mut changed = false;
        for block in &program.blocks {
            let is_entry = entry_preheader && std::ptr::eq(block, &program.blocks[0]);
            for phi in &block.phis {
                if !all_active.contains(&phi.value) {
                    continue;
                }
                let entry_ok = !is_entry
                    || program
                        .inputs
                        .iter()
                        .find(|(reg, _)| *reg == phi.reg)
                        .is_some_and(|&(_, val)| all_active.contains(&val));
                if !entry_ok || phi.args.iter().any(|a| !all_active.contains(a)) {
                    all_active.remove(&phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                    && (!is_b32 || !program.wave64)
                {
                    let old_ok = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .is_some_and(|v| all_active.contains(&v))
                        && (!program.wave64
                            || inst
                                .read(Reg::S(crate::ir::EXEC + 1))
                                .is_some_and(|v| all_active.contains(&v)));
                    let src_ok = operands(inst)
                        .first()
                        .is_some_and(|&s| scalar_all_active(&all_active, inst, s));
                    for &(reg, val) in &inst.writes {
                        if reg == Reg::Scc {
                            continue;
                        }
                        let keep = if is_exec_reg(reg) {
                            match op {
                                crate::spirv::exec::SaveExecOp::Or => old_ok || src_ok,
                                crate::spirv::exec::SaveExecOp::OrN2 => src_ok,
                                _ => false,
                            }
                        } else {
                            old_ok
                        };
                        if !keep && all_active.remove(&val) {
                            changed = true;
                        }
                    }
                    continue;
                }
                match name {
                    "s_mov_b64" => {
                        let srcs = operands(inst);
                        let src_ok = srcs
                            .first()
                            .is_some_and(|&s| scalar_all_active(&all_active, inst, s));
                        let lo_src_ok = srcs.first().is_some_and(|&s| match s {
                            Operand::Scalar { code, .. } => {
                                inst.read(Reg::S(code)).is_some_and(|v| {
                                    all_active.contains(&v) && types.get(&v) == Some(&Ty::Bool)
                                })
                            }
                            _ => false,
                        });
                        for (idx, &(reg, val)) in inst
                            .writes
                            .iter()
                            .filter(|&&(r, _)| r != Reg::Scc)
                            .enumerate()
                        {
                            let keep = if program.wave64 {
                                if idx == 0 { lo_src_ok } else { src_ok }
                            } else {
                                src_ok
                            };
                            let _ = reg;
                            if !keep && all_active.remove(&val) {
                                changed = true;
                            }
                        }
                    }
                    "s_or_b64" => {
                        let srcs = operands(inst);
                        let src_ok = srcs.len() >= 2
                            && (scalar_all_active(&all_active, inst, srcs[0])
                                || scalar_all_active(&all_active, inst, srcs[1]));
                        if !src_ok {
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc && all_active.remove(&val) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    all_active
}

/// Computes the required private `Function`-storage scratch size in dwords for
/// a shader containing `scratch_*` instructions, refusing unbounded dynamic
/// offsets, negative offsets, unsupported flags, or unsupported `saddr` by name.
pub(super) fn analyze_scratch(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    uses_exec: bool,
    is_graphics: bool,
) -> Result<u32, ShaderError> {
    let has_scratch = program.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|inst| inst.name().starts_with("scratch_"))
    });
    if !has_scratch {
        return Ok(0);
    }
    let exec_all_active = analyze_exec_all_active(program, entry_preheader, uses_exec, is_graphics);

    let is_ignored_reg = |reg: Reg| {
        is_vcc_reg(reg) || is_exec_reg(reg) || reg == Reg::Scc || reg == Reg::S(crate::ir::M0)
    };
    let mut ranges: HashMap<Value, ScratchRange> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if !is_ignored_reg(reg) {
            ranges.insert(val, ScratchRange::Unbounded);
        }
    }
    for (&v, &c) in const_u32 {
        ranges.entry(v).or_insert(ScratchRange::Bounded(c, c));
    }

    let val_lookup = |ranges: &HashMap<Value, ScratchRange>, val: Value| -> RangeLookup {
        ranges
            .get(&val)
            .copied()
            .map_or(RangeLookup::Pending, RangeLookup::Known)
    };
    let op_range =
        |ranges: &HashMap<Value, ScratchRange>, inst: &Inst, src: Operand| -> RangeLookup {
            if let Some(bits) = inline_bits(&src) {
                return RangeLookup::Known(ScratchRange::Bounded(bits, bits));
            }
            match src {
                Operand::Literal(bits) => RangeLookup::Known(ScratchRange::Bounded(bits, bits)),
                Operand::Scalar { code, dwords: 1 } => inst
                    .read(Reg::S(code))
                    .map_or(RangeLookup::Known(ScratchRange::Unbounded), |v| {
                        val_lookup(ranges, v)
                    }),
                Operand::Vector { reg, dwords: 1 } => inst
                    .read(Reg::V(reg))
                    .map_or(RangeLookup::Known(ScratchRange::Unbounded), |v| {
                        val_lookup(ranges, v)
                    }),
                _ => RangeLookup::Known(ScratchRange::Unbounded),
            }
        };

    const MAX_EXACT_ITERS: usize = 16;
    let mut pass = 0usize;
    loop {
        let widen = pass >= MAX_EXACT_ITERS;
        let mut changed = false;

        for block in &program.blocks {
            let is_entry = entry_preheader && std::ptr::eq(block, &program.blocks[0]);
            for phi in &block.phis {
                if is_ignored_reg(phi.reg) {
                    continue;
                }
                let mut acc: Option<ScratchRange> = if is_entry {
                    Some(
                        program
                            .inputs
                            .iter()
                            .find(|(reg, _)| *reg == phi.reg)
                            .and_then(|&(_, val)| ranges.get(&val).copied())
                            .unwrap_or(ScratchRange::Unbounded),
                    )
                } else {
                    None
                };
                for &arg in &phi.args {
                    if let RangeLookup::Known(r) = val_lookup(&ranges, arg) {
                        acc = Some(match acc {
                            Some(cur) => union_scratch_range(cur, r),
                            None => r,
                        });
                    }
                }
                if let Some(next) = acc {
                    record_range(&mut ranges, phi.value, next, widen, &mut changed);
                }
            }

            for inst in &block.insts {
                let name = inst.name();
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| !is_ignored_reg(reg))
                    .collect();
                if writes.is_empty() {
                    continue;
                }
                if writes.len() > 1 || valu_unsupported_modifier(inst) || !valu_plain_no_mods(inst)
                {
                    for &(_, val) in &writes {
                        record_range(
                            &mut ranges,
                            val,
                            ScratchRange::Unbounded,
                            widen,
                            &mut changed,
                        );
                    }
                    continue;
                }
                let (dst_reg, dst_val) = writes[0];
                let srcs = operands(inst);
                let raw = match name {
                    "s_movk_i32" => {
                        if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                            let bits = i32::from(*imm as i16) as u32;
                            RangeLookup::Known(ScratchRange::Bounded(bits, bits))
                        } else {
                            RangeLookup::Known(ScratchRange::Unbounded)
                        }
                    }
                    "v_mov_b32" | "s_mov_b32" => srcs
                        .first()
                        .map_or(RangeLookup::Known(ScratchRange::Unbounded), |&s| {
                            op_range(&ranges, inst, s)
                        }),
                    "v_cndmask_b32" if srcs.len() >= 3 => join_range_lookup(
                        op_range(&ranges, inst, srcs[0]),
                        op_range(&ranges, inst, srcs[1]),
                    ),
                    "s_cselect_b32" if srcs.len() >= 2 => join_range_lookup(
                        op_range(&ranges, inst, srcs[0]),
                        op_range(&ranges, inst, srcs[1]),
                    ),
                    "v_and_b32" | "s_and_b32" if srcs.len() >= 2 => {
                        match (
                            op_range(&ranges, inst, srcs[0]),
                            op_range(&ranges, inst, srcs[1]),
                        ) {
                            (
                                RangeLookup::Known(ScratchRange::Bounded(x0, x1)),
                                RangeLookup::Known(ScratchRange::Bounded(y0, y1)),
                            ) if x0 == x1 && y0 == y1 => {
                                RangeLookup::Known(ScratchRange::Bounded(x0 & y0, x0 & y0))
                            }
                            (
                                RangeLookup::Known(ScratchRange::Bounded(_, x1)),
                                RangeLookup::Known(ScratchRange::Bounded(_, y1)),
                            ) => RangeLookup::Known(ScratchRange::Bounded(0, x1.min(y1))),
                            (
                                RangeLookup::Known(ScratchRange::Bounded(_, hi)),
                                RangeLookup::Known(ScratchRange::Unbounded),
                            )
                            | (
                                RangeLookup::Known(ScratchRange::Unbounded),
                                RangeLookup::Known(ScratchRange::Bounded(_, hi)),
                            ) => RangeLookup::Known(ScratchRange::Bounded(0, hi)),
                            (
                                RangeLookup::Known(ScratchRange::Unbounded),
                                RangeLookup::Known(ScratchRange::Unbounded),
                            ) => RangeLookup::Known(ScratchRange::Unbounded),
                            _ => RangeLookup::Pending,
                        }
                    }
                    "v_lshlrev_b32" | "s_lshl_b32" if srcs.len() >= 2 => {
                        let (shift_op, val_op) = if name.starts_with('v') {
                            (srcs[0], srcs[1])
                        } else {
                            (srcs[1], srcs[0])
                        };
                        match (
                            op_range(&ranges, inst, shift_op),
                            op_range(&ranges, inst, val_op),
                        ) {
                            (RangeLookup::Known(ScratchRange::Unbounded), _)
                            | (_, RangeLookup::Known(ScratchRange::Unbounded)) => {
                                RangeLookup::Known(ScratchRange::Unbounded)
                            }
                            (RangeLookup::Pending, _) | (_, RangeLookup::Pending) => {
                                RangeLookup::Pending
                            }
                            (
                                RangeLookup::Known(ScratchRange::Bounded(s0, s1)),
                                RangeLookup::Known(ScratchRange::Bounded(lo, hi)),
                            ) if s0 == s1 && s0 < 32 && hi <= (u32::MAX >> s0) => {
                                RangeLookup::Known(ScratchRange::Bounded(lo << s0, hi << s0))
                            }
                            _ => RangeLookup::Known(ScratchRange::Unbounded),
                        }
                    }
                    "v_lshrrev_b32" | "s_lshr_b32" if srcs.len() >= 2 => {
                        let (shift_op, val_op) = if name.starts_with('v') {
                            (srcs[0], srcs[1])
                        } else {
                            (srcs[1], srcs[0])
                        };
                        match (
                            op_range(&ranges, inst, shift_op),
                            op_range(&ranges, inst, val_op),
                        ) {
                            (RangeLookup::Known(ScratchRange::Unbounded), _)
                            | (_, RangeLookup::Known(ScratchRange::Unbounded)) => {
                                RangeLookup::Known(ScratchRange::Unbounded)
                            }
                            (RangeLookup::Pending, _) | (_, RangeLookup::Pending) => {
                                RangeLookup::Pending
                            }
                            (
                                RangeLookup::Known(ScratchRange::Bounded(s0, s1)),
                                RangeLookup::Known(ScratchRange::Bounded(lo, hi)),
                            ) if s0 == s1 && s0 < 32 => {
                                RangeLookup::Known(ScratchRange::Bounded(lo >> s0, hi >> s0))
                            }
                            _ => RangeLookup::Known(ScratchRange::Unbounded),
                        }
                    }
                    "v_add_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32" if srcs.len() >= 2 => {
                        match (
                            op_range(&ranges, inst, srcs[0]),
                            op_range(&ranges, inst, srcs[1]),
                        ) {
                            (RangeLookup::Known(ScratchRange::Unbounded), _)
                            | (_, RangeLookup::Known(ScratchRange::Unbounded)) => {
                                RangeLookup::Known(ScratchRange::Unbounded)
                            }
                            (RangeLookup::Pending, _) | (_, RangeLookup::Pending) => {
                                RangeLookup::Pending
                            }
                            (
                                RangeLookup::Known(ScratchRange::Bounded(a0, a1)),
                                RangeLookup::Known(ScratchRange::Bounded(b0, b1)),
                            ) => match a1.checked_add(b1) {
                                Some(hi) => RangeLookup::Known(ScratchRange::Bounded(a0 + b0, hi)),
                                None => RangeLookup::Known(ScratchRange::Unbounded),
                            },
                        }
                    }
                    "v_min_u32" | "s_min_u32" if srcs.len() >= 2 => {
                        match (
                            op_range(&ranges, inst, srcs[0]),
                            op_range(&ranges, inst, srcs[1]),
                        ) {
                            (
                                RangeLookup::Known(ScratchRange::Bounded(a0, a1)),
                                RangeLookup::Known(ScratchRange::Bounded(b0, b1)),
                            ) => RangeLookup::Known(ScratchRange::Bounded(a0.min(b0), a1.min(b1))),
                            (
                                RangeLookup::Known(ScratchRange::Bounded(_, hi)),
                                RangeLookup::Known(ScratchRange::Unbounded),
                            )
                            | (
                                RangeLookup::Known(ScratchRange::Unbounded),
                                RangeLookup::Known(ScratchRange::Bounded(_, hi)),
                            ) => RangeLookup::Known(ScratchRange::Bounded(0, hi)),
                            (
                                RangeLookup::Known(ScratchRange::Unbounded),
                                RangeLookup::Known(ScratchRange::Unbounded),
                            ) => RangeLookup::Known(ScratchRange::Unbounded),
                            _ => RangeLookup::Pending,
                        }
                    }
                    _ => RangeLookup::Known(ScratchRange::Unbounded),
                };

                // Under potentially narrowed EXEC, a VGPR write keeps the old destination value
                // on inactive lanes (`select_write`), so union its range with the preserved old
                // VGPR range (including `Unbounded` if the old VGPR was uninitialized or dynamic).
                let effective = if matches!(dst_reg, Reg::V(_))
                    && !crate::spirv::exec::exec_is_all_active(
                        program,
                        inst,
                        uses_exec,
                        &exec_all_active,
                        &exec_all_active,
                    ) {
                    let old_range = inst
                        .read(dst_reg)
                        .map_or(RangeLookup::Known(ScratchRange::Unbounded), |v| {
                            val_lookup(&ranges, v)
                        });
                    join_range_lookup(raw, old_range)
                } else {
                    raw
                };
                if let RangeLookup::Known(next) = effective {
                    record_range(&mut ranges, dst_val, next, widen, &mut changed);
                }
            }
        }
        if !changed {
            break;
        }
        pass += 1;
    }

    let mut max_bytes: u32 = 0;
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if !name.starts_with("scratch_") {
                continue;
            }
            let offset = inst.machine.offset;
            let op = parse_scratch(name).ok_or(ShaderError::Unsupported { offset, what: name })?;
            let Fields::Flat {
                addr,
                saddr,
                offset: imm,
                lds,
                cache,
                ..
            } = &inst.fields
            else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            if *lds {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scratch lds",
                });
            }
            if cache.slc {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scratch slc",
                });
            }
            let (base_min, base_max) = match saddr {
                Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL => {
                    if is_vcc_reg(Reg::S(*code))
                        || is_exec_reg(Reg::S(*code))
                        || *code == crate::ir::M0
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch saddr",
                        });
                    }
                    let Some(val) = inst.read(Reg::S(*code)) else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch saddr",
                        });
                    };
                    let Some(ScratchRange::Bounded(lo, hi)) = ranges.get(&val).copied() else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch saddr",
                        });
                    };
                    if lo != hi {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch saddr",
                        });
                    }
                    (lo, hi)
                }
                _ => match addr {
                    Some(Operand::Vector { reg, .. }) => {
                        let Some(val) = inst.read(Reg::V(*reg)) else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "scratch dynamic offset",
                            });
                        };
                        let Some(ScratchRange::Bounded(lo, hi)) = ranges.get(&val).copied() else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "scratch dynamic offset",
                            });
                        };
                        (lo, hi)
                    }
                    _ => (0, 0),
                },
            };
            let min_byte = i64::from(base_min) + i64::from(*imm);
            let max_byte = i64::from(base_max) + i64::from(*imm);
            if min_byte < 0 {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scratch negative offset",
                });
            }
            let max_end = match op {
                ScratchOp::LoadDwords(d) | ScratchOp::StoreDwords(d) => {
                    ((max_byte as u64 >> 2) + u64::from(d)) * 4
                }
                ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. } => {
                    max_byte as u64 + u64::from(op.access_bytes())
                }
            };
            if max_end > u64::from(SCRATCH_MAX_BYTES) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scratch size",
                });
            }
            max_bytes = max_bytes.max(max_end as u32);
        }
    }
    Ok(max_bytes.div_ceil(4).max(1))
}
