//! Interpolation parsing, barycentric copy propagation, and `StageEmit`
//! `v_interp_*` lowering.
use super::plan::{VarKey, exec_is_all_active, is_undefined_vgpr_input};
use super::*;

const OP_F_SUB: u32 = 131;
const GLSL_FMA: u32 = 50;

pub(super) fn bary_decs(kind: Barycentric, off: usize) -> Result<&'static [u32], ShaderError> {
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
pub(super) struct InterpHalf {
    pub(super) kind: Barycentric,
    pub(super) attr: u8,
    pub(super) chan: u8,
    /// The f16 pair's half of the row's dword (`attr_word`); `None` for the
    /// 32-bit pair.
    pub(super) word: Option<u8>,
    pub(super) exec: Option<Value>,
}

impl InterpHalf {
    pub(super) fn loc(self, widths: &ParamWidths) -> u8 {
        widths.channel_loc_comp(self.attr, self.chan).0
    }
}

pub(super) fn parse_vintrp(inst: &Inst) -> Result<(u8, &Operand, u8, u8), ShaderError> {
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
pub(super) struct InterpF16 {
    pub(super) dst: u8,
    /// The I (p1) or J (p2) VGPR operand.
    pub(super) ij: Operand,
    pub(super) attr: u8,
    pub(super) chan: u8,
    pub(super) word: u8,
    /// `op_sel[3]`: the p2 writes the high half of its destination.
    pub(super) high: bool,
    /// The p2's source 2, the p1 result it completes.
    pub(super) p1: Option<u8>,
    /// `v_interp_p1lv_f16` source 2 (`P0` packed half selected by `word`).
    pub(super) src2: Option<Operand>,
}

fn parse_interp_f16(inst: &Inst) -> Result<InterpF16, ShaderError> {
    parse_interp_f16_with(inst, false)
}

/// Decode an f16 interpolation and refuse what the lowering cannot carry:
/// `v_interp_p1lv_f16` without `raw_barycentrics` (section 9.4), a modifier
/// (section 9.5: `neg`, `abs`, `clamp`, `omod`, `op_sel[0..2]`, and `op_sel[3]`
/// on the p1, whose result is a whole f32 dword), and a channel past dword 1
/// of a half row (section 7.1).
pub(super) fn parse_interp_f16_with(inst: &Inst, raw_barycentrics: bool) -> Result<InterpF16, ShaderError> {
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
pub(super) fn interp_f16_loc(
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
pub(super) fn interp_f32_loc(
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
pub(super) fn check_half_modes(program: &Program) -> Result<(), ShaderError> {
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
pub(super) fn reads_p1_operand(inst: &Inst, reg: Reg) -> bool {
    matches!(&inst.fields, Fields::Valu(v)
        if matches!(v.src.get(2), Some(Operand::Vector { reg: s, .. }) if reg == Reg::V(*s)))
}

pub(super) fn valu_plain_no_mods(inst: &Inst) -> Option<&crate::gfx10::Valu> {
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

pub(super) fn propagate_copy_interp_half(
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

pub(super) fn interp_exec_compatible(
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

pub(super) fn read_bary(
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

pub(super) fn propagate_bary_copies(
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

pub(super) fn is_bary_copy_inst(inst: &Inst, bary_copies: &HashMap<Value, (Barycentric, u8)>) -> bool {
    matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32")
        && valu_plain_no_mods(inst).is_some()
        && inst
            .writes
            .iter()
            .any(|&(w, dst_val)| matches!(w, Reg::V(_)) && bary_copies.contains_key(&dst_val))
}

pub(super) fn can_promote_custom_bary(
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

impl StageEmit<'_> {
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

    pub(in crate::spirv::emit_stage) fn interp_inst(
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
}
