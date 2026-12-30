//! Graphics stage planning (`GraphicsPlan`), `p1`/barycentric taint checks,
//! SPIR-V interface declarations, and entry input loading.
use super::interp::{
    InterpHalf, bary_decs, can_promote_custom_bary, check_half_modes, interp_exec_compatible,
    interp_f16_loc, interp_f32_loc, is_bary_copy_inst, parse_interp_f16_with, parse_vintrp,
    propagate_bary_copies, propagate_copy_interp_half, read_bary, reads_p1_operand,
    valu_plain_no_mods,
};
use super::*;

const OP_TYPE_ARRAY: u32 = 28;
const DECORATION_PER_VERTEX_KHR: u32 = 5285;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::spirv::emit_stage) enum VarKey {
    Builtin(u32),
    InLoc(u8),
    OutLoc(u8),
}
pub(in crate::spirv::emit_stage) struct GfxVar {
    pub(in crate::spirv::emit_stage) id: u32,
    pub(in crate::spirv::emit_stage) kind: u8,
    decs: &'static [u32],
} // 0=InU32,1=InBool,2=InV4,3=OutV4,4=OutF32,5=InV3,6=InPerVertexV4,7=OutI32,8=OutClipArray,9=OutCullArray

#[derive(Default)]
pub(in crate::spirv::emit_stage) struct GraphicsPlan {
    pub(in crate::spirv::emit_stage) vars: BTreeMap<VarKey, GfxVar>,
    scalar_loads: Vec<(VarKey, Value)>,
    v4_loads: Vec<(VarKey, Value, u8)>,
    pub(in crate::spirv::emit_stage) bary_loads: Vec<(Value, u8)>,
    pub(in crate::spirv::emit_stage) barycentrics: HashMap<Value, (Barycentric, u8)>,
    pub(super) p1_halves: HashMap<Value, InterpHalf>,
    pub(in crate::spirv::emit_stage) per_vertex_locs: BTreeSet<u8>,
    pub(in crate::spirv::emit_stage) uses_per_vertex: bool,
    pub(in crate::spirv::emit_stage) uses_p1lv: bool,
    pub(in crate::spirv::emit_stage) per_vertex_live: Vec<Value>,
    pub(in crate::spirv::emit_stage) per_vertex_sites: HashSet<(usize, usize)>,
    pub(in crate::spirv::emit_stage) bary_center_vals: HashSet<Value>,
    pub(in crate::spirv::emit_stage) extra_u32_consts: Vec<u32>,
    pub(in crate::spirv::emit_stage) extra_f32_consts: Vec<u32>,
    pub(super) in_f32_ptr: Option<u32>,
    pub(in crate::spirv::emit_stage) uses_demote: bool,
    pub(in crate::spirv::emit_stage) demote_helper: Option<u32>,
    pub(in crate::spirv::emit_stage) uses_sample_rate: bool,
    pub(in crate::spirv::emit_stage) uses_unpack_half: bool,
    /// The program carries an f16 interpolation, so its two default mode
    /// writes (`check_half_modes`) are accepted as no-ops.
    pub(in crate::spirv::emit_stage) uses_f16_interp: bool,
    /// The program has a flat `v_interp_mov_f32` on a 16-bit channel (RFC 0015 F3),
    /// requiring `F32ToF16` RNE repack constants without relaxing `s_round_mode`.
    pub(in crate::spirv::emit_stage) uses_half_mov: bool,
    /// Entry barycentric inputs feeding transparent copies without `BaryCoordKHR`.
    pub(in crate::spirv::emit_stage) bary_copy_inputs: HashSet<Value>,
    /// The caller's half rows (vertex stage only).
    pub(super) widths: ParamWidths,
    /// A vertex export writes a half row, so the exact f16 widening's
    /// constants are needed.
    pub(in crate::spirv::emit_stage) uses_half_export: bool,
    /// Split rows whose dwords 2/3 some plain export writes (#363): a
    /// declaration for any other split row is refused at the end of `build`.
    pub(super) split_written: BTreeSet<u8>,
    /// Active Vulkan `Location` -> `(console_row, slot)` ownership map (#437).
    pub(super) loc_owner: BTreeMap<u8, (u8, u8)>,
    /// Vertex `OutLoc(loc)` write tracking `(write_count, any_partial_mask)` (#437).
    out_loc_writes: BTreeMap<u8, (usize, bool)>,
    /// True if any Vertex `OutLoc` has `write_count > 1 && any_partial_mask`.
    pub(in crate::spirv::emit_stage) has_partial_multi_out_loc: bool,
    /// `OpTypePointer Output f32` ID reserved when `has_partial_multi_out_loc`
    /// or `ClipDistance`/`CullDistance` arrays are declared.
    pub(super) out_f32_ptr: Option<u32>,
    /// Vertex `pos1..pos3` write tracking `(write_count, any_partial_mask)` (#455).
    pub(super) pos_slot_writes: [(usize, bool); 3],
    pub(in crate::spirv::emit_stage) clip_distance_len: u32,
    pub(in crate::spirv::emit_stage) cull_distance_len: u32,
    pub(in crate::spirv::emit_stage) uses_layer: bool,
    pub(in crate::spirv::emit_stage) uses_viewport_index: bool,
    pub(in crate::spirv::emit_stage) uses_i32_output: bool,
    pub(in crate::spirv::emit_stage) uses_uvec4_output: bool,
    pub(in crate::spirv::emit_stage) uses_ivec4_output: bool,
    pub(super) color_output_kinds: [crate::ColorOutputKind; 8],
    uses_packed_layer: bool,
    uses_packed_viewport: bool,
    has_pos_aux_entry_init: bool,
    pub(in crate::spirv::emit_stage) depth_out: Option<u32>,
    pub(in crate::spirv::emit_stage) defined_vgprs: HashSet<Value>,
    /// Values carrying a declared barycentric input's bits (the taint of
    /// `build`), kept for the f16 p2's kept-half check at emission (#351).
    pub(in crate::spirv::emit_stage) bary_tainted: HashSet<Value>,
}

impl GraphicsPlan {
    pub(super) fn ensure(&mut self, key: VarKey, kind: u8) {
        self.vars.entry(key).or_insert(GfxVar {
            id: 0,
            kind,
            decs: &[],
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv::emit_stage) fn build(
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
                    let accum_dst = is_accumulator(name);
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

    pub(super) fn pos_slot_multi_partial(&self, slot_idx: usize) -> bool {
        let (n, partial) = self.pos_slot_writes[slot_idx];
        n > 1 && partial
    }

    pub(in crate::spirv::emit_stage) fn pos_output_u32_consts(&self) -> Vec<u32> {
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

    pub(super) fn record_out_loc_write(&mut self, loc: u8, comp_mask: u8) {
        let entry = self.out_loc_writes.entry(loc).or_insert((0, false));
        entry.0 += 1;
        entry.1 |= comp_mask != 0xF;
        if entry.0 > 1 && entry.1 {
            self.has_partial_multi_out_loc = true;
        }
    }

    pub(super) fn multi_partial(&self, loc: u8) -> bool {
        self.out_loc_writes
            .get(&loc)
            .is_some_and(|&(n, partial)| n > 1 && partial)
    }

    pub(in crate::spirv::emit_stage) fn reserve_ids(&mut self, w: &mut Writer) {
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

    pub(in crate::spirv::emit_stage) fn decorate(&self, w: &mut Writer) {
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
    pub(in crate::spirv::emit_stage) fn emit_decls(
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
        let mut ptrs = [
            u32p, None, None, None, None, None, None, None, None, None, None, None,
        ];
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

pub(super) fn exec_is_all_active(
    program: &Program,
    inst: &Inst,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> bool {
    crate::spirv::exec::exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
}

pub(super) fn is_undefined_vgpr_input(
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

impl StageEmit<'_> {
    pub(super) fn load_v4_chan(&self, w: &mut Writer, vec: u32, ch: u8, target: u32) {
        let (f, c) = (w.id(), u32::from(ch));
        w.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, f, vec, c]);
        w.op(OP_BITCAST, &[self.u32_type, target, f]);
    }

    pub(in crate::spirv::emit_stage) fn emit_graphics_inputs(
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
}
