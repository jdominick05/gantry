//! RFC 0014 S8a: the one-wave `MeshEXT` stage (`emit_mesh_root`).
//!
//! A GFX10 mesh program sends an output allocation request (`s_sendmsg` of
//! message 9), then lane *n* exports vertex *n* (`exp pos0`, `exp param<k>`)
//! and primitive *n* (`exp prim`). This lowers to one `MeshEXT` entry point with
//! no task stage: the thread index is `LocalInvocationIndex` (also the lane, and
//! the wave index is 0, section 5.2); the request becomes `OpSetMeshOutputsEXT`
//! with both counts clamped (5.4); an export writes the output arrays at the
//! thread index in a helper, under EXEC and the counts (5.5, 5.6); every
//! primitive slot below `P'` starts as `(0, 0, 0)` (5.4); `Input::MeshGroup` is the
//! row-major `WorkgroupId` over `NumWorkgroups` times the group size (5.3).
//! A program with a whole-wave decision is wave-state (RFC 0014 S8c, section
//! 5.2): the thread index is `SubgroupId * W + SubgroupLocalInvocationId`.
//! The `exp prim` word's layout is the decoder's convention (RFC 0014 open
//! item O1): 9-bit indices at bits 0, 10 and 20, bit 31 culls, as the degenerate triangle `(0, 0, 0)`
//! (no `CullPrimitiveEXT` output: see RFC 0014 section 12.5).
use super::graphics::plan_param_export;
use super::pos_outputs::ActivePosOutputs;
use super::*;
use crate::io::{Input, Target};

const EXECUTION_MODE_OUTPUT_VERTICES: u32 = 26;
const EXECUTION_MODE_OUTPUT_PRIMITIVES: u32 = 5270;
const EXECUTION_MODE_OUTPUT_TRIANGLES: u32 = 5298;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_POINT_SIZE: u32 = 1;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_SUBGROUP_ID: u32 = 40;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES: u32 = 5296;
const OP_SET_MESH_OUTPUTS: u32 = 5295;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_MEMBER_DECORATE: u32 = 72;
const GLSL_UMIN: u32 = 38;
const GLSL_UMAX: u32 = 41;
/// The largest group, vertex count and primitive count D3D12 allows, and the
/// bounds RFC 0014 section 6's `mesh group size` and `mesh output counts` use.
const MESH_LIMIT: u32 = 256;

/// The output topology of a mesh container. Only triangles translate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshTopology {
    Triangles,
    Lines,
    Points,
}

/// The container's mesh shape (RFC 0014 section 5.10): the thread-group size
/// and the declared output maxima. The translator does not derive them from
/// the code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshShape {
    /// Threads in the group (`numthreads`), the module's `LocalSize.x`.
    pub group_size: u32,
    /// The module's `OutputVertices`.
    pub max_vertices: u32,
    /// The module's `OutputPrimitivesEXT`.
    pub max_primitives: u32,
    pub topology: MeshTopology,
    /// The program's LDS allocation in bytes (RFC 0014 section 5.9, S8d): the
    /// length of the one `Workgroup` array a `ds_*` access reads, rounded up
    /// to a dword, as `emit_compute_with_lds`'s `lds_bytes` is. 0 is no
    /// allocation, and a `ds_*` access then refuses `lds size`.
    pub lds_bytes: u32,
}

/// Options for mesh stage emission: the vertex stage's `flip_y`, unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshOptions {
    /// Negate clip-space `Position.y` when exporting `pos0`.
    pub flip_y: bool,
}

/// Emit a one-wave `MeshEXT` SPIR-V module using an RFC 0008 [`RootBlock`] and
/// user-SGPR [`SgprBinding`]s (RFC 0014 sections 5.1 to 5.10). Every parameter
/// row is 32-bit: [`emit_mesh_root_with`] with `ParamWidths::default()`.
pub fn emit_mesh_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    shape: MeshShape,
    options: MeshOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_mesh_root_with(
        program,
        io,
        root,
        bindings,
        shape,
        options,
        &ParamWidths::default(),
    )
}

/// [`emit_mesh_root`] with the caller's [`ParamWidths`] (RFC 0015 section
/// 10.2): a compressed export, or a plain export of packed halves, to a half
/// row writes each enabled half widened exactly into the row's `Location`
/// output array, as [`emit_vertex_root_with`] does. The pixel stage that reads
/// the row takes the same widths (`emit_fragment_root_with`), from one
/// signature, and [`check_param_link`] is the width contract between them.
pub fn emit_mesh_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    shape: MeshShape,
    options: MeshOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        StageConfig::Mesh(shape),
        VertexOptions {
            flip_y: options.flip_y,
        },
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

fn err<T>(offset: usize, what: &'static str) -> Result<T, ShaderError> {
    Err(ShaderError::Unsupported { offset, what })
}

/// Which per-vertex output array an export writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VertexOut {
    Position,
    PosAux(u8),
    Param(u8),
}

/// What an `exp` instruction is, for a mesh program.
enum ExportKind {
    Vertex(VertexOut),
    Primitive,
}

fn export_kind(
    target: u8,
    offset: usize,
    pos_outputs: Option<&PositionOutputs>,
) -> Result<ExportKind, ShaderError> {
    match target {
        12 => Ok(ExportKind::Vertex(VertexOut::Position)),
        13..=15 if pos_outputs.and_then(|pos| pos.slot(target - 12)).is_some() => {
            Ok(ExportKind::Vertex(VertexOut::PosAux(target - 12)))
        }
        20 => Ok(ExportKind::Primitive),
        32..=63 => Ok(ExportKind::Vertex(VertexOut::Param(target - 32))),
        _ => err(offset, "mesh export target"),
    }
}

/// Optional `position_block` auxiliary member indices (member `0` is always `Position`).
#[derive(Clone, Copy, Debug)]
struct PosBlockLayout {
    point_size_member: Option<u32>,
    clip_member: Option<u32>,
    cull_member: Option<u32>,
}

/// The program's mesh facts, read once before any id is reserved.
pub(super) struct MeshPlan {
    shape: MeshShape,
    /// The program's wave width (64 for wave64, else 32): the width of the
    /// virtual waves of section 5.2, or of the real ones in wave-state mode.
    wave: u32,
    /// Wave-state mode (section 5.2): the waves are the device's subgroups.
    wave_state: bool,
    /// The join block of the multi-wave form (section 5.4): the merge of the
    /// guard that selects the one sending wave. `None` for a group of one wave.
    join: Option<usize>,
    /// The elected thread index of the late form (#362): the constant the
    /// guard's thread index is compared equal to, whose wave alone sends.
    /// `None` for the entry-elected and one-wave forms.
    late_elected: Option<u32>,
    /// The arm primitive export of the late form, as `(block, inst index)`:
    /// the one single-dword `exp prim` between the send and the join, whose
    /// word is snapshotted in the sending wave and replayed at the join.
    late_arm_prim: Option<(usize, usize)>,
    /// The B-form arm block (#378): when the send block `S` ends in a
    /// wave-uniform branch, `Some(B)` is the block between `S` and the join
    /// holding the arm exports and the one `s_barrier` that is dropped.
    /// `None` is #362's send-block form, whose words are unchanged.
    late_arm_block: Option<usize>,
    /// The dropped arm barrier of the B form, as `(block, inst index)`:
    /// keyed to the accepted B-form late join, and the only barrier
    /// `MeshPlan::build` does not require to be on every path.
    late_arm_barrier: Option<(usize, usize)>,
    /// The vertex output arrays and channel enables the program writes, one
    /// helper function each.
    stores: BTreeSet<(VertexOut, u8)>,
    params: BTreeSet<u8>,
    /// The caller's half rows (RFC 0015), and whether any export writes one:
    /// the module then needs the exact f16 widening's literals.
    widths: ParamWidths,
    uses_half_export: bool,
    /// Per-slot `(write_count, any_partial_mask)` for `exp pos1..pos3`.
    pos_slot_writes: [(usize, bool); 3],
    /// Summary of active `pos1..pos3` built-ins for slots targeted by at least one `exp`.
    pos_summary: ActivePosOutputs,
    /// Whether `init_fn` must zero-initialize `position_block` aux members.
    has_pos_aux_init: bool,
    /// `Input::MeshGroup`'s value, and `Input::MergedWaveInfo`'s.
    group: Option<Value>,
    wave_info: Option<Value>,
}

impl MeshPlan {
    /// Check the shape and the program against RFC 0014 sections 5 and 6 and
    /// collect what the module declares. `plan_entry_preheader` is whether the
    /// planner put a loop around block 0, and `in_loop_body[b]` whether block
    /// `b` is in some loop's body (`cfg::Plan::loops`) — a barrier there runs
    /// a wave-dependent number of times and is refused in a group of several
    /// waves (section 5.9).
    pub(super) fn build(
        program: &Program,
        io: &Io,
        shape: MeshShape,
        entry_preheader: bool,
        widths: &ParamWidths,
        wave_state: bool,
        in_loop_body: &[bool],
    ) -> Result<Self, ShaderError> {
        if shape.topology != MeshTopology::Triangles {
            return err(0, "mesh output topology");
        }
        let wave = if program.wave64 { 64 } else { 32 };
        if shape.group_size == 0
            || shape.group_size > MESH_LIMIT
            || (wave_state && shape.group_size % wave != 0)
        {
            return err(0, "mesh group size");
        }
        for count in [shape.max_vertices, shape.max_primitives] {
            if count == 0 || count > MESH_LIMIT {
                return err(0, "mesh output counts");
            }
        }
        if io
            .exports
            .iter()
            .any(|e| matches!(e.target, Target::PrimitiveParam { .. }))
        {
            return err(0, "mesh per-primitive attribute");
        }
        let (mut group, mut wave_info) = (None, None);
        for &(value, input) in &io.inputs {
            match input {
                Input::MeshGroup => group = Some(value),
                Input::MergedWaveInfo => wave_info = Some(value),
                _ => {}
            }
        }
        if let Some(pos) = widths.position_outputs() {
            pos.validate(true)?;
        }
        widths.validate_half_masks()?;
        let mut plan = Self {
            shape,
            wave,
            wave_state,
            join: None,
            late_elected: None,
            late_arm_prim: None,
            late_arm_block: None,
            late_arm_barrier: None,
            stores: BTreeSet::new(),
            params: BTreeSet::new(),
            widths: widths.clone(),
            uses_half_export: false,
            pos_slot_writes: [(0, false); 3],
            pos_summary: ActivePosOutputs::default(),
            has_pos_aux_init: false,
            group,
            wave_info,
        };
        // `check_wave_info_use` sees direct reads only: a phi that merges the
        // raw register would hide one.
        if let Some(info) = plan.wave_info
            && program
                .blocks
                .iter()
                .any(|b| b.phis.iter().any(|p| p.args.contains(&info)))
        {
            return err(0, "mesh wave info field");
        }
        let mut sends = Vec::new();
        let mut barriers = Vec::new();
        // Split rows some plain export writes dwords 2/3 of (#363).
        let mut split_written: BTreeSet<u8> = BTreeSet::new();
        let mut loc_owner: BTreeMap<u8, (u8, u8)> = BTreeMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let (name, off) = (inst.name(), inst.machine.offset);
                if let Some(wave_info) = plan.wave_info
                    && inst.reads.iter().any(|&(_, v)| v == wave_info)
                {
                    check_wave_info_use(inst)?;
                }
                match name {
                    "s_barrier" => barriers.push((bi, ii, off)),
                    "s_sendmsg" | "s_sendmsghalt" => {
                        let Fields::Sopp { imm } = inst.fields else {
                            return err(off, "mesh message");
                        };
                        if name != "s_sendmsg" || imm != 9 {
                            return err(off, "mesh message");
                        }
                        sends.push((bi, ii));
                    }
                    "exp" => {
                        let Fields::Exp {
                            target, src, compr, ..
                        } = inst.fields
                        else {
                            return err(off, "exp");
                        };
                        let kind = export_kind(target, off, widths.position_outputs())?;
                        let enabled = src.map(|s| s.is_some());
                        match kind {
                            ExportKind::Primitive => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                if enabled != [true, false, false, false] {
                                    return err(off, "mesh export target");
                                }
                            }
                            ExportKind::Vertex(VertexOut::Position) => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                let en = (0..4).fold(0u8, |m, c| m | u8::from(enabled[c]) << c);
                                plan.stores.insert((VertexOut::Position, en));
                            }
                            ExportKind::Vertex(VertexOut::PosAux(slot)) => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                let en = (0..4).fold(0u8, |m, c| m | u8::from(enabled[c]) << c);
                                let entry = &mut plan.pos_slot_writes[usize::from(slot - 1)];
                                entry.0 += 1;
                                entry.1 |= en != 0xF;
                                plan.stores.insert((VertexOut::PosAux(slot), en));
                            }
                            ExportKind::Vertex(VertexOut::Param(row)) => {
                                let p = plan_param_export(
                                    widths,
                                    &mut loc_owner,
                                    &mut split_written,
                                    row,
                                    &src,
                                    compr,
                                    "mesh compressed export",
                                    off,
                                )?;
                                plan.uses_half_export |= p.uses_half;
                                plan.params.insert(p.loc0);
                                if p.write_slot0 {
                                    plan.stores.insert((VertexOut::Param(p.loc0), p.en0));
                                }
                                if let Some(loc1) = p.loc1 {
                                    plan.params.insert(loc1);
                                    plan.stores.insert((VertexOut::Param(loc1), p.en1));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // #363: a split declaration the mesh program never writes (no
        // plain export of dwords 2/3 to that row) would leave the pixel
        // side's second row without an output.
        for row in widths.splits() {
            if !split_written.contains(&row) {
                return err(0, "split half row");
            }
        }
        if let Some(pos) = widths.position_outputs() {
            let used_slots = [
                plan.pos_slot_writes[0].0 > 0,
                plan.pos_slot_writes[1].0 > 0,
                plan.pos_slot_writes[2].0 > 0,
            ];
            let summary = pos.active_summary(used_slots);
            plan.pos_summary = summary;
            plan.has_pos_aux_init = pos.needs_entry_init(plan.pos_slot_writes, summary);
        }
        let &[(send_block, send_inst)] = sends.as_slice() else {
            return err(
                0,
                if sends.is_empty() {
                    "mesh alloc request missing"
                } else {
                    "mesh alloc request twice"
                },
            );
        };
        let send_offset = program.blocks[send_block].insts[send_inst].machine.offset;
        if entry_preheader {
            return err(send_offset, "mesh alloc request placement");
        }
        if shape.group_size > wave {
            // Section 5.4's join form: the send sits in a block guarded by
            // `wave_index == c`, and every export is past the join. The late
            // form (#362) instead elects the sending wave in a later guard
            // block on an empty-EXEC branch over a thread-index equality;
            // `check_late_join` proves exactly one wave is elected before
            // the same join lowering is used. The entry form is tried first
            // so its modules keep their words.
            let waves = shape.group_size.div_ceil(wave);
            match check_join(program, plan.wave_info, send_block, waves, send_offset) {
                Ok(join) => {
                    for b in [0, send_block] {
                        if let Some(inst) =
                            program.blocks[b].insts.iter().find(|i| i.name() == "exp")
                        {
                            return err(inst.machine.offset, "mesh export before alloc request");
                        }
                    }
                    plan.join = Some(join);
                }
                Err(_) => {
                    let late = check_late_join(
                        program,
                        plan.wave_info,
                        send_block,
                        send_inst,
                        waves,
                        wave,
                        shape.group_size,
                        send_offset,
                        in_loop_body,
                    )?;
                    plan.join = Some(late.join);
                    plan.late_elected = Some(late.elected);
                    plan.late_arm_prim = late.arm_prim;
                    plan.late_arm_block = late.arm_block;
                    plan.late_arm_barrier = late.arm_barrier;
                }
            }
            // A barrier waits for every wave of the group, so in a group of
            // several waves it must execute exactly once per invocation:
            // its block must lie on every path (post-dominance is not
            // uniformity) and outside every loop body, where a wave-index
            // condition can run it a different number of times per wave
            // (section 5.9).
            for &(block, ii, offset) in &barriers {
                // #378: the B form's one arm barrier is dropped, keyed to
                // the accepted B-form late join above; every other barrier
                // keeps the on-every-path rule.
                if plan.late_arm_barrier == Some((block, ii)) {
                    continue;
                }
                if in_loop_body[block] || !on_every_path(program, block) {
                    return err(offset, "mesh barrier placement");
                }
            }
            return Ok(plan);
        }
        // One wave: the send is in the entry block (which dominates every
        // export) and before the first export of that block.
        if send_block != 0 {
            return err(send_offset, "mesh alloc request placement");
        }
        for (ii, inst) in program.blocks[0].insts.iter().enumerate() {
            if inst.name() == "exp" && ii < send_inst {
                return err(inst.machine.offset, "mesh export before alloc request");
            }
        }
        Ok(plan)
    }

    /// Whether an export writes a half row, so the module needs the exact f16
    /// widening's literals (RFC 0015 section 8).
    pub(super) fn uses_half_export(&self) -> bool {
        self.uses_half_export
    }

    pub(super) fn clip_distance_len(&self) -> u32 {
        self.pos_summary.clip_distance_len
    }

    pub(super) fn cull_distance_len(&self) -> u32 {
        self.pos_summary.cull_distance_len
    }

    fn pos_slot_multi_partial(&self, slot_idx: usize) -> bool {
        let (n, partial) = self.pos_slot_writes[slot_idx];
        n > 1 && partial
    }

    fn pos_block_layout(&self) -> PosBlockLayout {
        let mut next = 1u32;
        let point_size_member = self.pos_summary.uses_point_size.then(|| {
            let m = next;
            next += 1;
            m
        });
        let clip_member = (self.pos_summary.clip_distance_len > 0).then(|| {
            let m = next;
            next += 1;
            m
        });
        let cull_member = (self.pos_summary.cull_distance_len > 0).then_some(next);
        PosBlockLayout {
            point_size_member,
            clip_member,
            cull_member,
        }
    }

    /// Whether the module reads `WorkgroupId` and `NumWorkgroups`.
    pub(super) fn uses_group(&self) -> bool {
        self.group.is_some()
    }

    pub(super) fn wave_info_value(&self) -> Option<Value> {
        self.wave_info
    }

    pub(super) fn group_value(&self) -> Option<Value> {
        self.group
    }

    /// The join block of a group of several waves (section 5.4).
    pub(super) fn join_block(&self) -> Option<usize> {
        self.join
    }

    /// The late form's elected thread index and arm primitive site (#362).
    pub(super) fn late_elected(&self) -> Option<u32> {
        self.late_elected
    }

    pub(super) fn late_arm_prim(&self) -> Option<(usize, usize)> {
        self.late_arm_prim
    }

    /// The B-form arm block (#378), when the send block branches to it.
    pub(super) fn late_arm_block(&self) -> Option<usize> {
        self.late_arm_block
    }

    /// The B form's dropped arm barrier site (#378), if it holds one.
    pub(super) fn late_arm_barrier(&self) -> Option<(usize, usize)> {
        self.late_arm_barrier
    }

    /// `wave - 1` in a lane-local group of several waves: the lane of an
    /// invocation is `LocalInvocationIndex & (wave - 1)` (section 5.2's virtual
    /// waves). A wave-state module reads the lane from the device.
    pub(super) fn lane_mask(&self) -> Option<u32> {
        self.join
            .filter(|_| !self.wave_state)
            .map(|_| self.wave - 1)
    }

    /// Whether the module is wave-state (section 5.2).
    pub(super) fn wave_state(&self) -> bool {
        self.wave_state
    }

    /// The literals the body and the helpers name, for the constant pre-pass.
    pub(super) fn literals(&self) -> Vec<u32> {
        let s = self.shape;
        let mut lits = vec![
            0,
            1,
            2,
            3,
            10,
            12,
            20,
            31,
            0x1FF,
            0x3FF,
            0x7FF,
            s.group_size,
            s.max_vertices,
            s.max_primitives,
        ];
        if self.wave_state {
            // The wave width of `SubgroupId * W + lane` and the wave index's
            // place in `s3`.
            lits.extend([self.wave, 24]);
        }
        if self.join.is_some() {
            // The lane mask, the wave index shift and its place in `s3`, and
            // the barrier of the join.
            lits.extend([
                self.wave - 1,
                self.wave.trailing_zeros(),
                24,
                SCOPE_WORKGROUP,
                MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE,
            ]);
            if self.late_arm_prim.is_some() {
                // The elected thread index the arm replay compares against.
                lits.push(self.late_elected.expect("a late arm prim"));
            }
        }
        if self.pos_summary.clip_distance_len > 0 {
            lits.extend(0..=self.pos_summary.clip_distance_len);
        }
        if self.pos_summary.cull_distance_len > 0 {
            lits.extend(0..=self.pos_summary.cull_distance_len);
        }
        lits
    }
}

/// Whether every path from the entry block to the end of the program passes
/// through `block` (RFC 0014 section 5.9): an `s_barrier` there is reached by
/// every wave of a group of several, whichever way a wave-index test sends
/// each of them. A program with no end has no path to leave through `block`.
fn on_every_path(program: &Program, block: usize) -> bool {
    let mut seen = vec![false; program.blocks.len()];
    let mut stack = vec![0];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        if b == block {
            continue;
        }
        let next = match program.blocks[b].exit {
            Exit::End | Exit::Indirect => return false,
            Exit::Jump(t) => [Some(t), None],
            Exit::Branch { taken, not_taken } => [Some(taken), Some(not_taken)],
        };
        for t in next.into_iter().flatten() {
            if !seen[t] {
                seen[t] = true;
                stack.push(t);
            }
        }
    }
    true
}

/// Whether a `v_mbcnt` counts below a mask other than the all-ones constant:
/// the lane index is the only lane-local use (section 5.2), a real mask is a
/// whole-wave decision.
pub(super) fn mbcnt_reads_a_mask(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .filter(|inst| matches!(inst.name(), "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"))
        .any(|inst| operands(inst).first().and_then(inline_bits) != Some(u32::MAX))
}

/// Section 5.4's accepted multi-wave shape, and its join block. The entry block
/// ends in `s_cbranch_scc0/1` on an `s_cmp_eq/lg_u32` of the wave index (bits
/// 27:24 of the wave info) with a constant `c` below the wave count; one
/// successor holds the send and falls into the other, which is the join and
/// has no other predecessor; the send is reached exactly when the wave index
/// is `c`. Anything else (a range or inequality, an unconditional send, a send
/// after a divergent region or in a loop) is `mesh alloc request placement`.
fn check_join(
    program: &Program,
    wave_info: Option<Value>,
    send: usize,
    waves: u32,
    offset: usize,
) -> Result<usize, ShaderError> {
    const PLACEMENT: &str = "mesh alloc request placement";
    let entry = &program.blocks[0];
    let Exit::Branch { taken, not_taken } = entry.exit else {
        return err(offset, PLACEMENT);
    };
    let join = if send == taken && send != not_taken {
        not_taken
    } else if send == not_taken && send != taken {
        taken
    } else {
        return err(offset, PLACEMENT);
    };
    let mut join_preds = program.blocks[join].preds.clone();
    join_preds.sort_unstable();
    if send == 0
        || join == 0
        || program.blocks[send].exit != Exit::Jump(join)
        || program.blocks[send].preds != [0]
        || join_preds != [0, send]
    {
        return err(offset, PLACEMENT);
    }
    let (Some(wave_info), Some(branch)) = (wave_info, entry.insts.last()) else {
        return err(offset, PLACEMENT);
    };
    let branch_on_one = match branch.name() {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return err(offset, PLACEMENT),
    };
    let Some(scc) = branch.read(Reg::Scc) else {
        return err(offset, PLACEMENT);
    };
    let Some(cmp) = entry.insts.iter().find(|i| i.write(Reg::Scc) == Some(scc)) else {
        return err(offset, PLACEMENT);
    };
    let equal = match cmp.name() {
        "s_cmp_eq_u32" => true,
        "s_cmp_lg_u32" => false,
        _ => return err(offset, PLACEMENT),
    };
    // One operand is the wave index register, the other an inline constant.
    let ops = operands(cmp);
    let (reg, c) = match ops {
        [a, b] => match (inline_bits(a), inline_bits(b)) {
            (None, Some(c)) => (a, c),
            (Some(c), None) => (b, c),
            _ => return err(offset, PLACEMENT),
        },
        _ => return err(offset, PLACEMENT),
    };
    let Operand::Scalar { code, .. } = reg else {
        return err(offset, PLACEMENT);
    };
    let Some(index) = cmp.read(Reg::S(*code)) else {
        return err(offset, PLACEMENT);
    };
    let Some(extract) = entry.insts.iter().find(|i| {
        i.writes
            .iter()
            .any(|&(r, v)| matches!(r, Reg::S(_)) && v == index)
    }) else {
        return err(offset, PLACEMENT);
    };
    if !extract.reads.iter().any(|&(_, v)| v == wave_info) {
        return err(offset, PLACEMENT);
    }
    let literal = |n: usize| operands(extract).get(n).and_then(inline_bits);
    let index_is = match extract.name() {
        "s_bfe_u32" if literal(1) == Some(24 | 4 << 16) => Some(c),
        "s_and_b32"
            if operands(extract)
                .iter()
                .filter_map(inline_bits)
                .any(|m| m == 0x0F00_0000) =>
        {
            (c & 0x00FF_FFFF == 0).then_some(c >> 24)
        }
        _ => None,
    };
    if !index_is.is_some_and(|c| c < waves) {
        return err(offset, PLACEMENT);
    }
    // The send must be where the wave index equals `c`.
    let scc_when_equal = equal;
    let scc_into_send = if send == taken {
        branch_on_one
    } else {
        !branch_on_one
    };
    if scc_into_send != scc_when_equal {
        return err(offset, PLACEMENT);
    }
    Ok(join)
}

/// The late form's facts (#362): its join block, the elected thread index
/// and the arm primitive site, if any.
struct LateJoin {
    join: usize,
    elected: u32,
    arm_prim: Option<(usize, usize)>,
    /// The B-form arm block (#378): `Some(B)` when the send block ends in
    /// the wave-uniform branch to `B` and the join.
    arm_block: Option<usize>,
    /// The B form's one arm barrier site, dropped at emission (#378).
    arm_barrier: Option<(usize, usize)>,
}

/// Block dominators by reachability from block 0: `doms[b][a]` when every
/// path from the entry to `b` passes `a` (`a` dominates `b`).
fn dominators(program: &Program) -> Vec<Vec<bool>> {
    let n = program.blocks.len();
    let mut reachable = vec![false; n];
    if n > 0 {
        reachable[0] = true;
        let mut stack = vec![0];
        while let Some(b) = stack.pop() {
            for t in program.blocks[b].exit.successors() {
                if t < n && !reachable[t] {
                    reachable[t] = true;
                    stack.push(t);
                }
            }
        }
    }
    let mut doms = vec![vec![false; n]; n];
    for b in 0..n {
        if reachable[b] {
            doms[b].iter_mut().for_each(|d| *d = true);
        } else {
            doms[b][b] = true;
        }
    }
    if n > 0 && reachable[0] {
        doms[0]
            .iter_mut()
            .enumerate()
            .for_each(|(a, d)| *d = a == 0);
    }
    loop {
        let mut changed = false;
        for b in 1..n {
            if !reachable[b] {
                continue;
            }
            let preds: Vec<usize> = program.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&p| reachable[p])
                .collect();
            if preds.is_empty() {
                continue;
            }
            let mut next = vec![true; n];
            for p in &preds {
                for a in 0..n {
                    next[a] &= doms[*p][a];
                }
            }
            next[b] = true;
            if next != doms[b] {
                doms[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    doms
}

fn dominates(doms: &[Vec<bool>], a: usize, b: usize) -> bool {
    doms.get(b).and_then(|d| d.get(a)).copied().unwrap_or(false)
}

fn operand_reg(op: &Operand) -> Option<Reg> {
    match op {
        Operand::Scalar { code, .. } => Some(Reg::S(*code)),
        Operand::Vector { reg, .. } => Some(Reg::V(*reg)),
        _ => None,
    }
}

fn operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    inst.read(operand_reg(op)?)
}

/// The unique instruction defining `value`, if one instruction does (a phi,
/// an input or a hand-built duplicate is none of its callers' business).
fn def_inst_of(program: &Program, value: Value) -> Option<(usize, usize)> {
    if program
        .blocks
        .iter()
        .any(|b| b.phis.iter().any(|p| p.value == value))
    {
        return None;
    }
    let mut found = None;
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.writes.iter().any(|&(_, v)| v == value) {
                if found.is_some() {
                    return None;
                }
                found = Some((b, i));
            }
        }
    }
    found
}

/// The defining instruction of `value` when it dominates the use at
/// (`use_block`, `use_inst`) (strictly before it in the same block).
fn def_dominating(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> Option<(usize, usize)> {
    let (b, i) = def_inst_of(program, value)?;
    if dominates(doms, b, use_block) && (b != use_block || i < use_inst) {
        Some((b, i))
    } else {
        None
    }
}

fn exec_is_full(program: &Program, value: Value, hi: bool) -> bool {
    exec_is_full_rec(program, value, hi, &mut std::collections::HashSet::new())
}

fn inst_exec_is_full(program: &Program, inst: &Inst) -> bool {
    inst.read(Reg::S(crate::ir::EXEC))
        .is_none_or(|v| exec_is_full(program, v, false))
        && (!program.wave64
            || inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .is_none_or(|v| exec_is_full(program, v, true)))
}

/// Whether `value`, read as a lane mask half (`hi == false` for lanes `0..31`,
/// `hi == true` for wave64 lanes `32..63`), is true for every lane on every
/// path reaching its uses: the entry EXEC half, a phi of such values, a
/// `saveexec`'s saved copy of one, a scalar `s_mov_b64` / `s_mov_b32` of one or
/// of inline `-1` (`0xFFFFFFFF`), or a mask `and`/`or` of them.
fn exec_is_full_rec(
    program: &Program,
    value: Value,
    hi: bool,
    path: &mut std::collections::HashSet<(Value, bool)>,
) -> bool {
    if hi && !program.wave64 {
        return false;
    }
    if !path.insert((value, hi)) {
        return false;
    }
    let out = exec_is_full_inner(program, value, hi, path);
    path.remove(&(value, hi));
    out
}

fn exec_is_full_inner(
    program: &Program,
    value: Value,
    hi: bool,
    path: &mut std::collections::HashSet<(Value, bool)>,
) -> bool {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let exec_half = if hi { exec_hi } else { exec_lo };
    if program
        .inputs
        .iter()
        .any(|&(r, v)| r == exec_half && v == value)
    {
        return true;
    }
    if let Some(phi) = program
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .find(|p| p.value == value)
    {
        return phi
            .args
            .iter()
            .all(|&arg| exec_is_full_rec(program, arg, hi, path));
    }
    let Some((b, i)) = def_inst_of(program, value) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let full = |v: Option<Value>, hi: bool, path: &mut std::collections::HashSet<(Value, bool)>| {
        v.is_some_and(|v| exec_is_full_rec(program, v, hi, path))
    };
    let op_half_val = |op: &Operand, want_hi: bool| -> Option<Value> {
        match *op {
            Operand::Scalar { code, dwords } => {
                if want_hi && dwords < 2 {
                    None
                } else {
                    inst.read(Reg::S(code + u8::from(want_hi)))
                }
            }
            _ => None,
        }
    };
    let op_half_full = |op: &Operand,
                        want_hi: bool,
                        path: &mut std::collections::HashSet<(Value, bool)>|
     -> bool {
        match *op {
            Operand::Const(193) => true,
            Operand::Literal(u32::MAX) => !matches!(inst.name(), s if s.ends_with("_b64")),
            _ => full(op_half_val(op, want_hi), want_hi, path),
        }
    };
    let non_scc_writes: Vec<(Reg, Value)> = inst
        .writes
        .iter()
        .copied()
        .filter(|&(r, _)| r != Reg::Scc)
        .collect();
    let is_target_dst = if !hi {
        non_scc_writes
            .first()
            .is_some_and(|&(r, v)| v == value && r != exec_hi && r != Reg::S(crate::ir::VCC + 1))
    } else {
        inst.write(exec_hi) == Some(value)
            || non_scc_writes.get(1).is_some_and(|&(_, v)| v == value)
    };
    if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(inst.name())
        && (!is_b32 || !program.wave64)
    {
        if hi && is_b32 {
            return false;
        }
        let saved_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|&(r, _)| !is_exec_reg(r) && r != Reg::Scc)
            .collect();
        let is_saved = if hi {
            saved_writes.get(1).is_some_and(|&(_, v)| v == value)
        } else {
            saved_writes.first().is_some_and(|&(_, v)| v == value)
        };
        if inst.write(exec_half) == Some(value) {
            let old_ok = full(inst.read(exec_half), hi, path);
            let src_ok = operands(inst)
                .first()
                .is_some_and(|op| op_half_full(op, hi, path));
            return match op {
                crate::spirv::exec::SaveExecOp::And => old_ok && src_ok,
                crate::spirv::exec::SaveExecOp::Or => old_ok || src_ok,
                crate::spirv::exec::SaveExecOp::OrN2 => src_ok,
                _ => false,
            };
        } else if is_saved {
            return full(inst.read(exec_half), hi, path);
        } else {
            return false;
        }
    }
    match inst.name() {
        "s_mov_b64" => {
            is_target_dst
                && operands(inst)
                    .first()
                    .is_some_and(|op| op_half_full(op, hi, path))
        }
        "s_mov_b32" => {
            (!program.wave64 || !hi || inst.write(exec_hi) == Some(value))
                && (!hi || !program.wave64 || inst.write(exec_hi) == Some(value))
                && (is_target_dst || (program.wave64 && !hi && inst.write(exec_lo) == Some(value)))
                && operands(inst).first().is_some_and(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        "s_and_b64" => {
            inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && op_half_full(&operands(inst)[0], hi, path)
                && op_half_full(&operands(inst)[1], hi, path)
        }
        "s_and_b32" => {
            (!program.wave64 || inst.write(exec_half) == Some(value))
                && inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && operands(inst)[..2].iter().all(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        "s_or_b64" => {
            inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && (op_half_full(&operands(inst)[0], hi, path)
                    || op_half_full(&operands(inst)[1], hi, path))
        }
        "s_or_b32" => {
            (!program.wave64 || inst.write(exec_half) == Some(value))
                && inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && operands(inst)[..2].iter().any(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        _ => false,
    }
}

/// Whether the EXEC in force at a vector instruction is true for every lane
/// (or the program does not model EXEC there, which is entry's true).
fn vgpr_exec_full(program: &Program, inst: &Inst) -> bool {
    inst_exec_is_full(program, inst)
}

/// Whether a VALU instruction carries no modifier that could change the
/// value its operands name: no SDWA or DPP form, no neg/abs, no clamp or
/// omod, no opsel. The election proof reads raw operand values, so a
/// modified instruction elsewhere in the chain (an SDWA byte select on
/// the wave base, say) would prove a different thread index than the one
/// computed. Scalar instructions carry none of these.
fn unmodified_valu(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.sdwa.is_none()
                && v.dpp.is_none()
                && v.neg == 0
                && v.abs == 0
                && v.neg_hi == 0
                && v.opsel == 0
                && v.opsel_hi == 0
                && !v.clamp
                && v.omod == 0
        }
        _ => true,
    }
}

fn is_zero_value(program: &Program, value: Value) -> bool {
    let Some((b, i)) = def_inst_of(program, value) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    // A vector move under a narrowed EXEC leaves masked lanes with their
    // old register value, so only a scalar move (uniform, unmasked) or a
    // vector move under a proven-full EXEC proves every lane zero.
    let exec_ok = inst.name() == "s_mov_b32" || vgpr_exec_full(program, inst);
    exec_ok
        && unmodified_valu(inst)
        && matches!(inst.name(), "v_mov_b32" | "s_mov_b32")
        && operands(inst)
            .first()
            .and_then(inline_bits)
            .is_some_and(|bits| bits == 0)
}

/// A `v_mbcnt` addend the lane index adds: an inline zero, or a register
/// value proven zero.
fn addend_is_zero(program: &Program, inst: &Inst, op: &Operand) -> bool {
    if inline_bits(op).is_some_and(|bits| bits == 0) {
        return true;
    }
    operand_value(inst, op).is_some_and(|v| is_zero_value(program, v))
}

/// Whether `value` is the lane index within its wave: `v_mbcnt_lo` with the
/// all-ones mask and a zero addend, then `v_mbcnt_hi` of it in wave64, each
/// executed under a full EXEC so masked-off lanes cannot keep a stale value
/// that happens to compare equal later.
fn lane_value(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = lane_value_inner(program, doms, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn lane_value_inner(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.len() < 2 || inline_bits(&ops[0]) != Some(u32::MAX) {
        return false;
    }
    match inst.name() {
        // In wave64 the low count alone is 32 for every lane from 32 up,
        // not the lane index; only the high count completing it is.
        "v_mbcnt_lo_u32_b32" => !program.wave64 && addend_is_zero(program, inst, &ops[1]),
        "v_mbcnt_hi_u32_b32" => {
            program.wave64
                && operand_value(inst, &ops[1])
                    .is_some_and(|v| lane_lo_value(program, doms, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the low-half count of the lane idiom (`v_mbcnt_lo`
/// with the all-ones mask and a zero addend): in wave64 only an
/// intermediate the high count has completed, never the lane itself.
fn lane_lo_value(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = lane_lo_inner(program, doms, value, use_block, use_inst);
    path.remove(&value);
    out
}

fn lane_lo_inner(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    inst.name() == "v_mbcnt_lo_u32_b32"
        && ops.len() >= 2
        && inline_bits(&ops[0]) == Some(u32::MAX)
        && addend_is_zero(program, inst, &ops[1])
}

/// Whether `value` is the wave index (`s3[27:24]`), as a scalar: a
/// bit-field extract of those bits. (The masked field shifted down by
/// `24 - log2 W` is the wave *base*, accepted in `scalar_base_value`.)
fn scalar_wave_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_wave_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn scalar_wave_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    _wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    _path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    inst.name() == "s_bfe_u32"
        && operand_value(inst, &ops[0]) == Some(wave_info)
        && inline_bits(&ops[1]) == Some(24 | 4 << 16)
}

fn scalar_masked_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_masked_inner(program, doms, wave_info, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn scalar_masked_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    _path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    inst.name() == "s_and_b32"
        && ops.len() >= 2
        && ((operand_value(inst, &ops[0]) == Some(wave_info)
            && inline_bits(&ops[1]) == Some(0x0F00_0000))
            || (operand_value(inst, &ops[1]) == Some(wave_info)
                && inline_bits(&ops[0]) == Some(0x0F00_0000)))
}

/// Whether `value` is `wave_index << log2 W` as a scalar: the index shifted
/// left, or the masked field (`wave << 24`) shifted down by `24 - log2 W`,
/// which is the same base value.
fn scalar_base_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_base_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn scalar_base_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    match inst.name() {
        "s_lshl_b32" => {
            inline_bits(&ops[1]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[0]).is_some_and(|v| {
                    scalar_wave_value(program, doms, wave_info, wave, v, b, i, path)
                })
        }
        "s_lshr_b32" => {
            inline_bits(&ops[1]) == Some(24 - wave.trailing_zeros())
                && operand_value(inst, &ops[0])
                    .is_some_and(|v| scalar_masked_wave(program, doms, wave_info, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the wave index as a vector: a copy of the scalar
/// index. (The masked field shifted down is the base, in
/// `vector_base_value`.)
fn vector_wave_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_wave_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn vector_wave_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.is_empty() {
        return false;
    }
    inst.name() == "v_mov_b32"
        && operand_value(inst, &ops[0])
            .is_some_and(|v| scalar_wave_value(program, doms, wave_info, wave, v, b, i, path))
}

fn vector_masked_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_masked_inner(program, doms, wave_info, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn vector_masked_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    inst.name() == "v_mov_b32"
        && operands(inst)
            .first()
            .and_then(|op| operand_value(inst, op))
            .is_some_and(|v| scalar_masked_wave(program, doms, wave_info, v, b, i, path))
}

/// Whether `value` is `wave_index * W` as a vector: the scalar base copied,
/// the vector index shifted left, or the masked field shifted down by
/// `24 - log2 W` (the same base value).
fn vector_base_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_base_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn vector_base_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.is_empty() {
        return false;
    }
    match inst.name() {
        "v_mov_b32" => operand_value(inst, &ops[0])
            .is_some_and(|v| scalar_base_value(program, doms, wave_info, wave, v, b, i, path)),
        "v_lshlrev_b32" => {
            ops.len() >= 2
                && inline_bits(&ops[0]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[1]).is_some_and(|v| {
                    vector_wave_value(program, doms, wave_info, wave, v, b, i, path)
                })
        }
        "v_lshrrev_b32" => {
            ops.len() >= 2
                && inline_bits(&ops[0]) == Some(24 - wave.trailing_zeros())
                && operand_value(inst, &ops[1])
                    .is_some_and(|v| vector_masked_wave(program, doms, wave_info, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the thread index: the lane within the wave plus the
/// wave index shifted left by `log2 W`, in either order, every vector step
/// under a full EXEC and every definition dominating its use.
fn thread_index_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> bool {
    thread_index_rec(
        program,
        doms,
        wave_info,
        wave,
        value,
        use_block,
        use_inst,
        &mut std::collections::HashSet::new(),
    )
}

fn thread_index_rec(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = thread_index_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn thread_index_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    // The wave index as `v_lshl_add_u32`'s shifted source (#378 section
    // 3.1): the extracted index as a scalar, a VGPR copy of it, or either
    // plus a proven-zero addend. A masked field or any other sum is not
    // the extracted index and proves nothing here.
    let wave_index =
        |v: Value, ub: usize, ui: usize, path: &mut std::collections::HashSet<Value>| {
            scalar_wave_value(program, doms, wave_info, wave, v, ub, ui, path)
                || vector_wave_value(program, doms, wave_info, wave, v, ub, ui, path)
                || zero_added_wave(program, doms, wave_info, wave, v, ub, ui, path)
        };
    match inst.name() {
        "v_add_nc_u32" | "v_add_u32" => {
            if ops.len() < 2 {
                return false;
            }
            let (Some(a), Some(c)) = (operand_value(inst, &ops[0]), operand_value(inst, &ops[1]))
            else {
                return false;
            };
            let lane_first = lane_value(program, doms, a, b, i, path)
                && vector_base_value(program, doms, wave_info, wave, c, b, i, path);
            let base_first = vector_base_value(program, doms, wave_info, wave, a, b, i, path)
                && lane_value(program, doms, c, b, i, path);
            lane_first || base_first
        }
        // `D = (S0 << S1) + S2`: `S1` is the constant `log2 W`, `S0` the
        // extracted wave index and `S2` the lane (#378 section 3.1). The
        // opcode already lowers in `alu_spec`; this is a proof extension.
        "v_lshl_add_u32" => {
            ops.len() >= 3
                && inline_bits(&ops[1]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[0]).is_some_and(|v| wave_index(v, b, i, path))
                && operand_value(inst, &ops[2])
                    .is_some_and(|v| lane_value(program, doms, v, b, i, path))
        }
        // `D = (S0 + S1) << S2`: only with `S2 = 0`, where the two addends
        // are the wave base and the lane exactly as in `v_add_nc_u32`.
        "v_add_lshl_u32" => {
            if ops.len() < 3 || inline_bits(&ops[2]) != Some(0) {
                return false;
            }
            let (Some(a), Some(c)) = (operand_value(inst, &ops[0]), operand_value(inst, &ops[1]))
            else {
                return false;
            };
            let lane_first = lane_value(program, doms, a, b, i, path)
                && vector_base_value(program, doms, wave_info, wave, c, b, i, path);
            let base_first = vector_base_value(program, doms, wave_info, wave, a, b, i, path)
                && lane_value(program, doms, c, b, i, path);
            lane_first || base_first
        }
        _ => false,
    }
}

/// Whether `value` is the extracted wave index plus a proven-zero addend
/// (`#378` section 1's bfe+add arm): a vector add under a full EXEC, with
/// no value-changing modifier, of the scalar or vector wave index and an
/// addend `is_zero_value` proves zero. Never a weaker proof.
fn zero_added_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !matches!(inst.name(), "v_add_nc_u32" | "v_add_u32")
        || !vgpr_exec_full(program, inst)
        || !unmodified_valu(inst)
    {
        return false;
    }
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let wave_at = |op: &Operand, path: &mut std::collections::HashSet<Value>| {
        operand_value(inst, op).is_some_and(|v| {
            scalar_wave_value(program, doms, wave_info, wave, v, b, i, path)
                || vector_wave_value(program, doms, wave_info, wave, v, b, i, path)
        })
    };
    (wave_at(&ops[0], path) && addend_is_zero(program, inst, &ops[1]))
        || (wave_at(&ops[1], path) && addend_is_zero(program, inst, &ops[0]))
}

/// Section 5.4's late join form (#362), and its join block. The guard block
/// `G` (the send block's only predecessor) ends in `s_cbranch_execz/execnz`
/// to the send block `S` and the join `J`; `J` has exactly those two
/// predecessors and `S` jumps to `J`, none of them in a loop. The EXEC the
/// branch tests is `old & (thread_index == c)` from a `v_cmpx_eq_u32`, or
/// that compare into a mask and an `s_and_saveexec` of it, where the thread
/// index is the lane plus the wave field shifted left by `log2 W` and the
/// EXEC before the compare is true for every lane. Then the compare holds
/// for exactly the one lane with thread index `c`, so the ballot is
/// non-empty in exactly that lane's wave: that wave alone reaches `S` and
/// publishes the counts, and every other wave reaches `J` directly. A lane
/// predicate, a range, a constant no thread has, an EXEC not proven full
/// and every other placement is `mesh alloc request placement`; an export
/// not past the join (other than the arm's, below) is
/// `mesh export before alloc request`, and an arm export that is not the
/// channel-less position export or the one single-dword primitive export
/// is `mesh arm export`.
fn check_late_join(
    program: &Program,
    wave_info: Option<Value>,
    send: usize,
    send_inst: usize,
    waves: u32,
    wave: u32,
    group_size: u32,
    offset: usize,
    in_loop_body: &[bool],
) -> Result<LateJoin, ShaderError> {
    const PLACEMENT: &str = "mesh alloc request placement";
    let Some(wave_info) = wave_info else {
        return err(offset, PLACEMENT);
    };
    let [guard] = program.blocks[send].preds.as_slice() else {
        return err(offset, PLACEMENT);
    };
    let guard = *guard;
    if guard == send || guard >= program.blocks.len() {
        return err(offset, PLACEMENT);
    }
    let Exit::Branch { taken, not_taken } = program.blocks[guard].exit else {
        return err(offset, PLACEMENT);
    };
    let branch_pos = program.blocks[guard]
        .insts
        .iter()
        .rposition(|i| i.name().starts_with("s_cbranch_"));
    let Some(branch_pos) = branch_pos else {
        return err(offset, PLACEMENT);
    };
    let branch = &program.blocks[guard].insts[branch_pos];
    // The non-empty EXEC path must be the send, the empty path the join.
    let join = match branch.name() {
        "s_cbranch_execz" if not_taken == send && taken != send => taken,
        "s_cbranch_execnz" if taken == send && not_taken != send => not_taken,
        _ => return err(offset, PLACEMENT),
    };
    let mut want_preds = vec![guard, send];
    want_preds.sort_unstable();
    let mut join_preds = if join < program.blocks.len() {
        program.blocks[join].preds.clone()
    } else {
        Vec::new()
    };
    join_preds.sort_unstable();
    // The join must lie on every path: a prefix guard on the wave index
    // that lets whole waves skip `G`..`J` would run the join's barrier and
    // counts set in only some waves (non-uniform control flow, which
    // `OpSetMeshOutputsEXT` forbids), so it is the same placement refusal
    // `mesh barrier placement` uses for a barrier.
    //
    // #378's B form is taken exactly when the send block `S` ends in a
    // wave-uniform branch: one target is the join `J`, the other is the
    // arm block `B`, whose only predecessor is `S` and which jumps to `J`.
    // Every new condition of the B form lives in this branch (design
    // section 3.2's scoping rule): #362's send-block form below is
    // untouched, so its modules stay word-identical.
    let exec_reg = Reg::S(crate::ir::EXEC);
    let (mut arm_block, mut arm_barrier) = (None, None);
    if matches!(program.blocks[send].exit, Exit::Branch { .. }) {
        const BARRIER: &str = "mesh barrier placement";
        let Exit::Branch { taken, not_taken } = program.blocks[send].exit else {
            return err(offset, PLACEMENT);
        };
        let send_branch_pos = program.blocks[send]
            .insts
            .iter()
            .rposition(|i| i.name().starts_with("s_cbranch_"));
        let Some(send_branch_pos) = send_branch_pos else {
            return err(offset, PLACEMENT);
        };
        let send_branch = &program.blocks[send].insts[send_branch_pos];
        if !matches!(
            send_branch.name(),
            "s_cbranch_vccnz" | "s_cbranch_vccz" | "s_cbranch_scc0" | "s_cbranch_scc1"
        ) {
            return err(offset, PLACEMENT);
        }
        let b_block = if taken == join && not_taken != join {
            not_taken
        } else if not_taken == join && taken != join {
            taken
        } else {
            return err(offset, PLACEMENT);
        };
        let mut b_preds = if b_block < program.blocks.len() {
            program.blocks[b_block].preds.clone()
        } else {
            Vec::new()
        };
        b_preds.sort_unstable();
        let mut want_b_preds = vec![guard, send, b_block];
        want_b_preds.sort_unstable();
        if join == 0
            || join == guard
            || join == send
            || join >= program.blocks.len()
            || b_block == 0
            || b_block == guard
            || b_block == send
            || b_block == join
            || b_block >= program.blocks.len()
        {
            return err(offset, PLACEMENT);
        }
        let b_barriers: Vec<(usize, usize)> = program.blocks[b_block]
            .insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.name() == "s_barrier")
            .map(|(ii, i)| (ii, i.machine.offset))
            .collect();
        // An arm barrier in a loop is `mesh barrier placement` however
        // the loop is shaped (design section 4).
        if let Some(&(_, b_off)) = b_barriers.first()
            && in_loop_body.get(b_block).copied().unwrap_or(true)
        {
            return err(b_off, BARRIER);
        }
        if b_preds != [send]
            || program.blocks[b_block].exit != Exit::Jump(join)
            || join_preds != want_b_preds
            || !on_every_path(program, join)
        {
            return err(offset, PLACEMENT);
        }
        // S writes no EXEC: the elected lane's mask is then the branch
        // EXEC throughout the arm, and the stores in S and B are guarded
        // literally by `thread == c`, never by "the block EXEC". An EXEC
        // write in B is refused after the export scan below, so an arm
        // export under a restored EXEC keeps #362's `mesh arm export`
        // name; the deferred B-write check is gated on the arm block
        // exactly like every other B-form condition.
        if program.blocks[send]
            .insts
            .iter()
            .any(|i| i.writes.iter().any(|&(r, _)| r == exec_reg))
        {
            return err(offset, PLACEMENT);
        }
        // The join holds the program's own barrier, which stays a normal
        // uniform barrier; without it the dropped arm barrier has no
        // rendezvous to be subsumed by.
        if !program.blocks[join]
            .insts
            .iter()
            .any(|i| i.name() == "s_barrier")
        {
            return err(offset, BARRIER);
        }
        if let Some(inst) = program.blocks[send]
            .insts
            .iter()
            .find(|i| i.name() == "s_barrier")
        {
            return err(inst.machine.offset, BARRIER);
        }
        if b_barriers.len() > 1 {
            return err(b_barriers[1].1, BARRIER);
        }
        if b_barriers.first().is_some() {
            // No LDS/GDS and no buffer/flat/image access reachable from
            // `G` (design section 3.3): the dropped barrier's only
            // remaining difference from the join barrier is the
            // terminated-wave wait after J, observable only through
            // cross-wave memory reachable from `G`.
            if let Some(mem_off) = memory_access_reachable_from(program, guard) {
                return err(mem_off, BARRIER);
            }
        }
        if in_loop_body.get(guard).copied().unwrap_or(true)
            || in_loop_body.get(send).copied().unwrap_or(true)
            || in_loop_body.get(b_block).copied().unwrap_or(true)
            || in_loop_body.get(join).copied().unwrap_or(true)
        {
            return err(offset, PLACEMENT);
        }
        arm_block = Some(b_block);
        arm_barrier = b_barriers.first().map(|&(ii, _)| (b_block, ii));
    } else if join == 0
        || join == guard
        || join == send
        || join >= program.blocks.len()
        || program.blocks[send].exit != Exit::Jump(join)
        || join_preds != want_preds
        || in_loop_body.get(guard).copied().unwrap_or(true)
        || in_loop_body.get(send).copied().unwrap_or(true)
        || in_loop_body.get(join).copied().unwrap_or(true)
        || !on_every_path(program, join)
    {
        return err(offset, PLACEMENT);
    }
    let doms = dominators(program);
    let exec_reg = Reg::S(crate::ir::EXEC);
    let Some(branch_exec) = branch.read(exec_reg) else {
        return err(offset, PLACEMENT);
    };
    let Some((def_b, def_i)) = def_dominating(program, &doms, branch_exec, guard, branch_pos)
    else {
        return err(offset, PLACEMENT);
    };
    let def = &program.blocks[def_b].insts[def_i];
    // The compare feeding the branch EXEC, and the EXEC before it, whose
    // elected lane must be active for the ballot to be non-empty there.
    let (cmp_b, cmp_i, cmp_exec_inst) = match def.name() {
        "v_cmpx_eq_u32" => (def_b, def_i, def),
        "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
            let ops = operands(def);
            let Some(mask_value) = ops.first().and_then(|op| operand_value(def, op)) else {
                return err(offset, PLACEMENT);
            };
            let Some((mb, mi)) = def_dominating(program, &doms, mask_value, def_b, def_i) else {
                return err(offset, PLACEMENT);
            };
            let mask_def = &program.blocks[mb].insts[mi];
            if !matches!(mask_def.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32") {
                return err(offset, PLACEMENT);
            }
            let cmp_old = mask_def.read(exec_reg);
            let save_old = def.read(exec_reg);
            let same_exec = save_old == cmp_old
                && (!program.wave64
                    || def.read(Reg::S(crate::ir::EXEC + 1))
                        == mask_def.read(Reg::S(crate::ir::EXEC + 1)));
            if !same_exec && !inst_exec_is_full(program, def) {
                return err(offset, PLACEMENT);
            }
            (mb, mi, mask_def)
        }
        _ => return err(offset, PLACEMENT),
    };
    if !inst_exec_is_full(program, cmp_exec_inst) {
        return err(offset, PLACEMENT);
    }
    let cmp = &program.blocks[cmp_b].insts[cmp_i];
    if !unmodified_valu(cmp) {
        return err(offset, PLACEMENT);
    }
    let ops = operands(cmp);
    if ops.len() < 2 {
        return err(offset, PLACEMENT);
    }
    let elected =
        [(0usize, 1usize), (1usize, 0usize)]
            .iter()
            .find_map(|&(value_idx, const_idx)| {
                let c = inline_bits(&ops[const_idx])?;
                if !matches!(ops[value_idx], Operand::Vector { .. }) {
                    return None;
                }
                let value = operand_value(cmp, &ops[value_idx])?;
                thread_index_value(program, &doms, wave_info, wave, value, cmp_b, cmp_i)
                    .then_some(c)
            });
    let Some(elected) = elected else {
        return err(offset, PLACEMENT);
    };
    if elected >= group_size || elected / wave >= waves {
        return err(offset, PLACEMENT);
    }
    // Exports: past the join, or the arm between the send and the join. A
    // channel-less position export stores nothing and is dropped; the one
    // single-dword primitive export is snapshotted and replayed at the join
    // under `thread == elected`. Any other arm export is refused by name.
    let mut arm_prim = None;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if inst.name() != "exp" {
                continue;
            }
            // #378's third relaxation: in the B form the arm block `B`
            // holds arm exports too. A primitive export in `S` of that
            // branching shape is refused (its snapshot slot is written in
            // `S` before the branch); a channel-less position export
            // there still stores nothing and is dropped.
            let in_send_arm = bi == send && ii > send_inst;
            let in_b_arm = arm_block == Some(bi);
            if in_send_arm || in_b_arm {
                let Fields::Exp { target, src, .. } = inst.fields else {
                    return err(inst.machine.offset, "exp");
                };
                let enabled = src.map(|s| s.is_some());
                match target {
                    12 if enabled == [false; 4] => {}
                    20 if arm_prim.is_none() && !(in_send_arm && arm_block.is_some()) => {
                        arm_prim = Some((bi, ii))
                    }
                    _ => return err(inst.machine.offset, "mesh arm export"),
                }
                continue;
            }
            if !dominates(&doms, join, bi) {
                return err(inst.machine.offset, "mesh export before alloc request");
            }
        }
    }
    // The snapshot is guarded by the EXEC in force at the arm primitive, so
    // that EXEC must be the branch's value: an EXEC write in the send block
    // (a restore, say) would let every lane of the elected wave store to
    // the one snapshot word, and which word survived would be a race.
    if let Some((bi, ii)) = arm_prim {
        let inst = &program.blocks[bi].insts[ii];
        if inst.read(exec_reg) != Some(branch_exec) {
            return err(inst.machine.offset, "mesh arm export");
        }
    }
    // #378 (B form only, gated on the arm block): B writes no EXEC either.
    // Deferred past the arm-export check above so a primitive exported
    // under a restored EXEC in B is `mesh arm export` (above), while an
    // EXEC write in B anywhere else is `mesh alloc request placement`.
    if let Some(b_block) = arm_block
        && program.blocks[b_block]
            .insts
            .iter()
            .any(|i| i.writes.iter().any(|&(r, _)| r == exec_reg))
    {
        return err(offset, PLACEMENT);
    }
    Ok(LateJoin {
        join,
        elected,
        arm_prim,
        arm_block,
        arm_barrier,
    })
}

/// Whether `name` is an LDS/GDS access or a buffer/flat/image load,
/// store or atomic (#378 section 3.3's reachable-from-`G` scope).
fn is_cross_wave_memory(name: &str) -> bool {
    name != "ds_nop"
        && (name.starts_with("ds_")
            || name.starts_with("gds_")
            || name.starts_with("buffer_")
            || name.starts_with("flat_")
            || name.starts_with("global_")
            || name.starts_with("image_")
            || name.starts_with("tbuffer_")
            || name.starts_with("s_buffer_load")
            || name.starts_with("s_load_")
            || name.starts_with("scratch_")
            || name.starts_with("s_scratch_")
            || name.starts_with("s_atomic_"))
}

/// The offset of the first cross-wave memory access in any block
/// reachable from `from` (inclusive), if one exists.
fn memory_access_reachable_from(program: &Program, from: usize) -> Option<usize> {
    let mut seen = vec![false; program.blocks.len()];
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(b) = stack.pop() {
        for inst in &program.blocks[b].insts {
            if is_cross_wave_memory(inst.name()) {
                return Some(inst.machine.offset);
            }
        }
        for t in program.blocks[b].exit.successors() {
            if t < program.blocks.len() && !seen[t] {
                seen[t] = true;
                stack.push(t);
            }
        }
    }
    None
}

/// `s3` is `{TGsize, WaveInSubgroup[27:24], GSWaveID, GSPrimCount, ESVertCount}`
/// (RFC 0014 section 3), and the guide does not say what its other fields hold
/// for a mesh dispatch: only a bit-field extract of bits 27:24, or a mask of
/// exactly those bits, is accepted (section 5.2, `mesh wave info field`).
fn check_wave_info_use(inst: &Inst) -> Result<(), ShaderError> {
    let ops = operands(inst);
    let literal = |o: Option<&Operand>| o.and_then(inline_bits);
    let ok = match inst.name() {
        "s_bfe_u32" => literal(ops.get(1)) == Some(24 | 4 << 16),
        "s_and_b32" => ops
            .iter()
            .filter_map(|o| inline_bits(o))
            .any(|m| m == 0x0F00_0000),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        err(inst.machine.offset, "mesh wave info field")
    }
}

/// The ids a mesh module reserves before the header is written.
pub(super) struct MeshIds {
    pub(super) workgroup_id: Option<u32>,
    pub(super) num_workgroups: Option<u32>,
    /// `SubgroupId`, in a wave-state module.
    subgroup_id: Option<u32>,
    position: u32,
    position_block: u32,
    params: Vec<(u8, u32)>,
    indices: u32,
    position_array: u32,
    param_array: u32,
    index_array: u32,
    uvec3_out: u32,
    f32_out: u32,
    v4float_out: u32,
    position_ptr: u32,
    param_ptr: u32,
    index_ptr: u32,
    init_fn: u32,
    init_ty: u32,
    prim_fn: u32,
    prim_ty: u32,
    store_ty: u32,
    stores: Vec<((VertexOut, u8), u32)>,
    /// The join form's one `Workgroup` word and the helper that publishes `M0`
    /// into it (section 5.4); ids are 0 in a group of one wave.
    shared: u32,
    shared_ptr: u32,
    publish_fn: u32,
    publish_ty: u32,
    /// The late form's arm primitive snapshot (#362): a second `Workgroup`
    /// word and its guarded publisher, reserved only when the arm holds a
    /// primitive export, so every other form keeps its ids.
    arm_shared: u32,
    arm_shared_ptr: u32,
    arm_publish_fn: u32,
    /// The B form's valid flag (#378): one more `Workgroup` word, declared
    /// only for that form. `S` stores 0 into it (and into `arm_shared`),
    /// `B` stores the primitive word then 1, and the join replays only
    /// under `valid && thread == c && c < P'`. Ids are 0 outside the B form.
    valid: u32,
    /// The B form's arm initialiser and guarded loader helpers (#378):
    /// the initialiser stores `value = valid = 0`, the loader loads
    /// `value` inside its guard. Ids are 0 outside the B form.
    arm_init_fn: u32,
    arm_load_fn: u32,
    arm_load_ty: u32,
    arm_load_ptr: u32,
    /// Optional `position_block` auxiliary built-in array types (`0` when unused).
    clip_array: u32,
    cull_array: u32,
}

/// The plan, its ids and the pointer type the body needs, together.
pub(super) struct MeshEmit {
    pub(super) plan: MeshPlan,
    pub(super) ids: MeshIds,
}

impl MeshEmit {
    pub(super) fn reserve(plan: MeshPlan, w: &mut Writer) -> Self {
        let multi = plan.join.is_some();
        // The B form's snapshot words and helpers exist only when the
        // arm holds a primitive to snapshot (#378 section 3.4).
        let b_prim = plan.late_arm_block.is_some() && plan.late_arm_prim.is_some();
        let mut id = || w.id();
        let clip_len = plan.pos_summary.clip_distance_len;
        let cull_len = plan.pos_summary.cull_distance_len;
        let clip_array = if clip_len > 0 { id() } else { 0 };
        let cull_array = if cull_len > 0 {
            if cull_len == clip_len {
                clip_array
            } else {
                id()
            }
        } else {
            0
        };
        let ids = MeshIds {
            workgroup_id: plan.uses_group().then(&mut id),
            num_workgroups: plan.uses_group().then(&mut id),
            subgroup_id: plan.wave_state.then(&mut id),
            position: id(),
            position_block: id(),
            params: plan.params.iter().map(|&k| (k, id())).collect(),
            indices: id(),
            position_array: id(),
            param_array: id(),
            index_array: id(),
            uvec3_out: id(),
            f32_out: id(),
            v4float_out: id(),
            position_ptr: id(),
            param_ptr: id(),
            index_ptr: id(),
            init_fn: id(),
            init_ty: id(),
            prim_fn: id(),
            prim_ty: id(),
            store_ty: id(),
            stores: plan.stores.iter().map(|&key| (key, id())).collect(),
            shared: if multi { id() } else { 0 },
            shared_ptr: if multi { id() } else { 0 },
            publish_fn: if multi { id() } else { 0 },
            publish_ty: if multi { id() } else { 0 },
            arm_shared: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            arm_shared_ptr: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            arm_publish_fn: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            valid: if b_prim { id() } else { 0 },
            arm_init_fn: if b_prim { id() } else { 0 },
            arm_load_fn: if b_prim { id() } else { 0 },
            arm_load_ty: if b_prim { id() } else { 0 },
            arm_load_ptr: if b_prim { id() } else { 0 },
            clip_array,
            cull_array,
        };
        Self { plan, ids }
    }

    pub(super) fn shape(&self) -> MeshShape {
        self.plan.shape
    }

    /// Every `Input` and `Output` global the entry point lists (SPIR-V 1.6).
    pub(super) fn interface(&self) -> Vec<u32> {
        let ids = &self.ids;
        let mut list = vec![ids.position, ids.indices];
        list.extend(ids.params.iter().map(|&(_, var)| var));
        list.extend(ids.workgroup_id);
        list.extend(ids.num_workgroups);
        list.extend(ids.subgroup_id);
        if self.plan.join.is_some() {
            list.push(ids.shared);
        }
        if ids.arm_shared != 0 {
            list.push(ids.arm_shared);
        }
        if ids.valid != 0 {
            list.push(ids.valid);
        }
        list
    }

    pub(super) fn execution_modes(&self, w: &mut Writer, main: u32) {
        let s = self.plan.shape;
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_LOCAL_SIZE, s.group_size, 1, 1],
        );
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_OUTPUT_VERTICES, s.max_vertices],
        );
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_OUTPUT_PRIMITIVES, s.max_primitives],
        );
        w.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_OUTPUT_TRIANGLES]);
    }

    pub(super) fn decorate(&self, w: &mut Writer) {
        let ids = &self.ids;
        let builtin = |w: &mut Writer, var: u32, which: u32| {
            w.op(OP_DECORATE, &[var, 11, which]);
        };
        w.op(OP_DECORATE, &[ids.position_block, 2]);
        w.op(
            OP_MEMBER_DECORATE,
            &[ids.position_block, 0, 11, BUILTIN_POSITION],
        );
        let layout = self.plan.pos_block_layout();
        if let Some(m) = layout.point_size_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_POINT_SIZE],
            );
        }
        if let Some(m) = layout.clip_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_CLIP_DISTANCE],
            );
        }
        if let Some(m) = layout.cull_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_CULL_DISTANCE],
            );
        }
        builtin(w, ids.indices, BUILTIN_PRIMITIVE_TRIANGLE_INDICES);
        for &(k, var) in &ids.params {
            w.op(OP_DECORATE, &[var, DECORATION_LOCATION, u32::from(k)]);
        }
        if let Some(var) = ids.workgroup_id {
            builtin(w, var, BUILTIN_WORKGROUP_ID);
        }
        if let Some(var) = ids.num_workgroups {
            builtin(w, var, BUILTIN_NUM_WORKGROUPS);
        }
        if let Some(var) = ids.subgroup_id {
            builtin(w, var, BUILTIN_SUBGROUP_ID);
        }
    }
}

impl StageEmit<'_> {
    /// The thread index (section 5.2): `LocalInvocationIndex` in lane-local
    /// mode, where in a group of one wave it is also the lane and in a group
    /// of several the lane is its remainder by the wave width
    /// (`subgroup_lane_id`); `SubgroupId * W + lane` in wave-state mode.
    fn mesh_thread_index(&self, w: &mut Writer, off: usize) -> Result<u32, ShaderError> {
        let mesh = self.mesh_emit();
        if let Some(subgroup) = mesh.ids.subgroup_id {
            let (lane, id) = (self.subgroup_lane_id(w, off)?, w.id());
            w.op(OP_LOAD, &[self.u32_type, id, subgroup]);
            let width = self.constant(Ty::U32, mesh.plan.wave, off)?;
            let base = self.mesh_op(w, OP_IMUL, id, width);
            return Ok(self.mesh_op(w, OP_IADD, base, lane));
        }
        let variable = self.subgroup_lane.ok_or(ShaderError::Unsupported {
            offset: off,
            what: "subgroup lane id",
        })?;
        let id = w.id();
        w.op(OP_LOAD, &[self.u32_type, id, variable]);
        Ok(id)
    }

    fn mesh_op(&self, w: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = w.id();
        w.op(op, &[self.u32_type, id, a, b]);
        id
    }

    fn mesh_glsl(&self, w: &mut Writer, inst: u32, a: u32, b: u32) -> u32 {
        let id = w.id();
        w.op(OP_EXT_INST, &[self.u32_type, id, self.glsl, inst, a, b]);
        id
    }

    fn mesh_part(&self, w: &mut Writer, v: u32, i: u32) -> u32 {
        let id = w.id();
        w.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, id, v, i]);
        id
    }

    fn mesh_emit(&self) -> &MeshEmit {
        self.mesh.expect("mesh stage")
    }

    /// `Input::MeshGroup` and `Input::MergedWaveInfo` (sections 5.2 and 5.3).
    pub(super) fn emit_mesh_inputs(
        &self,
        w: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
    ) -> Result<(), ShaderError> {
        let Some(mesh) = self.mesh else {
            return Ok(());
        };
        if let Some(value) = mesh.plan.wave_info_value() {
            // The wave index sits in `s3[27:24]` and nothing else is read
            // (`check_wave_info_use`): `SubgroupId` in wave-state mode,
            // `LocalInvocationIndex / W` in a lane-local group of several
            // waves (section 5.2), 0 in one wave.
            let slot = self.slot(value, 0)?;
            if let Some(subgroup) = mesh.ids.subgroup_id {
                let (id, place) = (w.id(), self.constant(Ty::U32, 24, 0)?);
                w.op(OP_LOAD, &[self.u32_type, id, subgroup]);
                w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, slot, id, place]);
            } else if mesh.plan.join_block().is_some() {
                let thread = self.mesh_thread_index(w, 0)?;
                let log = self.constant(Ty::U32, mesh.plan.wave.trailing_zeros(), 0)?;
                let wave = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, thread, log);
                let place = self.constant(Ty::U32, 24, 0)?;
                w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, slot, wave, place]);
            } else {
                w.op(OP_COPY_OBJECT, &[self.u32_type, slot, self.zero]);
            }
            defined.insert(value);
        }
        if let (Some(value), Some(wg_var), Some(nw_var)) = (
            mesh.plan.group_value(),
            mesh.ids.workgroup_id,
            mesh.ids.num_workgroups,
        ) {
            let (wg, nw) = (w.id(), w.id());
            w.op(OP_LOAD, &[self.vec3_type, wg, wg_var]);
            w.op(OP_LOAD, &[self.vec3_type, nw, nw_var]);
            let (x, y, z) = (
                self.mesh_part(w, wg, 0),
                self.mesh_part(w, wg, 1),
                self.mesh_part(w, wg, 2),
            );
            let (nx, ny) = (self.mesh_part(w, nw, 0), self.mesh_part(w, nw, 1));
            let (y_rows, plane) = (
                self.mesh_op(w, OP_IMUL, y, nx),
                self.mesh_op(w, OP_IMUL, nx, ny),
            );
            let z_planes = self.mesh_op(w, OP_IMUL, z, plane);
            let (xy, flat) = (w.id(), w.id());
            w.op(OP_IADD, &[self.u32_type, xy, x, y_rows]);
            w.op(OP_IADD, &[self.u32_type, flat, xy, z_planes]);
            let g = self.constant(Ty::U32, mesh.plan.shape.group_size, 0)?;
            let slot = self.slot(value, 0)?;
            w.op(OP_IMUL, &[self.u32_type, slot, flat, g]);
            defined.insert(value);
        }
        Ok(())
    }

    /// `s_sendmsg` message 9 (section 5.4). In a group of one wave it sets the
    /// outputs here; in a group of several the sending wave's lane 0 publishes
    /// `M0` and the join sets them.
    pub(super) fn mesh_sendmsg(
        &self,
        w: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let mesh = self.mesh_emit();
        let m0 = inst
            .read(Reg::S(crate::ir::M0))
            .filter(|v| defined.contains(v))
            .ok_or(ShaderError::Unsupported {
                offset: off,
                what: "m0 is not defined",
            })?;
        let m0 = self.coerce(w, self.slot(m0, off)?, self.ty(m0), Ty::U32);
        if mesh.plan.join_block().is_none() {
            return self.mesh_set_outputs(w, m0, off);
        }
        let lane = self.subgroup_lane_id(w, off)?;
        let first = w.id();
        w.op(OP_I_EQUAL, &[self.bool_type, first, lane, self.zero]);
        let call = w.id();
        w.op(
            OP_FUNCTION_CALL,
            &[self.void_type, call, mesh.ids.publish_fn, first, m0],
        );
        // #378 section 3.4: in `S`, before the wave-uniform branch, the
        // elected thread alone stores `valid = 0` and `value = 0`, so the
        // join never reads an unwritten word when the gate is false.
        // Guarded literally by `thread == c`, never `lane == 0`.
        if mesh.ids.arm_init_fn != 0 {
            let elected = mesh.plan.late_elected().expect("a B-form arm prim");
            let n = self.mesh_thread_index(w, off)?;
            let c = self.constant(Ty::U32, elected, off)?;
            let is_elected = w.id();
            w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
            let call = w.id();
            w.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    call,
                    mesh.ids.arm_init_fn,
                    is_elected,
                    self.zero,
                ],
            );
        }
        Ok(())
    }

    /// The join of section 5.4, at the start of the block every invocation of
    /// the group reaches after the guarded send: the barrier, the published
    /// word, and the outputs.
    pub(super) fn mesh_join(&self, w: &mut Writer, block: usize) -> Result<(), ShaderError> {
        let Some(mesh) = self.mesh else {
            return Ok(());
        };
        if mesh.plan.join_block() != Some(block) {
            return Ok(());
        }
        let off = self.program.blocks[block].offset;
        let scope = self.constant(Ty::U32, SCOPE_WORKGROUP, off)?;
        let semantics = self.constant(Ty::U32, MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE, off)?;
        w.op(OP_CONTROL_BARRIER, &[scope, scope, semantics]);
        let m0 = w.id();
        w.op(OP_LOAD, &[self.u32_type, m0, mesh.ids.shared]);
        self.mesh_set_outputs(w, m0, off)?;
        // The late form's arm primitive (#362): replay the word the elected
        // lane snapshotted between the send and the join, now that the
        // counts are set and the slots initialised, under that lane's
        // thread index alone. No other lane re-emits it.
        if mesh.plan.late_arm_prim().is_some() {
            let elected = mesh.plan.late_elected().expect("a late arm prim");
            let (vertices, primitives) = self.mesh_counts.get().expect("the join set counts");
            let n = self.mesh_thread_index(w, off)?;
            let c = self.constant(Ty::U32, elected, off)?;
            let is_elected = w.id();
            w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
            // #378 section 3.4, at the join in order (barrier, counts,
            // clamp, `OpSetMeshOutputsEXT`, slot initialisation above):
            // replay only under `valid && thread == c && c < P'`, with the
            // `value` load inside that guard (the loader helper's branch,
            // so this block is never split). #362's form loads directly.
            if mesh.ids.valid != 0 {
                let in_range = w.id();
                w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, c, primitives]);
                let valid_word = w.id();
                w.op(OP_LOAD, &[self.u32_type, valid_word, mesh.ids.valid]);
                let has_valid = w.id();
                w.op(
                    OP_I_NOT_EQUAL,
                    &[self.bool_type, has_valid, valid_word, self.zero],
                );
                let valid_elected = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, valid_elected, has_valid, is_elected],
                );
                let allowed = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, allowed, valid_elected, in_range],
                );
                let word = w.id();
                w.op(
                    OP_FUNCTION_CALL,
                    &[self.u32_type, word, mesh.ids.arm_load_fn, allowed],
                );
                self.mesh_prim_call(w, word, n, allowed, vertices, off)?;
            } else {
                let in_range = w.id();
                w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, n, primitives]);
                let allowed = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, allowed, is_elected, in_range],
                );
                let word = w.id();
                w.op(OP_LOAD, &[self.u32_type, word, mesh.ids.arm_shared]);
                self.mesh_prim_call(w, word, n, allowed, vertices, off)?;
            }
        }
        Ok(())
    }

    /// One primitive store (section 5.6): decode `word`'s three 9-bit
    /// indices and the cull bit, cull an index at or past `vertices`, and
    /// call the guarded store for slot `n` under `cond`.
    fn mesh_prim_call(
        &self,
        w: &mut Writer,
        word: u32,
        n: u32,
        cond: u32,
        vertices: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        let mesh = self.mesh_emit();
        let c = |bits| self.constant(Ty::U32, bits, off);
        let mask = c(0x1FF)?;
        let i0 = self.mesh_op(w, OP_BITWISE_AND, word, mask);
        let s10 = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(10)?);
        let i1 = self.mesh_op(w, OP_BITWISE_AND, s10, mask);
        let s20 = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(20)?);
        let i2 = self.mesh_op(w, OP_BITWISE_AND, s20, mask);
        let top = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(31)?);
        let culled_bit = w.id();
        w.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, culled_bit, top, self.zero],
        );
        let m01 = self.mesh_glsl(w, GLSL_UMAX, i0, i1);
        let highest = self.mesh_glsl(w, GLSL_UMAX, m01, i2);
        let outside = w.id();
        w.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, outside, highest, vertices],
        );
        let culled = w.id();
        w.op(
            OP_LOGICAL_OR,
            &[self.bool_type, culled, culled_bit, outside],
        );
        let kept = |w: &mut Writer, i: u32| {
            let id = w.id();
            w.op(OP_SELECT, &[self.u32_type, id, culled, self.zero, i]);
            id
        };
        let (k0, k1, k2) = (kept(w, i0), kept(w, i1), kept(w, i2));
        let call = w.id();
        w.op(
            OP_FUNCTION_CALL,
            &[self.void_type, call, mesh.ids.prim_fn, cond, n, k0, k1, k2],
        );
        Ok(())
    }

    /// Clamp the requested counts, set the mesh outputs and initialise every
    /// primitive slot to `(0, 0, 0)` (section 5.4).
    fn mesh_set_outputs(&self, w: &mut Writer, m0: u32, off: usize) -> Result<(), ShaderError> {
        let mesh = self.mesh_emit();
        let c = |bits| self.constant(Ty::U32, bits, off);
        let shape = mesh.shape();
        let vertices = self.mesh_op(w, OP_BITWISE_AND, m0, c(0x3FF)?);
        let vertices = self.mesh_glsl(w, GLSL_UMIN, vertices, c(shape.max_vertices)?);
        let shifted = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, m0, c(12)?);
        let primitives = self.mesh_op(w, OP_BITWISE_AND, shifted, c(0x7FF)?);
        let primitives = self.mesh_glsl(w, GLSL_UMIN, primitives, c(shape.max_primitives)?);
        let none = w.id();
        w.op(OP_I_EQUAL, &[self.bool_type, none, vertices, self.zero]);
        let primitives_id = w.id();
        w.op(
            OP_SELECT,
            &[self.u32_type, primitives_id, none, self.zero, primitives],
        );
        w.op(OP_SET_MESH_OUTPUTS, &[vertices, primitives_id]);
        let n = self.mesh_thread_index(w, off)?;
        let call = w.id();
        if mesh.plan.has_pos_aux_init {
            w.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    call,
                    mesh.ids.init_fn,
                    primitives_id,
                    vertices,
                    n,
                ],
            );
        } else {
            w.op(
                OP_FUNCTION_CALL,
                &[self.void_type, call, mesh.ids.init_fn, primitives_id, n],
            );
        }
        self.mesh_counts.set(Some((vertices, primitives_id)));
        Ok(())
    }

    /// `exp pos0`, `exp param<k>` and `exp prim` (sections 5.5 and 5.6).
    pub(super) fn mesh_exp(
        &self,
        w: &mut Writer,
        def: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let mesh = self.mesh_emit();
        let Fields::Exp {
            target, src, compr, ..
        } = inst.fields
        else {
            return err(off, "exp");
        };
        let kind = export_kind(target, off, mesh.plan.widths.position_outputs())?;
        // The late form's arm exports (#362) run before the counts are set
        // at the join, so they cannot write an `Output` here. The arm
        // primitive's word is snapshotted under the EXEC in force (the
        // elected lane alone) and replayed at the join; a channel-less
        // position export stores nothing wherever it stands, so it is
        // dropped. `check_late_join` has already refused every other arm
        // export by name.
        if mesh.plan.late_arm_prim() == Some(site) {
            let word = self.operand(w, def, src[0].expect("planned"), Ty::U32, inst)?;
            // #378 section 3.4: in `B` the stores are guarded literally by
            // `thread == c`, never `lane == 0` and not by "the block EXEC"
            // (which equals `{c}` only because S and B write no EXEC).
            // #362's send-block form keeps its EXEC guard word-identical.
            let allowed = if mesh.plan.late_arm_block().is_some() {
                let elected = mesh.plan.late_elected().expect("a B-form arm prim");
                let n = self.mesh_thread_index(w, off)?;
                let c = self.constant(Ty::U32, elected, off)?;
                let is_elected = w.id();
                w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
                is_elected
            } else {
                match self.exec_mask(w, def, inst)? {
                    Some(exec) => exec,
                    None => self.true_id,
                }
            };
            let call = w.id();
            w.op(
                OP_FUNCTION_CALL,
                &[self.void_type, call, mesh.ids.arm_publish_fn, allowed, word],
            );
            return Ok(());
        }
        if mesh.plan.late_elected().is_some()
            && matches!(kind, ExportKind::Vertex(VertexOut::Position))
            && src.iter().all(|s| s.is_none())
        {
            return Ok(());
        }
        let (vertices, primitives) = self.mesh_counts.get().ok_or(ShaderError::Unsupported {
            offset: off,
            what: "mesh export before alloc request",
        })?;
        let n = self.mesh_thread_index(w, off)?;
        let limit = match kind {
            ExportKind::Vertex(_) => vertices,
            ExportKind::Primitive => primitives,
        };
        let in_range = w.id();
        w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, n, limit]);
        let cond = match self.exec_mask(w, def, inst)? {
            Some(exec) => {
                let both = w.id();
                w.op(OP_LOGICAL_AND, &[self.bool_type, both, exec, in_range]);
                both
            }
            None => in_range,
        };
        match kind {
            ExportKind::Vertex(VertexOut::Param(row)) => {
                let (slots, en, loc1, write_slot0) =
                    self.widen_row_slots(w, def, inst, row, &src, compr, &mesh.plan.widths)?;
                let mut call_store = |out: VertexOut, mask: u8, ch: [u32; 4]| {
                    let function = mesh.ids.stores.iter().find(|(key, _)| *key == (out, mask));
                    let &(_, function) = function.expect("a planned store");
                    let call = w.id();
                    w.op(
                        OP_FUNCTION_CALL,
                        &[
                            self.void_type,
                            call,
                            function,
                            cond,
                            n,
                            ch[0],
                            ch[1],
                            ch[2],
                            ch[3],
                        ],
                    );
                };
                if write_slot0 {
                    let loc0 = mesh.plan.widths.primary_location(row);
                    call_store(VertexOut::Param(loc0), en[0], slots[0]);
                }
                if let Some(loc1) = loc1 {
                    call_store(VertexOut::Param(loc1), en[1], slots[1]);
                }
            }
            ExportKind::Vertex(out) => {
                let mut ch = [self.constant(Ty::F32, 0, off)?; 4];
                for (slot, op) in ch.iter_mut().zip(src) {
                    if let Some(op) = op {
                        *slot = self.operand(w, def, op, Ty::F32, inst)?;
                    }
                }
                if out == VertexOut::Position && self.flip_y && src[1].is_some() {
                    let flipped = w.id();
                    w.op(127, &[self.f32_type, flipped, ch[1]]);
                    ch[1] = flipped;
                }
                let en = (0..4).fold(0u8, |m, i| m | u8::from(src[i].is_some()) << i);
                let function = mesh.ids.stores.iter().find(|(key, _)| *key == (out, en));
                let &(_, function) = function.expect("a planned store");
                let call = w.id();
                w.op(
                    OP_FUNCTION_CALL,
                    &[
                        self.void_type,
                        call,
                        function,
                        cond,
                        n,
                        ch[0],
                        ch[1],
                        ch[2],
                        ch[3],
                    ],
                );
            }
            ExportKind::Primitive => {
                let word = self.operand(w, def, src[0].expect("planned"), Ty::U32, inst)?;
                self.mesh_prim_call(w, word, n, cond, vertices, off)?;
            }
        }
        Ok(())
    }

    /// `s_barrier` in a mesh program (#378 section 3.3): the B form's one
    /// arm barrier emits nothing, keyed to the accepted B-form late join
    /// (`late_arm_barrier`); every other barrier is the normal uniform
    /// `OpControlBarrier`, J's own included.
    pub(super) fn mesh_barrier(
        &self,
        w: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        if let Some(mesh) = self.mesh
            && mesh.plan.late_arm_barrier() == Some(site)
        {
            return Ok(());
        }
        self.lds_barrier(w, inst)
    }
}

/// The mesh module's types, output variables and helper functions. The caller
/// has already declared the scalar types, `uvec3` and the constants.
pub(super) struct MeshTypes<'a> {
    pub(super) void: u32,
    pub(super) u32_type: u32,
    pub(super) f32_type: u32,
    pub(super) bool_type: u32,
    pub(super) vec3_type: u32,
    pub(super) v4float: u32,
    pub(super) input_vec3_pointer: u32,
    pub(super) input_u32_pointer: u32,
    pub(super) constants: &'a HashMap<u32, u32>,
    pub(super) zero: u32,
    pub(super) f32_zero: Option<u32>,
    pub(super) true_id: u32,
}

impl MeshEmit {
    /// Types and `Output` variables. Called where the graphics outputs are.
    pub(super) fn emit_decls(&self, w: &mut Writer, t: &MeshTypes<'_>) {
        let ids = &self.ids;
        let s = self.plan.shape;
        let len = |n: u32| t.constants[&n];
        if ids.clip_array != 0 {
            w.op(
                OP_TYPE_ARRAY,
                &[
                    ids.clip_array,
                    t.f32_type,
                    len(self.plan.pos_summary.clip_distance_len),
                ],
            );
        }
        if ids.cull_array != 0 && ids.cull_array != ids.clip_array {
            w.op(
                OP_TYPE_ARRAY,
                &[
                    ids.cull_array,
                    t.f32_type,
                    len(self.plan.pos_summary.cull_distance_len),
                ],
            );
        }
        let mut struct_ops = vec![ids.position_block, t.v4float];
        if self.plan.pos_summary.uses_point_size {
            struct_ops.push(t.f32_type);
        }
        if ids.clip_array != 0 {
            struct_ops.push(ids.clip_array);
        }
        if ids.cull_array != 0 {
            struct_ops.push(ids.cull_array);
        }
        w.op(OP_TYPE_STRUCT, &struct_ops);
        let arrays = [
            (ids.position_array, ids.position_block, s.max_vertices),
            (ids.param_array, t.v4float, s.max_vertices),
            (ids.index_array, t.vec3_type, s.max_primitives),
        ];
        for (array, element, count) in arrays {
            w.op(OP_TYPE_ARRAY, &[array, element, len(count)]);
        }
        let out = |w: &mut Writer, ptr: u32, ty: u32| {
            w.op(OP_TYPE_POINTER, &[ptr, STORAGE_OUTPUT, ty]);
        };
        out(w, ids.uvec3_out, t.vec3_type);
        out(w, ids.f32_out, t.f32_type);
        out(w, ids.v4float_out, t.v4float);
        out(w, ids.position_ptr, ids.position_array);
        out(w, ids.param_ptr, ids.param_array);
        out(w, ids.index_ptr, ids.index_array);
        w.op(
            OP_VARIABLE,
            &[ids.position_ptr, ids.position, STORAGE_OUTPUT],
        );
        for &(_, var) in &ids.params {
            w.op(OP_VARIABLE, &[ids.param_ptr, var, STORAGE_OUTPUT]);
        }
        w.op(OP_VARIABLE, &[ids.index_ptr, ids.indices, STORAGE_OUTPUT]);
        for var in [ids.workgroup_id, ids.num_workgroups].into_iter().flatten() {
            w.op(OP_VARIABLE, &[t.input_vec3_pointer, var, 1]);
        }
        if let Some(var) = ids.subgroup_id {
            w.op(OP_VARIABLE, &[t.input_u32_pointer, var, 1]);
        }
        let (u, b, f) = (t.u32_type, t.bool_type, t.f32_type);
        let function = |w: &mut Writer, id: u32, params: &[u32]| {
            w.op(OP_TYPE_FUNCTION, &[&[id, t.void], params].concat());
        };
        if self.plan.has_pos_aux_init {
            function(w, ids.init_ty, &[u, u, u]); // (primitives, vertices, thread)
        } else {
            function(w, ids.init_ty, &[u, u]); // (primitives, thread)
        }
        function(w, ids.prim_ty, &[b, u, u, u, u]); // (allowed, slot, i0, i1, i2)
        function(w, ids.store_ty, &[b, u, f, f, f, f]); // (allowed, slot, x, y, z, w)
        if self.plan.join.is_some() {
            w.op(OP_TYPE_POINTER, &[ids.shared_ptr, STORAGE_WORKGROUP, u]);
            w.op(
                OP_VARIABLE,
                &[ids.shared_ptr, ids.shared, STORAGE_WORKGROUP],
            );
            function(w, ids.publish_ty, &[b, u]); // (allowed, m0)
        }
        if ids.arm_shared != 0 {
            w.op(OP_TYPE_POINTER, &[ids.arm_shared_ptr, STORAGE_WORKGROUP, u]);
            w.op(
                OP_VARIABLE,
                &[ids.arm_shared_ptr, ids.arm_shared, STORAGE_WORKGROUP],
            );
            // The arm publisher's `(allowed, prim word)` signature is the
            // counts publisher's `publish_ty`; no second type is declared.
            if ids.valid != 0 {
                // #378 section 3.4: the one new `Workgroup` word, sharing
                // the snapshot word's pointer type; no initializer. The
                // host's `Workgroup` scan counts it through `interface()`.
                w.op(
                    OP_VARIABLE,
                    &[ids.arm_shared_ptr, ids.valid, STORAGE_WORKGROUP],
                );
                w.op(OP_TYPE_POINTER, &[ids.arm_load_ptr, STORAGE_FUNCTION, u]);
                w.op(
                    OP_TYPE_FUNCTION,
                    &[ids.arm_load_ty, t.u32_type, t.bool_type],
                );
            }
        }
    }

    /// The helper functions (section 5.4's initialisation loop and the guarded
    /// stores of 5.5 and 5.6), emitted before the entry function.
    pub(super) fn emit_helpers(&self, w: &mut Writer, t: &MeshTypes<'_>) {
        let ids = &self.ids;
        let g = t.constants[&self.plan.shape.group_size];
        let c = |n: u32| t.constants[&n];
        // for (i = thread; i < primitives; i += g) { indices[i] = (0, 0, 0) }
        w.op(
            OP_FUNCTION,
            &[t.void, ids.init_fn, FN_CONTROL_DONT_INLINE, ids.init_ty],
        );
        let primitives = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, primitives]);
        let vertices = if self.plan.has_pos_aux_init {
            let v = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, v]);
            Some(v)
        } else {
            None
        };
        let thread = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, thread]);
        let (entry, header, body, cont, merge) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (slot, next, more) = (w.id(), w.id(), w.id());
        w.op(OP_LABEL, &[entry]);
        w.op(OP_BRANCH, &[header]);
        w.op(OP_LABEL, &[header]);
        w.op(OP_PHI, &[t.u32_type, slot, thread, entry, next, cont]);
        w.op(OP_U_LESS_THAN, &[t.bool_type, more, slot, primitives]);
        w.op(OP_LOOP_MERGE, &[merge, cont, 0]);
        w.op(OP_BRANCH_CONDITIONAL, &[more, body, merge]);
        w.op(OP_LABEL, &[body]);
        let (tri_ptr, zeros) = (w.id(), w.id());
        w.op(
            OP_ACCESS_CHAIN,
            &[ids.uvec3_out, tri_ptr, ids.indices, slot],
        );
        w.op(
            OP_COMPOSITE_CONSTRUCT,
            &[t.vec3_type, zeros, t.zero, t.zero, t.zero],
        );
        w.op(OP_STORE, &[tri_ptr, zeros]);
        w.op(OP_BRANCH, &[cont]);
        w.op(OP_LABEL, &[cont]);
        w.op(OP_IADD, &[t.u32_type, next, slot, g]);
        w.op(OP_BRANCH, &[header]);
        w.op(OP_LABEL, &[merge]);
        if let Some(vertices) = vertices {
            let layout = self.plan.pos_block_layout();
            let pos = self
                .plan
                .widths
                .position_outputs()
                .expect("pos_outputs for aux init");
            let f0 = t.f32_zero.expect("f32 zero");
            let (v_header, v_body, v_cont, v_merge) = (w.id(), w.id(), w.id(), w.id());
            let (v_slot, v_next, v_more) = (w.id(), w.id(), w.id());
            w.op(OP_BRANCH, &[v_header]);
            w.op(OP_LABEL, &[v_header]);
            w.op(OP_PHI, &[t.u32_type, v_slot, thread, merge, v_next, v_cont]);
            w.op(OP_U_LESS_THAN, &[t.bool_type, v_more, v_slot, vertices]);
            w.op(OP_LOOP_MERGE, &[v_merge, v_cont, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[v_more, v_body, v_merge]);
            w.op(OP_LABEL, &[v_body]);
            let _ = pos.try_for_each_entry_init_channel(
                self.plan.pos_slot_writes,
                self.plan.pos_summary,
                |ch| -> Result<(), ()> {
                    emit_pos_channel_store(w, ids, layout, &c, v_slot, ch, f0);
                    Ok(())
                },
            );
            w.op(OP_BRANCH, &[v_cont]);
            w.op(OP_LABEL, &[v_cont]);
            w.op(OP_IADD, &[t.u32_type, v_next, v_slot, g]);
            w.op(OP_BRANCH, &[v_header]);
            w.op(OP_LABEL, &[v_merge]);
        }
        w.op(OP_RETURN, &[]);
        w.op(OP_FUNCTION_END, &[]);

        // The primitive store: the indices of one slot.
        w.op(
            OP_FUNCTION,
            &[t.void, ids.prim_fn, FN_CONTROL_DONT_INLINE, ids.prim_ty],
        );
        let allowed = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
        let (slot, i0, i1, i2) = (w.id(), w.id(), w.id(), w.id());
        for (ty, id) in [
            (t.u32_type, slot),
            (t.u32_type, i0),
            (t.u32_type, i1),
            (t.u32_type, i2),
        ] {
            w.op(OP_FUNCTION_PARAMETER, &[ty, id]);
        }
        let merge = guard_open(w, allowed);
        let (tri_ptr, tri) = (w.id(), w.id());
        w.op(
            OP_ACCESS_CHAIN,
            &[ids.uvec3_out, tri_ptr, ids.indices, slot],
        );
        w.op(OP_COMPOSITE_CONSTRUCT, &[t.vec3_type, tri, i0, i1, i2]);
        w.op(OP_STORE, &[tri_ptr, tri]);
        guard_close(w, merge);

        // The join form's publisher: the sending wave's lane 0 stores `M0`.
        if self.plan.join.is_some() {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.publish_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, m0) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, m0]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.shared, m0]);
            guard_close(w, merge);
        }

        // The late form's arm primitive publisher (#362): the elected lane
        // stores its primitive word; the join replays it after the counts
        // are set, so no `Output` write precedes `OpSetMeshOutputsEXT`.
        // #378's B form stores `valid = 1` after the word, in that order.
        if ids.arm_shared != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.arm_publish_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, word) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, word]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.arm_shared, word]);
            if ids.valid != 0 {
                w.op(OP_STORE, &[ids.valid, c(1)]);
            }
            guard_close(w, merge);
        }

        // #378 section 3.4: `S`'s initial stores and the join's guarded
        // load, both under an explicit `thread == c` guard passed by the
        // caller. The loader keeps the `value` load inside its branch, so
        // the join block is never split.
        if ids.arm_init_fn != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.arm_init_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, _word) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, _word]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.arm_shared, t.zero]);
            w.op(OP_STORE, &[ids.valid, t.zero]);
            guard_close(w, merge);
        }
        if ids.arm_load_fn != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.u32_type,
                    ids.arm_load_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.arm_load_ty,
                ],
            );
            let allowed = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            let entry = w.id();
            w.op(OP_LABEL, &[entry]);
            let result = w.id();
            w.op(
                OP_VARIABLE,
                &[ids.arm_load_ptr, result, STORAGE_FUNCTION, t.zero],
            );
            let (store_label, merge) = (w.id(), w.id());
            w.op(OP_SELECTION_MERGE, &[merge, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[allowed, store_label, merge]);
            w.op(OP_LABEL, &[store_label]);
            let word = w.id();
            w.op(OP_LOAD, &[t.u32_type, word, ids.arm_shared]);
            w.op(OP_STORE, &[result, word]);
            w.op(OP_BRANCH, &[merge]);
            w.op(OP_LABEL, &[merge]);
            let out = w.id();
            w.op(OP_LOAD, &[t.u32_type, out, result]);
            w.op(OP_RETURN_VALUE, &[out]);
            w.op(OP_FUNCTION_END, &[]);
        }

        // One vertex store per (array, enabled channels): only the enabled
        // channels are written (section 5.5).
        let layout = self.plan.pos_block_layout();
        for &((out, en), function) in &ids.stores {
            w.op(
                OP_FUNCTION,
                &[t.void, function, FN_CONTROL_DONT_INLINE, ids.store_ty],
            );
            let allowed = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            let slot = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, slot]);
            let values: [u32; 4] = std::array::from_fn(|_| w.id());
            for v in values {
                w.op(OP_FUNCTION_PARAMETER, &[t.f32_type, v]);
            }
            let merge = guard_open(w, allowed);
            match out {
                VertexOut::Position | VertexOut::Param(_) => {
                    let var = match out {
                        VertexOut::Position => ids.position,
                        VertexOut::Param(k) => {
                            ids.params.iter().find(|p| p.0 == k).expect("param").1
                        }
                        VertexOut::PosAux(_) => unreachable!(),
                    };
                    let single_store = self
                        .plan
                        .stores
                        .iter()
                        .filter(|&&(o, _)| o == out)
                        .count()
                        == 1;
                    if en == 0xF || (single_store && en != 0) {
                        let fill = if en == 0xF {
                            t.zero
                        } else if let Some(z) = t.f32_zero {
                            z
                        } else {
                            let z = w.id();
                            w.op(OP_BITCAST, &[t.f32_type, z, t.zero]);
                            z
                        };
                        let parts: [u32; 4] = std::array::from_fn(|i| {
                            if (en >> i) & 1 != 0 {
                                values[i]
                            } else {
                                fill
                            }
                        });
                        let vec_id = w.id();
                        w.op(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t.v4float, vec_id, parts[0], parts[1], parts[2], parts[3]],
                        );
                        let ptr = w.id();
                        match out {
                            VertexOut::Position => w.op(
                                OP_ACCESS_CHAIN,
                                &[ids.v4float_out, ptr, var, slot, t.zero],
                            ),
                            VertexOut::Param(_) => {
                                w.op(OP_ACCESS_CHAIN, &[ids.v4float_out, ptr, var, slot])
                            }
                            VertexOut::PosAux(_) => unreachable!(),
                        }
                        w.op(OP_STORE, &[ptr, vec_id]);
                    } else {
                        for (i, &value) in values.iter().enumerate() {
                            if en >> i & 1 == 0 {
                                continue;
                            }
                            let ptr = w.id();
                            let channel = c(i as u32);
                            match out {
                                VertexOut::Position => w.op(
                                    OP_ACCESS_CHAIN,
                                    &[ids.f32_out, ptr, var, slot, t.zero, channel],
                                ),
                                VertexOut::Param(_) => {
                                    w.op(OP_ACCESS_CHAIN, &[ids.f32_out, ptr, var, slot, channel])
                                }
                                VertexOut::PosAux(_) => unreachable!(),
                            }
                            w.op(OP_STORE, &[ptr, value]);
                        }
                    }
                }
                VertexOut::PosAux(pos_slot) => {
                    let channels = self
                        .plan
                        .widths
                        .position_outputs()
                        .and_then(|pos| pos.slot(pos_slot))
                        .expect("validated pos slot");
                    let multi_partial = self.plan.pos_slot_multi_partial(usize::from(pos_slot - 1));
                    let f0 = t.f32_zero.expect("f32 zero");
                    for (i, &value) in values.iter().enumerate() {
                        let enabled = (en >> i) & 1 != 0;
                        if !enabled && multi_partial {
                            continue;
                        }
                        let val = if enabled { value } else { f0 };
                        emit_pos_channel_store(w, ids, layout, &c, slot, channels[i], val);
                    }
                }
            }
            guard_close(w, merge);
        }
    }
}

/// Store one 32-bit float value into the `position_block` auxiliary member(s)
/// mapped by `ch` at vertex `v_slot`.
fn emit_pos_channel_store(
    w: &mut Writer,
    ids: &MeshIds,
    layout: PosBlockLayout,
    c: &dyn Fn(u32) -> u32,
    v_slot: u32,
    ch: PosChannel,
    val: u32,
) {
    let store_member = |w: &mut Writer, member: u32, elem: Option<u32>| {
        let ptr = w.id();
        match elem {
            Some(idx) => w.op(
                OP_ACCESS_CHAIN,
                &[ids.f32_out, ptr, ids.position, v_slot, c(member), c(idx)],
            ),
            None => w.op(
                OP_ACCESS_CHAIN,
                &[ids.f32_out, ptr, ids.position, v_slot, c(member)],
            ),
        }
        w.op(OP_STORE, &[ptr, val]);
    };
    match ch {
        PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
        PosChannel::Scalar(PosSemantic::PointSize) => {
            store_member(
                w,
                layout.point_size_member.expect("point size member"),
                None,
            );
        }
        PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
            store_member(
                w,
                layout.clip_member.expect("clip member"),
                Some(u32::from(idx)),
            );
        }
        PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
            store_member(
                w,
                layout.cull_member.expect("cull member"),
                Some(u32::from(idx)),
            );
        }
        PosChannel::ClipAndCull { clip, cull } => {
            store_member(
                w,
                layout.clip_member.expect("clip member"),
                Some(u32::from(clip)),
            );
            store_member(
                w,
                layout.cull_member.expect("cull member"),
                Some(u32::from(cull)),
            );
        }
        PosChannel::Scalar(PosSemantic::Layer | PosSemantic::ViewportIndex)
        | PosChannel::PackedLayerViewport { .. } => {
            unreachable!("validated in MeshPlan::build")
        }
    }
}

/// `entry: if (allowed) { store: ...` of a guarded helper; returns the merge
/// label, which `guard_close` ends. The write sits in its own function so the
/// caller's block is never split (the phi predecessors of its successors).
fn guard_open(w: &mut Writer, allowed: u32) -> u32 {
    let (entry, store, merge) = (w.id(), w.id(), w.id());
    w.op(OP_LABEL, &[entry]);
    w.op(OP_SELECTION_MERGE, &[merge, 0]);
    w.op(OP_BRANCH_CONDITIONAL, &[allowed, store, merge]);
    w.op(OP_LABEL, &[store]);
    merge
}

fn guard_close(w: &mut Writer, merge: u32) {
    w.op(OP_BRANCH, &[merge]);
    w.op(OP_LABEL, &[merge]);
    w.op(OP_RETURN, &[]);
    w.op(OP_FUNCTION_END, &[]);
}

/// The capability and extension the module declares.
pub(super) const CAPABILITY: u32 = 5283;
pub(super) const EXTENSION: &str = "SPV_EXT_mesh_shader";
