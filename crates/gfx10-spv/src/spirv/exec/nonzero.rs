use super::is_exec_reg;
use super::liveness::is_exec_write_b32;
use super::queries::{SaveExecOp, saveexec_op};
use super::unlaunched::UnlaunchedMaskState;
use super::wqm::WqmState;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::HashSet;

/// Forward CFG dataflow proving which instruction sites have hardware
/// `EXEC != 0` (`ExecNz::NonZero`), preventing `v_readfirstlane_b32`'s `EXEC == 0`
/// fallback to literal lane 0 on partial Fragment waves.
pub(in crate::spirv) struct ExecKnownNonZero {
    at_inst: Vec<Vec<bool>>,
}

impl ExecKnownNonZero {
    pub(in crate::spirv) fn is_nonzero_at(&self, bi: usize, ii: usize) -> bool {
        self.at_inst
            .get(bi)
            .and_then(|b| b.get(ii))
            .copied()
            .unwrap_or(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecNz {
    Top,
    NonZero,
    MaybeZero,
}

fn meet_exec_nz(a: ExecNz, b: ExecNz) -> ExecNz {
    match (a, b) {
        (ExecNz::Top, x) | (x, ExecNz::Top) => x,
        (ExecNz::NonZero, ExecNz::NonZero) => ExecNz::NonZero,
        _ => ExecNz::MaybeZero,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaskKey {
    lo: Value,
    hi: Option<Value>,
}

pub(in crate::spirv) fn exec_known_nonzero(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    unlaunched_masks: &UnlaunchedMaskState,
    stage: super::Stage,
) -> ExecKnownNonZero {
    let n = program.blocks.len();
    if n == 0 {
        return ExecKnownNonZero {
            at_inst: Vec::new(),
        };
    }
    let wave64 = program.wave64;
    // In Fragment shaders `wqm.all_active` is seeded from entry EXEC (covered lanes
    // only, HelperOff), while `s_cbranch_vccnz` can prove a helper-only mask nonzero;
    // ANDing the two yields hardware EXEC == 0, so gate the all-active AND clause out.
    let all_active_is_full_wave = stage != super::Stage::Fragment;
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);

    let mut reachable = vec![false; n];
    reachable[0] = true;
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        for succ in program.blocks[bi].exit.successors() {
            if succ < n && !reachable[succ] {
                reachable[succ] = true;
                stack.push(succ);
            }
        }
    }

    let is_all_ones_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(193)) || (!wave64 && matches!(*op, Operand::Literal(u32::MAX)))
    };
    let is_zero_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(128) | Operand::Literal(0))
            || matches!(*op, Operand::Scalar { code, .. } if code == NULL)
    };
    let read_pair_key_and_code = |inst: &Inst, op: &Operand| -> Option<(u8, u8, MaskKey)> {
        let (code, dwords) = match *op {
            Operand::Scalar { code, dwords } => (code, dwords),
            Operand::Const(251) => (crate::ir::VCC, 2),
            Operand::Const(252) => (crate::ir::EXEC, 2),
            _ => return None,
        };
        if wave64 && dwords != 2 {
            return None;
        }
        let lo = inst.read(Reg::S(code))?;
        let hi = if wave64 {
            Some(code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?)
        } else {
            None
        };
        Some((code, dwords, MaskKey { lo, hi }))
    };
    let read_pair_key = |inst: &Inst, op: &Operand| -> Option<MaskKey> {
        read_pair_key_and_code(inst, op).map(|x| x.2)
    };
    let write_pair_key = |inst: &Inst, for_exec: bool| -> Option<MaskKey> {
        if for_exec {
            let lo = inst
                .writes
                .iter()
                .rev()
                .find_map(|&(r, v)| (r == exec_lo).then_some(v))?;
            let hi = if wave64 {
                Some(
                    inst.writes
                        .iter()
                        .rev()
                        .find_map(|&(r, v)| (r == exec_hi).then_some(v))?,
                )
            } else {
                None
            };
            return Some(MaskKey { lo, hi });
        }
        let is_b32 = is_exec_write_b32(inst.name()) || inst.name().ends_with("_b32");
        if wave64 && is_b32 {
            return None;
        }
        let mut scalars: Vec<(u8, Value)> = inst
            .writes
            .iter()
            .filter_map(|&(reg, v)| match reg {
                Reg::S(c) if reg != Reg::Scc && !is_exec_reg(reg) => Some((c, v)),
                _ => None,
            })
            .collect();
        scalars.sort_by_key(|&(c, _)| c);
        let lo = scalars.first()?.1;
        let hi = if wave64 {
            Some(scalars.get(1)?.1)
        } else {
            None
        };
        Some(MaskKey { lo, hi })
    };
    let key_all_active = |k: MaskKey| -> bool {
        wqm.all_active.contains(&k.lo)
            && (!wave64 || k.hi.is_some_and(|h| wqm.pair_hi.get(&k.lo) == Some(&h)))
    };

    let entry_exec_key = program.inputs.iter().find_map(|&(r, lo)| {
        if r != exec_lo {
            return None;
        }
        let hi = if wave64 {
            Some(program.inputs.iter().find(|&&(r2, _)| r2 == exec_hi)?.1)
        } else {
            None
        };
        Some(MaskKey { lo, hi })
    });

    let mut entry_nz = vec![ExecNz::Top; n];
    let mut entry_masks: Vec<Option<HashSet<MaskKey>>> = vec![None; n];
    let mut entry_exec_key_at: Vec<Option<Option<MaskKey>>> = vec![None; n];

    let step_block = |bi: usize,
                      in_nz: ExecNz,
                      in_masks: &HashSet<MaskKey>,
                      in_ek: Option<MaskKey>,
                      mut record: Option<&mut Vec<bool>>|
     -> (ExecNz, HashSet<MaskKey>, Option<MaskKey>) {
        let block = &program.blocks[bi];
        let mut cur_nz = in_nz;
        let mut masks = in_masks.clone();
        let mut cur_ek = in_ek;

        let is_mask_nz = |masks: &HashSet<MaskKey>, k: MaskKey| -> bool {
            key_all_active(k) || masks.contains(&k)
        };

        for phi in &block.phis {
            if phi.reg == exec_lo {
                let hi = if wave64 {
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == exec_hi)
                        .map(|p| p.value)
                } else {
                    None
                };
                let pk = MaskKey { lo: phi.value, hi };
                cur_ek = Some(pk);
                let ep_ok = !(entry_preheader && bi == 0)
                    || entry_exec_key.is_some_and(|ek| is_mask_nz(&masks, ek));
                let all_args_nz = ep_ok
                    && !phi.args.is_empty()
                    && phi.args.iter().enumerate().any(|(idx, &a)| {
                        let a_hi = if wave64 {
                            block
                                .phis
                                .iter()
                                .find(|p| p.reg == exec_hi)
                                .and_then(|p| p.args.get(idx).copied())
                        } else {
                            None
                        };
                        a != phi.value && is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                    })
                    && phi.args.iter().enumerate().all(|(idx, &a)| {
                        let a_hi = if wave64 {
                            block
                                .phis
                                .iter()
                                .find(|p| p.reg == exec_hi)
                                .and_then(|p| p.args.get(idx).copied())
                        } else {
                            None
                        };
                        a == phi.value || is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                    });
                if cur_nz == ExecNz::NonZero || all_args_nz {
                    cur_nz = ExecNz::NonZero;
                    masks.insert(pk);
                } else {
                    cur_nz = ExecNz::MaybeZero;
                }
            } else if let Reg::S(c) = phi.reg
                && !is_exec_reg(phi.reg)
            {
                let hi = if wave64 {
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == Reg::S(c + 1))
                        .map(|p| p.value)
                } else {
                    None
                };
                if !wave64 || hi.is_some() {
                    let pk = MaskKey { lo: phi.value, hi };
                    let ep_ok = !(entry_preheader && bi == 0)
                        || program
                            .inputs
                            .iter()
                            .find(|&&(r, _)| r == phi.reg)
                            .is_some_and(|&(_, iv)| {
                                let iv_hi = if wave64 {
                                    program
                                        .inputs
                                        .iter()
                                        .find(|&&(r2, _)| r2 == Reg::S(c + 1))
                                        .map(|&(_, h)| h)
                                } else {
                                    None
                                };
                                is_mask_nz(&masks, MaskKey { lo: iv, hi: iv_hi })
                            });
                    let all_args_nz = ep_ok
                        && !phi.args.is_empty()
                        && phi.args.iter().any(|&a| a != phi.value)
                        && phi.args.iter().enumerate().all(|(idx, &a)| {
                            let a_hi = if wave64 {
                                block
                                    .phis
                                    .iter()
                                    .find(|p| p.reg == Reg::S(c + 1))
                                    .and_then(|p| p.args.get(idx).copied())
                            } else {
                                None
                            };
                            a == phi.value || is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                        });
                    if all_args_nz {
                        masks.insert(pk);
                    }
                }
            }
        }

        for inst in &block.insts {
            if let Some(rec) = record.as_mut() {
                rec.push(cur_nz == ExecNz::NonZero);
            }
            let name = inst.name();
            let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
            let exec_in_nz = cur_nz == ExecNz::NonZero
                || inst.read(exec_lo).is_some_and(|lo| {
                    let hi = if wave64 { inst.read(exec_hi) } else { None };
                    (!wave64 || hi.is_some()) && is_mask_nz(&masks, MaskKey { lo, hi })
                });
            let exec_in_all_active = inst.read(exec_lo).is_some_and(|lo| {
                let hi = if wave64 { inst.read(exec_hi) } else { None };
                (!wave64 || hi.is_some()) && key_all_active(MaskKey { lo, hi })
            });

            let op_is_nz = |op: &Operand| -> bool {
                is_all_ones_op(op) || read_pair_key(inst, op).is_some_and(|k| {
                    is_mask_nz(&masks, k)
                        || (matches!(*op, Operand::Const(252)) && exec_in_nz)
                        || (matches!(*op, Operand::Scalar { code, .. } if code == crate::ir::EXEC)
                            && exec_in_nz)
                })
            };

            if let Fields::Sop { src, .. } = &inst.fields {
                if let Some((op, is_b32)) = saveexec_op(name) {
                    let first_op_nz = src.first().is_some_and(&op_is_nz);
                    if exec_in_nz
                        && (!wave64 || !is_b32)
                        && let Some(sk) = write_pair_key(inst, false)
                    {
                        masks.insert(sk);
                    }
                    let new_exec_nz = if wave64 && is_b32 {
                        false
                    } else {
                        match op {
                            SaveExecOp::Or => exec_in_nz || first_op_nz,
                            SaveExecOp::And => {
                                (exec_in_nz && src.first().is_some_and(is_all_ones_op))
                                    || (all_active_is_full_wave && exec_in_all_active && first_op_nz)
                            }
                            SaveExecOp::OrN1 => exec_in_nz || src.first().is_some_and(is_zero_op),
                            _ => false,
                        }
                    };
                    cur_ek = write_pair_key(inst, true);
                    if new_exec_nz {
                        cur_nz = ExecNz::NonZero;
                        if let Some(ek) = cur_ek {
                            masks.insert(ek);
                        }
                    } else {
                        cur_nz = ExecNz::MaybeZero;
                    }
                } else {
                    let out_nz = match name {
                        "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(&op_is_nz)
                        }
                        "s_not_b32" | "s_not_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(is_zero_op)
                        }
                        "s_or_b32" | "s_or_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && (src.first().is_some_and(&op_is_nz)
                                    || src.get(1).is_some_and(&op_is_nz))
                        }
                        "s_and_b32" | "s_and_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && ((src.first().is_some_and(&op_is_nz)
                                    && src.get(1).is_some_and(is_all_ones_op))
                                    || (src.get(1).is_some_and(&op_is_nz)
                                        && src.first().is_some_and(is_all_ones_op)))
                        }
                        "s_andn2_b32" | "s_andn2_b64" | "s_xor_b32" | "s_xor_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && ((src.first().is_some_and(&op_is_nz)
                                    && src.get(1).is_some_and(is_zero_op))
                                    || (name.starts_with("s_xor_")
                                        && src.get(1).is_some_and(&op_is_nz)
                                        && src.first().is_some_and(is_zero_op)))
                        }
                        "s_orn2_b32" | "s_orn2_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && (src.first().is_some_and(&op_is_nz)
                                    || src.get(1).is_some_and(is_zero_op))
                        }
                        "s_cselect_b32" | "s_cselect_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(&op_is_nz)
                                && src.get(1).is_some_and(&op_is_nz)
                        }
                        _ => false,
                    };
                    if writes_exec {
                        cur_ek = write_pair_key(inst, true);
                        if out_nz {
                            cur_nz = ExecNz::NonZero;
                            if let Some(ek) = cur_ek {
                                masks.insert(ek);
                            }
                        } else {
                            cur_nz = ExecNz::MaybeZero;
                        }
                    } else if out_nz && let Some(wk) = write_pair_key(inst, false) {
                        masks.insert(wk);
                    }
                }
            } else if writes_exec {
                cur_ek = write_pair_key(inst, true);
                cur_nz = ExecNz::MaybeZero;
            }
        }
        (cur_nz, masks, cur_ek)
    };

    let merge_into = |succ: usize,
                      edge_nz: ExecNz,
                      edge_masks: &HashSet<MaskKey>,
                      edge_ek: Option<MaskKey>,
                      entry_nz: &mut [ExecNz],
                      entry_masks: &mut [Option<HashSet<MaskKey>>],
                      entry_ek: &mut [Option<Option<MaskKey>>]|
     -> bool {
        let mut ch = false;
        let next_nz = meet_exec_nz(entry_nz[succ], edge_nz);
        if next_nz != entry_nz[succ] {
            entry_nz[succ] = next_nz;
            ch = true;
        }
        match entry_masks[succ].as_mut() {
            None => {
                entry_masks[succ] = Some(edge_masks.clone());
                ch = true;
            }
            Some(existing) => {
                let before = existing.len();
                existing.retain(|k| edge_masks.contains(k));
                if existing.len() != before {
                    ch = true;
                }
            }
        }
        match entry_ek[succ] {
            None => {
                entry_ek[succ] = Some(edge_ek);
                ch = true;
            }
            Some(existing) if existing != edge_ek => {
                if existing.is_some() {
                    entry_ek[succ] = Some(None);
                    ch = true;
                }
            }
            Some(_) => {}
        }
        ch
    };

    let mut init_masks = HashSet::new();
    if let Some(ek) = entry_exec_key {
        init_masks.insert(ek);
    }
    entry_nz[0] = ExecNz::NonZero;
    entry_masks[0] = Some(init_masks);
    entry_ek_init(&mut entry_exec_key_at, entry_exec_key);

    fn entry_ek_init(arr: &mut [Option<Option<MaskKey>>], ek: Option<MaskKey>) {
        if !arr.is_empty() {
            arr[0] = Some(ek);
        }
    }

    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, u8)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((bi, next_child)) = stack.last_mut() {
        let b = *bi;
        let succ = match program.blocks[b].exit {
            crate::ir::Exit::Jump(s) if *next_child == 0 => {
                *next_child = 1;
                Some(s)
            }
            crate::ir::Exit::Branch { taken, not_taken } if *next_child < 2 => {
                let s = if *next_child == 0 { taken } else { not_taken };
                *next_child += 1;
                Some(s)
            }
            _ => None,
        };
        if let Some(s) = succ {
            if s < n && !visited[s] {
                visited[s] = true;
                stack.push((s, 0));
            }
        } else {
            postorder.push(b);
            stack.pop();
        }
    }
    let mut rpo_pos = vec![usize::MAX; n];
    for (idx, &bi) in postorder.iter().rev().enumerate() {
        rpo_pos[bi] = idx;
    }

    let mut in_worklist = vec![false; n];
    let mut worklist = std::collections::BinaryHeap::new();
    in_worklist[0] = true;
    worklist.push(std::cmp::Reverse((rpo_pos[0], 0)));

    while let Some(std::cmp::Reverse((_, bi))) = worklist.pop() {
        in_worklist[bi] = false;
        if !reachable[bi] || entry_nz[bi] == ExecNz::Top {
            continue;
        }
        let block = &program.blocks[bi];
        let in_masks = entry_masks[bi].as_ref().expect("set when reachable");
        let in_ek = entry_exec_key_at[bi].unwrap_or(None);
        let (out_nz, out_masks, out_ek) = step_block(bi, entry_nz[bi], in_masks, in_ek, None);

        let mut push_succ =
            |succ: usize, nz: ExecNz, masks: &HashSet<MaskKey>, ek: Option<MaskKey>| {
                if succ < n
                    && merge_into(
                        succ,
                        nz,
                        masks,
                        ek,
                        &mut entry_nz,
                        &mut entry_masks,
                        &mut entry_exec_key_at,
                    )
                    && !in_worklist[succ]
                {
                    in_worklist[succ] = true;
                    worklist.push(std::cmp::Reverse((rpo_pos[succ], succ)));
                }
            };

        match block.exit {
            crate::ir::Exit::Jump(succ) => {
                push_succ(succ, out_nz, &out_masks, out_ek);
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                let last = block.insts.last();
                let mut taken_nz = out_nz;
                let mut not_taken_nz = out_nz;
                let mut taken_masks = std::borrow::Cow::Borrowed(&out_masks);
                let mut not_taken_masks = std::borrow::Cow::Borrowed(&out_masks);

                if let Some(br) = last {
                    let bname = br.name();
                    if matches!(bname, "s_cbranch_execz" | "s_cbranch_execnz") {
                        let br_ek = br
                            .read(exec_lo)
                            .and_then(|lo| {
                                let hi = if wave64 { br.read(exec_hi) } else { None };
                                if !wave64 || hi.is_some() {
                                    Some(MaskKey { lo, hi })
                                } else {
                                    None
                                }
                            })
                            .or(out_ek);
                        if bname == "s_cbranch_execz" {
                            taken_nz = ExecNz::MaybeZero;
                            not_taken_nz = ExecNz::NonZero;
                            if let Some(ek) = br_ek {
                                taken_masks.to_mut().remove(&ek);
                                not_taken_masks.to_mut().insert(ek);
                            }
                        } else {
                            taken_nz = ExecNz::NonZero;
                            not_taken_nz = ExecNz::MaybeZero;
                            if let Some(ek) = br_ek {
                                taken_masks.to_mut().insert(ek);
                                not_taken_masks.to_mut().remove(&ek);
                            }
                        }
                    } else if matches!(bname, "s_cbranch_vccz" | "s_cbranch_vccnz") {
                        let vcc_lo = Reg::S(crate::ir::VCC);
                        let vcc_hi = Reg::S(crate::ir::VCC + 1);
                        let br_vk = br.read(vcc_lo).and_then(|lo| {
                            let hi = if wave64 { br.read(vcc_hi) } else { None };
                            (!wave64 || hi.is_some()).then_some(MaskKey { lo, hi })
                        });
                        if let Some(vk) = br_vk
                            && unlaunched_masks.pair_values_unlaunched_zero(program, vk.lo, vk.hi)
                        {
                            if bname == "s_cbranch_vccz" {
                                taken_masks.to_mut().remove(&vk);
                                not_taken_masks.to_mut().insert(vk);
                                if out_ek == Some(vk) {
                                    not_taken_nz = ExecNz::NonZero;
                                }
                            } else {
                                taken_masks.to_mut().insert(vk);
                                if out_ek == Some(vk) {
                                    taken_nz = ExecNz::NonZero;
                                }
                                not_taken_masks.to_mut().remove(&vk);
                            }
                        }
                    } else if matches!(bname, "s_cbranch_scc0" | "s_cbranch_scc1")
                        && let Some(scc_val) = br.read(Reg::Scc)
                        && let Some((def_ii, def)) = block
                            .insts
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, i)| i.write(Reg::Scc) == Some(scc_val))
                    {
                        let dname = def.name();
                        let scc1_is_taken = bname == "s_cbranch_scc1";
                        let is_cmp_u64 = matches!(dname, "s_cmp_eq_u64" | "s_cmp_lg_u64");
                        let is_w32_cmp_u32 =
                            !wave64 && matches!(dname, "s_cmp_eq_u32" | "s_cmp_lg_u32");
                        if (is_cmp_u64 || is_w32_cmp_u32)
                            && let Fields::Sop { src, .. } = &def.fields
                            && src.len() >= 2
                        {
                            let cmp_pair = if is_zero_op(&src[1]) {
                                read_pair_key_and_code(def, &src[0])
                            } else if is_zero_op(&src[0]) {
                                read_pair_key_and_code(def, &src[1])
                            } else {
                                None
                            };
                            if let Some((code, dwords, mk)) = cmp_pair
                                && if is_cmp_u64 {
                                    dwords == 2 && {
                                        let hi =
                                            code.checked_add(1).and_then(|c| def.read(Reg::S(c)));
                                        unlaunched_masks.pair_is_unlaunched_zero(
                                            program,
                                            (bi, def_ii),
                                            code,
                                            mk.lo,
                                            hi,
                                        )
                                    }
                                } else {
                                    dwords == 1
                                        && unlaunched_masks
                                            .pair_values_unlaunched_zero(program, mk.lo, None)
                                }
                            {
                                let is_lg = matches!(dname, "s_cmp_lg_u64" | "s_cmp_lg_u32");
                                let nz_on_taken = is_lg == scc1_is_taken;
                                if nz_on_taken {
                                    taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        taken_nz = ExecNz::NonZero;
                                    }
                                } else {
                                    not_taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        not_taken_nz = ExecNz::NonZero;
                                    }
                                }
                            }
                        } else if let Fields::Sop { .. } = &def.fields
                            && (saveexec_op(dname).is_some()
                                || matches!(
                                    dname,
                                    "s_and_b32"
                                        | "s_and_b64"
                                        | "s_or_b32"
                                        | "s_or_b64"
                                        | "s_xor_b32"
                                        | "s_xor_b64"
                                        | "s_andn2_b32"
                                        | "s_andn2_b64"
                                        | "s_orn2_b32"
                                        | "s_orn2_b64"
                                        | "s_nand_b32"
                                        | "s_nand_b64"
                                        | "s_nor_b32"
                                        | "s_nor_b64"
                                        | "s_xnor_b32"
                                        | "s_xnor_b64"
                                        | "s_not_b32"
                                        | "s_not_b64"
                                        | "s_wqm_b32"
                                        | "s_wqm_b64"
                                        | "s_andn1_wrexec_b32"
                                        | "s_andn1_wrexec_b64"
                                        | "s_andn2_wrexec_b32"
                                        | "s_andn2_wrexec_b64"
                                ))
                            && unlaunched_masks.mask_write_unlaunched_zero(
                                program,
                                def,
                                (bi, def_ii),
                            )
                        {
                            let def_writes_exec = def.writes.iter().any(|&(r, _)| is_exec_reg(r));
                            if let Some(mk) = write_pair_key(def, def_writes_exec) {
                                if scc1_is_taken {
                                    taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        taken_nz = ExecNz::NonZero;
                                    }
                                } else {
                                    not_taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        not_taken_nz = ExecNz::NonZero;
                                    }
                                }
                            }
                        }
                    }
                }
                push_succ(taken, taken_nz, taken_masks.as_ref(), out_ek);
                push_succ(not_taken, not_taken_nz, not_taken_masks.as_ref(), out_ek);
            }
            _ => {}
        }
    }

    let mut at_inst = vec![Vec::new(); n];
    for bi in 0..n {
        if !reachable[bi] || entry_nz[bi] == ExecNz::Top {
            at_inst[bi] = vec![false; program.blocks[bi].insts.len()];
            continue;
        }
        let in_masks = entry_masks[bi].as_ref().expect("set when reachable");
        let in_ek = entry_exec_key_at[bi].unwrap_or(None);
        let mut rec = Vec::with_capacity(program.blocks[bi].insts.len());
        step_block(bi, entry_nz[bi], in_masks, in_ek, Some(&mut rec));
        at_inst[bi] = rec;
    }
    ExecKnownNonZero { at_inst }
}
