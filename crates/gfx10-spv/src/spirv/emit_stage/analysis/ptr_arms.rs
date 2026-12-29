//! Root-pointer arms of mask phis that no invocation can observe.
//!
//! A compiler may reuse the pointer's register for a saved EXEC mask inside an
//! `if`/`else`. The `else` block's phi then still has the pointer on the edge
//! that skipped the `then` block, although the value is only consumed on the
//! edge that skips the `else` block, and a wave cannot do both:
//!
//! ```text
//! P:  s_and_saveexec  S, cond        ; EXEC is non-zero here, S = EXEC
//!     s_cbranch_execz B              ; taken: no lane runs `then`
//!     ...
//! B:  s_andn2  exec, S, exec         ; from P: EXEC = S & ~0 = S, non-zero
//!     s_cbranch_execz T              ; so never taken when entered from P
//! T:  ...                            ; the phi's only consumer
//! ```
//!
//! Both branches are wave decisions, so the path `P -> B -> T` is infeasible
//! for every invocation. The arm from `P` is then dead: it is emitted as
//! `false` and the pointer is never read. Anything that does not match this
//! shape exactly keeps its refusal.
use super::*;

/// `(block, phi value, predecessor)` of every unobservable root-pointer arm.
/// A phi appears only if every one of its root-pointer arms is unobservable.
pub(in crate::spirv::emit_stage) type DeadPtrArms =
    std::collections::HashSet<(usize, Value, usize)>;

pub(in crate::spirv::emit_stage) fn unobservable_ptr_arms(
    program: &Program,
    root_ptrs: &HashMap<Value, PtrClass>,
    types: &HashMap<Value, Ty>,
    live: &std::collections::HashSet<Value>,
    exec_known_nonzero: &crate::spirv::exec::ExecKnownNonZero,
) -> DeadPtrArms {
    let mut dead = DeadPtrArms::new();
    if root_ptrs.is_empty() {
        return dead;
    }
    // Block 0 may have a synthetic predecessor that `preds` does not name.
    for (bi, block) in program.blocks.iter().enumerate().skip(1) {
        for phi in &block.phis {
            if !live.contains(&phi.value)
                || root_ptrs.contains_key(&phi.value)
                || types.get(&phi.value) != Some(&Ty::Bool)
                || block.preds.len() != phi.args.len()
            {
                continue;
            }
            let mut arms = Vec::new();
            let all_dead = phi.args.iter().enumerate().all(|(position, arg)| {
                if !root_ptrs.contains_key(arg) {
                    return true;
                }
                arms.push((bi, phi.value, block.preds[position]));
                skips_the_consumer(program, bi, position, exec_known_nonzero)
                    .is_some_and(|taken| only_read_along(program, live, phi, bi, taken))
            });
            // Arm casts of a wave64 pair are derived from each other, so the
            // partner phi must be consumed on the same edge only.
            let partner_dead = || {
                let Reg::S(code) = phi.reg else {
                    return false;
                };
                if !program.wave64 {
                    return true;
                }
                block
                    .phis
                    .iter()
                    .filter(|p| p.reg == Reg::S(code ^ 1) && live.contains(&p.value))
                    .all(|p| {
                        arms.iter().all(|&(_, _, pred)| {
                            let position = block.preds.iter().position(|&q| q == pred);
                            position
                                .and_then(|i| {
                                    skips_the_consumer(program, bi, i, exec_known_nonzero)
                                })
                                .is_some_and(|taken| only_read_along(program, live, p, bi, taken))
                        })
                    })
            };
            if all_dead && !arms.is_empty() && partner_dead() {
                dead.extend(arms);
            }
        }
    }
    dead
}

/// When block `bi`, entered from its predecessor at `position`, cannot take its
/// `s_cbranch_execz`, the branch's target.
fn skips_the_consumer(
    program: &Program,
    bi: usize,
    position: usize,
    exec_known_nonzero: &crate::spirv::exec::ExecKnownNonZero,
) -> Option<usize> {
    let block = &program.blocks[bi];
    let pred = *block.preds.get(position)?;
    let exec = Reg::S(crate::ir::EXEC);
    // Each step reads or writes a whole mask: check every half of it.
    let lanes: &[u8] = if program.wave64 { &[0, 1] } else { &[0] };
    let half_of_exec = |half: u8| Reg::S(crate::ir::EXEC + half);
    let (andn2, saveexec) = if program.wave64 {
        ("s_andn2_b64", "s_and_saveexec_b64")
    } else {
        ("s_andn2_b32", "s_and_saveexec_b32")
    };
    // The value an instruction of `bi` reads, as it arrives from `pred`.
    let from_pred = |value: Value| {
        block
            .phis
            .iter()
            .find(|p| p.value == value)
            .map_or(Some(value), |p| p.args.get(position).copied())
    };

    let branch = block.insts.last()?;
    let Exit::Branch { taken, not_taken } = block.exit else {
        return None;
    };
    if branch.name() != "s_cbranch_execz" || taken == not_taken || taken == bi {
        return None;
    }
    // `exec = S & ~exec` defines every EXEC half the branch tests.
    let tested = branch.read(exec)?;
    let not = block
        .insts
        .iter()
        .find(|i| i.write(exec) == Some(tested))
        .filter(|i| i.name() == andn2)?;
    // Nothing may rewrite either half between the andn2 and the branch.
    for &half in lanes {
        if branch.read(half_of_exec(half))? != not.write(half_of_exec(half))? {
            return None;
        }
    }
    let Fields::Sop { src, .. } = &not.fields else {
        return None;
    };
    let [
        Operand::Scalar { code: saved, .. },
        Operand::Scalar { code: second, .. },
    ] = src[..]
    else {
        return None;
    };
    if second != crate::ir::EXEC || saved >= crate::ir::VCC {
        return None;
    }

    let from = program.blocks.get(pred)?;
    let skip = from.insts.last()?;
    let Exit::Branch {
        taken: skip_taken,
        not_taken: skip_not_taken,
    } = from.exit
    else {
        return None;
    };
    if skip.name() != "s_cbranch_execz" || skip_taken != bi || skip_not_taken == bi {
        return None;
    }
    let incoming = from_pred(not.read(exec)?)?;
    if skip.read(exec)? != incoming {
        return None;
    }
    let (at, save) = from
        .insts
        .iter()
        .enumerate()
        .find(|(_, i)| i.write(exec) == Some(incoming))?;
    if save.name() != saveexec || !exec_known_nonzero.is_nonzero_at(pred, at) {
        return None;
    }
    // Both halves of the EXEC that is zero on this edge, and of the saved
    // mask that replaces it, come from that one saveexec.
    let Fields::Sop {
        dst: Some(Operand::Scalar { code: dst, .. }),
        ..
    } = save.fields
    else {
        return None;
    };
    for &half in lanes {
        let zero = from_pred(not.read(half_of_exec(half))?)?;
        let mask = from_pred(not.read(Reg::S(saved + half))?)?;
        if skip.read(half_of_exec(half))? != zero
            || save.write(half_of_exec(half)) != Some(zero)
            || save.write(Reg::S(dst + half)) != Some(mask)
        {
            return None;
        }
    }
    Some(taken)
}

/// Whether the only consumers of `phi`, defined in block `bi`, are the live
/// phis of `taken` on the edge from `bi`.
fn only_read_along(
    program: &Program,
    live: &std::collections::HashSet<Value>,
    phi: &crate::ir::Phi,
    bi: usize,
    taken: usize,
) -> bool {
    let value = phi.value;
    program.blocks.iter().enumerate().all(|(index, block)| {
        block
            .insts
            .iter()
            .all(|i| i.reads.iter().all(|&(_, read)| read != value))
            && block
                .phis
                .iter()
                .filter(|p| live.contains(&p.value))
                .all(|p| {
                    p.args.iter().enumerate().all(|(position, &arg)| {
                        arg != value || (index == taken && block.preds.get(position) == Some(&bi))
                    })
                })
    })
}
