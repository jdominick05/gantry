use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

use super::cfg::{
    NONE, contains, idoms, link, liveness, rename, reverse_postorder, split_ending_loop_exits,
    split_irreducible, split_shared_loop_exits, split_shared_selection_guards,
};
use super::effects::effects;
use super::types::{Block, Exit, Inst, PARKED, Program, Reg};
use super::wait::refuse_coherent_wait;

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    let mut list = gfx10::decode(code)?;
    let code_intervals = merge_code_intervals(&list);
    let lanes = 1 + u8::from(wave64);
    let isa = |offset, reason| ShaderError::Isa { offset, reason };

    let mut flows = Vec::with_capacity(list.len());
    let mut leaders = vec![0];
    for (i, inst) in list.iter().enumerate() {
        let flow = gfx10::control(
            inst,
            code,
            |at| list[..list.partition_point(|i| i.offset < at)].last(),
            |target| {
                list.iter()
                    .filter(|cand| gfx10::branch_target(cand, code.len()) == Some(target))
                    .collect()
            },
        )?;
        match &flow {
            Flow::Jump(t) | Flow::Branch(t) => leaders.push(*t),
            Flow::Switch(sw) => leaders.extend(sw.targets.iter().copied()),
            Flow::Next | Flow::Stop => {}
        }
        if flow != Flow::Next
            && let Some(next) = list.get(i + 1)
        {
            leaders.push(next.offset);
        }
        flows.push(flow);
    }
    leaders.sort_unstable();
    leaders.dedup();
    let parked = unspill(&mut list, &flows, &leaders, wave64, lanes, vgprs);
    let block_at = |offset: usize| {
        leaders
            .binary_search(&offset)
            .map_err(|_| isa(offset, "jump into a block"))
    };

    let mut blocks: Vec<Block> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();
    struct SwitchLower {
        root_block: usize,
        setpc_offset: usize,
        cmp_reg: u8,
        cmp_scale: u32,
        targets: Vec<usize>,
        bound_at: usize,
        guard: Option<(usize, usize)>,
    }
    let mut switches = Vec::new();
    let next_offsets: Vec<Option<usize>> = (0..list.len())
        .map(|i| list.get(i + 1).map(|n| n.offset))
        .collect();
    for (n, ((machine, flow), next)) in list.into_iter().zip(flows).zip(next_offsets).enumerate() {
        let b = leaders.partition_point(|&l| l <= machine.offset) - 1;
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset: machine.offset,
            what: "unknown opcode",
        })?;
        let mut fields = machine.fields(wave64);
        // A move to or from a scalar parked in a VGPR lane (`unspill`): its register
        // codes may be ones the machine word cannot hold.
        if let Ok(k) = parked.binary_search_by_key(&n, |m| m.0)
            && let Fields::Sop { dst: Some(Operand::Scalar { code: to, .. }), src, .. } = &mut fields
            && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
        {
            (*to, *from) = (parked[k].1, parked[k].2);
        }
        let fallthrough = || block_at(next.ok_or(isa(machine.offset, "falls off the code"))?);
        // A conditional SOPP branch to fallthrough has no register effects
        // and contributes one edge to the join. Calls also use Flow::Branch
        // but write a return address.
        if machine.encoding == gfx10::Encoding::Sopp
            && matches!(flow, Flow::Branch(target) if Some(target) == next)
        {
            blocks[b].exit = Exit::Jump(fallthrough()?);
            continue;
        }
        if let Flow::Switch(sw) = flow {
            let targets = sw
                .targets
                .iter()
                .map(|&t| block_at(t))
                .collect::<Result<Vec<_>, _>>()?;
            let guard = sw
                .guard
                .map(|(g_off, b_off)| Ok::<_, ShaderError>((g_off, block_at(b_off)?)))
                .transpose()?;
            switches.push(SwitchLower {
                root_block: b,
                setpc_offset: machine.offset,
                cmp_reg: sw.cmp_reg,
                cmp_scale: sw.cmp_scale,
                targets,
                bound_at: sw.bound_at,
                guard,
            });
            continue;
        }
        let ends = flow != Flow::Next || next.is_none_or(|n| leaders.binary_search(&n).is_ok());
        if ends {
            blocks[b].exit = match flow {
                Flow::Next => Exit::Jump(fallthrough()?),
                Flow::Jump(t) => Exit::Jump(block_at(t)?),
                Flow::Branch(t) => Exit::Branch {
                    taken: block_at(t)?,
                    not_taken: fallthrough()?,
                },
                Flow::Stop if name == "s_setpc_b64" => Exit::Indirect,
                Flow::Stop => Exit::End,
                Flow::Switch(_) => unreachable!("handled above"),
            };
        }
        if let Some((mut reads, writes)) = effects(&machine, &fields, name, lanes, vgprs)? {
            // Lanes disabled in EXEC keep the old value.
            for w in writes.iter().filter(|w| matches!(w, Reg::V(_))) {
                if !reads.contains(w) {
                    reads.push(*w);
                }
            }
            let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
            blocks[b].insts.push(Inst {
                machine,
                fields,
                reads: unset(reads),
                writes: unset(writes),
            });
        }
    }
    for sw in &switches {
        blocks[sw.root_block].exit = emit_switch_tree(
            &mut blocks,
            sw.root_block,
            sw.setpc_offset,
            sw.cmp_reg,
            sw.cmp_scale,
            &sw.targets,
            lanes,
            vgprs,
        )?;
    }
    link(&mut blocks);
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    if !switches.is_empty() {
        let order = reverse_postorder(&blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let idom = idoms(&blocks, &order, &index);
        let (live_in, _) = liveness(&blocks, &order);
        let dominates = |ancestor: usize, mut node: usize| -> bool {
            if index[ancestor] == usize::MAX || index[node] == usize::MAX {
                return false;
            }
            while node != ancestor && node != 0 {
                node = idom[node];
                if node == usize::MAX {
                    return false;
                }
            }
            node == ancestor
        };
        let no_backedge_chain = |top: usize, bottom: usize, include_top: bool| -> bool {
            let mut cur = bottom;
            loop {
                if cur == top && !include_top {
                    return true;
                }
                if !blocks[cur].preds.iter().all(|&p| index[p] < index[cur]) {
                    return false;
                }
                if cur == top {
                    return true;
                }
                if cur == 0 || idom[cur] == usize::MAX {
                    return false;
                }
                cur = idom[cur];
            }
        };
        for sw in &switches {
            if sw.targets.iter().any(|&t| contains(&live_in[t], Reg::Scc)) {
                return Err(ShaderError::Unsupported {
                    offset: sw.setpc_offset,
                    what: "indirect branch",
                });
            }
            let valid = if let Some((guard_off, bounded_block)) = sw.guard {
                blocks
                    .iter()
                    .position(|blk| {
                        blk.insts
                            .last()
                            .is_some_and(|i| i.machine.offset == guard_off)
                    })
                    .is_some_and(|g| {
                        matches!(
                            blocks[g].exit,
                            Exit::Branch { taken, not_taken }
                                if taken != not_taken
                                    && (bounded_block == taken || bounded_block == not_taken)
                        ) && index[g] < index[bounded_block]
                            && index[bounded_block] <= index[sw.root_block]
                            && dominates(g, bounded_block)
                            && dominates(bounded_block, sw.root_block)
                            && no_backedge_chain(bounded_block, sw.root_block, true)
                    })
            } else {
                blocks
                    .iter()
                    .position(|blk| {
                        blk.insts
                            .iter()
                            .any(|i| i.machine.offset == sw.bound_at)
                    })
                    .is_some_and(|bound_block| {
                        index[bound_block] <= index[sw.root_block]
                            && dominates(bound_block, sw.root_block)
                            && no_backedge_chain(bound_block, sw.root_block, false)
                    })
            };
            if !valid {
                return Err(ShaderError::Unsupported {
                    offset: sw.setpc_offset,
                    what: "indirect branch",
                });
            }
        }
    }
    split_irreducible(&mut blocks)?;
    split_shared_loop_exits(&mut blocks);
    split_shared_selection_guards(&mut blocks);

    // Copying a tail that ends the program is tried only for a refused graph,
    // so that no module that compiles without it changes.
    let mut ending = blocks.clone();
    split_ending_loop_exits(&mut ending);
    let ending = (ending.len() != blocks.len()).then_some(ending);
    let renamed = |blocks| rename(blocks, wave64, vgprs, code.to_vec(), code_intervals.clone());
    let mut program = renamed(blocks);
    if let Some(ending) = ending
        && crate::cfg::plan(&program).is_err()
    {
        let split = renamed(ending);
        if crate::cfg::plan(&split).is_ok() {
            program = split;
        }
    }
    refuse_coherent_wait(&program)?;
    Ok(program)
}

fn encode_s_cmp_lt_u32(cmp_reg: u8, threshold: u32) -> Vec<u32> {
    if threshold <= 64 {
        vec![0xBF0A_0000 | ((128 + threshold) << 8) | u32::from(cmp_reg)]
    } else {
        vec![0xBF0A_FF00 | u32::from(cmp_reg), threshold]
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_switch_tree(
    blocks: &mut Vec<Block>,
    root_block: usize,
    offset: usize,
    cmp_reg: u8,
    cmp_scale: u32,
    targets: &[usize],
    lanes: u8,
    vgprs: u16,
) -> Result<Exit, ShaderError> {
    debug_assert!(!targets.is_empty());
    if targets.iter().all(|&t| t == targets[0]) {
        return Ok(Exit::Jump(targets[0]));
    }
    emit_switch_node(
        blocks,
        root_block,
        offset,
        cmp_reg,
        cmp_scale,
        targets,
        0,
        lanes,
        vgprs,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_switch_node(
    blocks: &mut Vec<Block>,
    block_idx: usize,
    offset: usize,
    cmp_reg: u8,
    cmp_scale: u32,
    targets: &[usize],
    base_index: usize,
    lanes: u8,
    vgprs: u16,
) -> Result<Exit, ShaderError> {
    let mid = targets.len() / 2;
    let (left, right) = targets.split_at(mid);
    let threshold = u32::try_from(base_index + mid)
        .ok()
        .and_then(|i| i.checked_mul(cmp_scale))
        .ok_or(ShaderError::Unsupported {
            offset,
            what: "indirect branch",
        })?;

    let mut child_target = |slice: &[usize], child_base: usize| -> Result<usize, ShaderError> {
        if slice.iter().all(|&t| t == slice[0]) {
            return Ok(slice[0]);
        }
        let child_idx = blocks.len();
        blocks.push(Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        });
        let exit = emit_switch_node(
            blocks,
            child_idx,
            offset,
            cmp_reg,
            cmp_scale,
            slice,
            child_base,
            lanes,
            vgprs,
        )?;
        blocks[child_idx].exit = exit;
        Ok(child_idx)
    };

    let taken = child_target(left, base_index)?;
    let not_taken = child_target(right, base_index + mid)?;

    let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
    let cmp_machine = Instruction::new(
        offset,
        gfx10::Encoding::Sopc,
        0x00a,
        encode_s_cmp_lt_u32(cmp_reg, threshold),
    );
    let cmp_fields = cmp_machine.fields(lanes == 2);
    let (cmp_r, cmp_w) = effects(&cmp_machine, &cmp_fields, "s_cmp_lt_u32", lanes, vgprs)?
        .expect("s_cmp_lt_u32 has effects");
    blocks[block_idx].insts.push(Inst {
        machine: cmp_machine,
        fields: cmp_fields,
        reads: unset(cmp_r),
        writes: unset(cmp_w),
    });

    let br_machine =
        Instruction::new(offset, gfx10::Encoding::Sopp, 0x005, vec![0xBF85_0000]);
    let br_fields = br_machine.fields(lanes == 2);
    let (br_r, br_w) = effects(&br_machine, &br_fields, "s_cbranch_scc1", lanes, vgprs)?
        .expect("s_cbranch_scc1 has effects");
    blocks[block_idx].insts.push(Inst {
        machine: br_machine,
        fields: br_fields,
        reads: unset(br_r),
        writes: unset(br_w),
    });

    Ok(Exit::Branch { taken, not_taken })
}

fn merge_code_intervals(list: &[Instruction]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = Vec::new();
    for inst in list {
        let start = inst.offset;
        let end = start + 4 * inst.words.len();
        if let Some(last) = intervals.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            intervals.push((start, end));
        }
    }
    intervals
}

/// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves.
///
/// When it runs out of SGPRs the console compiler saves one in a lane of a
/// spare VGPR (`v_writelane_b32 vN, sX, K`) and takes it back later
/// (`v_readlane_b32 sX, vN, K`). A VGPR whose every use in the program is one
/// of those two forms with a constant lane is such a store: lane K of it is a
/// scalar register by another name. Each (VGPR, lane) gets a register code
/// the program does not use (the trap temporaries first, then SGPRs it never
/// names, then codes from [`PARKED`] up, which no machine word can hold), and
/// the save and the restore become `s_mov_b32` to and from it. Returns those
/// moves (index in `list`, destination code, source code) in order, for
/// `build` to put the codes into the decoded fields. They are then copies for
/// every later stage: a parked descriptor is traced to its load, and nothing
/// is left of a cross-lane operation, which a console wave run as two host
/// waves could not do where not every lane runs (the lane may be in the other
/// wave, or not running).
/// A VGPR of other uses is such a store too from its first save on, when every
/// use from there is one of the two forms, in one block, and saves a lane
/// before it restores it (a register free again after a wave reduction).
/// A register pair parked in two neighbouring lanes (a lane mask, a 64-bit
/// address) moves as a pair (`s_mov_b64`) when every save and every restore
/// of the two lanes come together, so a parked lane mask comes back as the
/// mask it is; otherwise its halves come back as two scalars.
///
/// The compiler reuses a lane once what it held is dead, for a pair first and
/// a scalar later, say. Where that keeps a pair from being one, each life of a
/// lane (the saves that reach a restore in common, and those restores) is a
/// store of its own.
fn unspill(
    list: &mut [gfx10::Instruction],
    flows: &[Flow],
    leaders: &[usize],
    wave64: bool,
    lanes: u8,
    vgprs: u16,
) -> Vec<(usize, u8, u8)> {
    /// `v_writelane_b32 vN, sX, K` / `v_readlane_b32 sX, vN, K`: (save, N, X, K).
    fn parked(inst: &gfx10::Instruction, fields: &Fields) -> Option<(bool, u8, u8, u32)> {
        let Fields::Valu(v) = fields else { return None };
        if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let lane = |op: &Operand| match *op {
            Operand::Const(c @ 128..=191) => Some(u32::from(c) - 128),
            _ => None,
        };
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k]) if *code < 105 => {
                Some((true, reg, *code, lane(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k]) if code < 105 => {
                Some((false, *reg, code, lane(k)?))
            }
            _ => None,
        }
    }
    // VGPRs used by parking alone, the scalar codes the program uses, and
    // per instruction the scalar codes it writes.
    let mut stores = [false; 256];
    let mut other: [Option<usize>; 256] = [None; 256]; // the last such use
    let mut used = [false; 256];
    let mut parks: Vec<Option<(bool, u8, u8, u32)>> = Vec::with_capacity(list.len());
    let mut written: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    let mut read: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else { return Vec::new() };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(effects) = effects(inst, &fields, name, lanes, vgprs) else {
            return Vec::new();
        };
        let mut codes = Vec::new();
        let mut from = Vec::new();
        if let Some((reads, writes)) = effects {
            for &reg in &writes {
                if let Reg::S(c) = reg {
                    codes.push(c);
                }
            }
            for &reg in &reads {
                if let Reg::S(c) = reg {
                    from.push(c);
                }
            }
            // An M0-relative read (`v_movrels_b32`) names every VGPR from its
            // base up; the compiler indexes a small array with it, never the
            // lanes it parks scalars in, so it does not make those VGPRs
            // ordinary ones. (Relative writes still do.)
            let relative = name == "v_movrels_b32";
            let n_reads = reads.len();
            for (k, reg) in reads.into_iter().chain(writes).enumerate() {
                if relative && k < n_reads && matches!(reg, Reg::V(_)) {
                    continue;
                }
                match reg {
                    Reg::S(c) => used[usize::from(c)] = true,
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => stores[usize::from(r)] = true,
                    Reg::V(r) => other[usize::from(r)] = Some(parks.len()),
                    Reg::Scc => {}
                }
            }
        }
        parks.push(park);
        written.push(codes);
        read.push(from);
    }
    let leader = |i: usize| leaders.binary_search(&list[i].offset).is_ok();
    for reg in 0..256 {
        let Some(last) = other[reg] else { continue };
        let of = |p: &Option<(bool, u8, u8, u32)>| p.filter(|p| usize::from(p.1) == reg);
        let first = parks.iter().position(|p| of(p).is_some_and(|p| p.0));
        let late = first.is_some_and(|first| {
            let end = parks.iter().rposition(|p| of(p).is_some()).unwrap_or(first);
            let mut saved = Vec::new();
            last < first
                && !(first + 1..=end).any(leader)
                && parks[first..=end].iter().filter_map(of).all(|(save, _, _, lane)| {
                    if save {
                        saved.push(lane);
                    }
                    saved.contains(&lane)
                })
        });
        let from = if late { first.unwrap_or(0) } else { parks.len() };
        for park in &mut parks[..from] {
            if of(park).is_some() {
                *park = None;
            }
        }
    }
    if parks.iter().all(Option::is_none) {
        return Vec::new();
    }
    // Lane pairs (register, lower lane) that always move together: each
    // save of the lower lane is followed, in the same block and before its
    // register changes, by the save of the next register into the next
    // lane; each restore of the lower lane is followed at once by the
    // restore of the next lane into the next register.
    // The second save may come any number of instructions after the first (the
    // compiler puts loads and constants between the two: five instructions later
    // in the ped mesh programs). Only wave64 programs have pairs: a wave32 mask
    // is one dword, and a pair move of it with its neighbour would hide it.
    // instruction -> the instruction that completes its pair
    let partner = |i: usize| -> Option<usize> {
        let (save, reg, code, lane) = parks[i]?;
        if save {
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((true, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        } else {
            // The second restore may come a few instructions later (the
            // compiler schedules other work between the two): the pair is
            // restored at the first, so nothing between may read or write
            // the second register, write the first, or save into the lanes.
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((false, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.0 && p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                    || read[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        }
    };
    // The store each parking instruction uses, and what the stores are lanes
    // of: one per (VGPR, lane), or (`split`) one per life of it.
    let stores_of = |split: bool| -> (Vec<usize>, Vec<(u8, u32)>) {
        let slot = |i: usize| parks[i].map(|p| (p.1, p.3));
        // Instructions of one store, by the first of them.
        let mut first: Vec<usize> = (0..list.len()).collect();
        if split {
            fn root(first: &mut [usize], mut i: usize) -> usize {
                while first[i] != i {
                    first[i] = first[first[i]];
                    i = first[i];
                }
                i
            }
            let at = |offset: usize| list.partition_point(|i| i.offset < offset);
            for save in (0..list.len()).filter(|&i| parks[i].is_some_and(|p| p.0)) {
                let mut seen = HashSet::new();
                let mut work = vec![save + 1];
                while let Some(from) = work.pop() {
                    for i in from..list.len() {
                        if slot(i).is_some() && slot(i) == slot(save) {
                            if parks[i].is_some_and(|p| p.0) {
                                break;
                            }
                            let (a, b) = (root(&mut first, save), root(&mut first, i));
                            first[a.max(b)] = a.min(b);
                        }
                        let mut go = |to: usize| {
                            if seen.insert(to) {
                                work.push(to);
                            }
                        };
                        match &flows[i] {
                            Flow::Next if i + 1 < list.len() && leader(i + 1) => go(i + 1),
                            Flow::Next => continue,
                            Flow::Stop => {}
                            Flow::Jump(t) => go(at(*t)),
                            Flow::Branch(t) => {
                                go(at(*t));
                                go(i + 1);
                            }
                            Flow::Switch(sw) => {
                                for &t in &sw.targets {
                                    go(at(t));
                                }
                            }
                        }
                        break;
                    }
                }
            }
            for i in 0..list.len() {
                first[i] = root(&mut first, i);
            }
        } else {
            let mut of: HashMap<(u8, u32), usize> = HashMap::new();
            for i in 0..list.len() {
                if let Some(s) = slot(i) {
                    first[i] = *of.entry(s).or_insert(i);
                }
            }
        }
        let mut stores: Vec<((u8, u32), usize)> = (0..list.len())
            .filter(|&i| first[i] == i)
            .filter_map(|i| Some((slot(i)?, i)))
            .collect();
        stores.sort_unstable();
        let number = |i: usize| stores.iter().position(|s| s.1 == first[i]);
        let of = (0..list.len())
            .map(|i| parks[i].and_then(|_| number(i)).unwrap_or(usize::MAX))
            .collect();
        (of, stores.into_iter().map(|s| s.0).collect())
    };
    // The stores that move as pairs (lower, upper) and every store's code;
    // none if the spare codes do not suffice.
    let plan = |split: bool| -> Option<(Vec<usize>, Vec<(usize, usize)>, Vec<u8>)> {
        let (mut of, stores) = stores_of(split);
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (n, &(reg, lane)) in stores.iter().enumerate() {
            if !wave64 || pairs.iter().any(|&(_, upper)| upper == n) {
                continue;
            }
            let lower: Vec<usize> = (0..list.len()).filter(|&i| of[i] == n).collect();
            let partners: Vec<Option<usize>> = lower.iter().map(|&i| partner(i)).collect();
            let mut distinct: Vec<usize> = partners.iter().flatten().copied().collect();
            distinct.sort_unstable();
            distinct.dedup();
            let Some(upper) = distinct.first().map(|&j| of[j]) else {
                continue;
            };
            if stores[upper] == (reg, lane + 1)
                && partners.iter().all(Option::is_some)
                && distinct.len() == lower.len()
                && distinct.iter().all(|&j| of[j] == upper)
                && of.iter().filter(|&&o| o == upper).count() == lower.len()
            {
                pairs.push((n, upper));
            }
        }
        // Lives of one lane that move alike share a code, as they share the lane.
        let role = |n: usize| {
            let (lower, upper) = (pairs.iter().any(|p| p.0 == n), pairs.iter().any(|p| p.1 == n));
            (stores[n], u8::from(lower) + 2 * u8::from(upper))
        };
        let mut shared: Vec<_> = (0..stores.len()).map(role).collect();
        let place: Vec<usize> = {
            let all = shared.clone();
            shared.sort_unstable();
            shared.dedup();
            all.iter().filter_map(|r| shared.binary_search(r).ok()).collect()
        };
        for o in of.iter_mut().filter(|o| **o != usize::MAX) {
            *o = place[*o];
        }
        for p in &mut pairs {
            *p = (place[p.0], place[p.1]);
        }
        pairs.sort_unstable();
        pairs.dedup();
        // Codes for the parked scalars: the trap temporaries (108..=123), then
        // user SGPRs the program never names, from the top, then the codes past
        // the machine's (`PARKED`..=254; 255 stays unused so that the code after a
        // parked one always exists). A material resolve program parks up to 63
        // scalars and leaves about 20 machine codes unused.
        let past = usize::from(PARKED);
        let mut free = [false; 256];
        for c in (0..105).chain(108..=123) {
            free[c] = !used[c];
        }
        free[past..255].fill(true);
        let mut codes: Vec<Option<u8>> = vec![None; shared.len()];
        for &(lower, upper) in &pairs {
            let at = (108..123).chain((0..104).rev()).chain(past..254).find(|&c| free[c] && free[c + 1]);
            // Not enough spare codes: leave the program as it is.
            let c = at?;
            (free[c], free[c + 1]) = (false, false);
            codes[lower] = Some(c as u8);
            codes[upper] = Some(c as u8 + 1);
        }
        for code in codes.iter_mut().filter(|c| c.is_none()) {
            let c = (108..=123).chain((0..105).rev()).chain(past..255).find(|&c| free[c])?;
            free[c] = false;
            *code = Some(c as u8);
        }
        Some((of, pairs, codes.into_iter().flatten().collect()))
    };
    let Some(mut chosen) = plan(false) else { return Vec::new() };
    let lonely = |(of, pairs, _): &(Vec<usize>, Vec<(usize, usize)>, Vec<u8>)| {
        (0..list.len()).any(|i| {
            parks[i].is_some_and(|p| p.0)
                && partner(i).is_some()
                && !pairs.iter().any(|&(lower, upper)| of[i] == lower || of[i] == upper)
        })
    };
    if wave64
        && lonely(&chosen)
        && let Some(split) = plan(true)
        && split.1.len() > chosen.1.len()
    {
        chosen = split;
    }
    let (store, pairs, codes) = chosen;
    let put = |list: &mut [gfx10::Instruction], i: usize, encoding, opcode: u16, word: u32| {
        list[i] = gfx10::Instruction::new(list[i].offset, encoding, opcode, vec![word]);
    };
    // `s_mov_b32` / `s_mov_b64 dst, src` (SOP1, opcodes 3 and 4); `s_nop`. A code
    // from `PARKED` up does not fit the word: s0 stands in for it there.
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let mov = |wide: bool, dst: u8, src: u8| 0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src);
    const NOP: u32 = 0xBF80_0000;
    let mut edits: Vec<(usize, Option<(bool, u8, u8)>)> = Vec::new();
    for i in 0..list.len() {
        let Some((save, _, code, _)) = parks[i] else {
            continue;
        };
        let slot = codes[store[i]];
        if pairs.iter().any(|p| p.0 == store[i]) {
            let Some(j) = partner(i) else { return Vec::new() };
            // A save moves the pair where its second half is saved; a
            // restore where its first half is restored.
            let (at, gone) = if save { (j, i) } else { (i, j) };
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((at, Some((true, dst, src))));
            edits.push((gone, None));
        } else if pairs.iter().any(|p| p.1 == store[i]) {
            // the upper half of a pair: moved with the lower
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    let mut moves = Vec::new();
    for (i, edit) in edits {
        match edit {
            Some((wide, dst, src)) => {
                put(list, i, gfx10::Encoding::Sop1, 3 + u16::from(wide), mov(wide, dst, src));
                moves.push((i, dst, src));
            }
            None => put(list, i, gfx10::Encoding::Sopp, 0, NOP),
        }
    }
    moves.sort_unstable();
    moves
}
