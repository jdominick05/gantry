use super::all_active::analyze_exec_all_active;
use super::*;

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

/// Computes the required private `Function`-storage scratch size in dwords for
/// a shader containing `scratch_*` instructions, refusing unbounded dynamic
/// offsets, negative offsets, unsupported flags, or unsupported `saddr` by name.
pub(in crate::spirv::emit_stage) fn analyze_scratch(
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
