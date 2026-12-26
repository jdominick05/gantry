use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use std::collections::HashMap;

pub(in crate::spirv) fn collect_const_u32(program: &Program, uses_exec: bool) -> HashMap<Value, u32> {
    let entry_exec = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::S(crate::ir::EXEC))
        .map(|&(_, val)| val);
    let entry_exec_hi = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::S(crate::ir::EXEC + 1))
        .map(|&(_, val)| val);
    let mut const_u32: HashMap<Value, u32> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            if bi > 0 {
                for phi in &block.phis {
                    let Reg::S(dst) = phi.reg else {
                        continue;
                    };
                    if is_vcc_reg(Reg::S(dst)) || is_exec_reg(Reg::S(dst)) || dst == crate::ir::M0 {
                        continue;
                    }
                    let mut common: Option<u32> = None;
                    let mut ok = !phi.args.is_empty();
                    for &arg in &phi.args {
                        if arg == phi.value {
                            continue;
                        }
                        let Some(&bits) = const_u32.get(&arg) else {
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
                        && let Some(bits) = common
                        && const_u32.insert(phi.value, bits) != Some(bits)
                    {
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if name == "s_movk_i32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                    && let Fields::Sop { imm: Some(imm), .. } = &inst.fields
                {
                    let bits = i32::from(*imm as i16) as u32;
                    if const_u32.insert(*dst_val, bits) != Some(bits) {
                        changed = true;
                    }
                    continue;
                }
                if name == "v_mov_b32"
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && !super::valu_unsupported_modifier(inst)
                    && matches!(
                        &inst.fields,
                        Fields::Valu(v) if super::half_live::valu_no_mods_no_dpp(v)
                    )
                    && (!uses_exec
                        || (inst.read(Reg::S(crate::ir::EXEC)) == entry_exec
                            && (!program.wave64
                                || inst.read(Reg::S(crate::ir::EXEC + 1)) == entry_exec_hi)))
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let known = super::inline_bits(&src).or_else(|| match src {
                        Operand::Literal(bits) => Some(bits),
                        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
                        Operand::Scalar { code, dwords: 1 }
                            if !is_exec_reg(Reg::S(code))
                                && !is_vcc_reg(Reg::S(code))
                                && code != crate::ir::M0 =>
                        {
                            inst.read(Reg::S(code))
                                .and_then(|v| const_u32.get(&v).copied())
                        }
                        Operand::Vector { reg, dwords: 1 } => inst
                            .read(Reg::V(reg))
                            .and_then(|v| const_u32.get(&v).copied()),
                        _ => None,
                    });
                    if let Some(bits) = known
                        && const_u32.insert(*dst_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                    continue;
                }
                if name == "s_mov_b32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let known = super::inline_bits(&src).or_else(|| match src {
                        Operand::Literal(bits) => Some(bits),
                        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
                        Operand::Scalar { code, dwords: 1 }
                            if !is_exec_reg(Reg::S(code))
                                && !is_vcc_reg(Reg::S(code))
                                && code != crate::ir::M0 =>
                        {
                            inst.read(Reg::S(code))
                                .and_then(|v| const_u32.get(&v).copied())
                        }
                        _ => None,
                    });
                    if let Some(bits) = known
                        && const_u32.insert(*dst_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                    continue;
                }
                if name == "s_mov_b64"
                    && let [(Reg::S(dst_lo), lo_val), (Reg::S(dst_hi), hi_val)] =
                        inst.writes.as_slice()
                    && *dst_lo < crate::ir::VCC
                    && *dst_hi < crate::ir::VCC
                    && *dst_hi == dst_lo.saturating_add(1)
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let (lo_bits, hi_bits) = if let Some((lo, hi)) = super::wide::inline_int64(&src)
                    {
                        (Some(lo), Some(hi))
                    } else {
                        match src {
                            Operand::Literal(bits) => (Some(bits), Some(0)),
                            Operand::Scalar { code: 125, .. } => (Some(0), Some(0)),
                            Operand::Scalar { code, dwords: 2 } => {
                                // Guard each half independently as an ordinary scalar register
                                // (matching `s_mov_b32`). Odd source pairs are accepted to match
                                // `augment_root_const_u32` and root-pointer propagation.
                                let read_const = |c: u8| {
                                    (!is_exec_reg(Reg::S(c))
                                        && !is_vcc_reg(Reg::S(c))
                                        && c != crate::ir::M0)
                                        .then(|| inst.read(Reg::S(c)))
                                        .flatten()
                                        .and_then(|v| const_u32.get(&v).copied())
                                };
                                (read_const(code), code.checked_add(1).and_then(read_const))
                            }
                            _ => (None, None),
                        }
                    };
                    if let Some(bits) = lo_bits
                        && const_u32.insert(*lo_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                    if let Some(bits) = hi_bits
                        && const_u32.insert(*hi_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                }
            }
        }
    }
    const_u32
}
