use super::*;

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
pub(in crate::spirv::emit_stage) fn check_static_sampler_reads(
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
