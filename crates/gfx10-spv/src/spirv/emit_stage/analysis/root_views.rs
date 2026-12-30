//! Which buffer loads take their base from a root view
//! ([`EmitOptions::with_root_view_limits`]).

use std::collections::{HashMap, HashSet};

use super::super::super::root::SgprBinding;
use super::super::super::{inline_bits, is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};

/// What a value is as one dword of an address.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Half {
    /// Not decided yet: every way to it so far goes around a loop.
    Open,
    /// This dword of the address of this root field's view, or of an address computed from it.
    View(usize),
    Other,
}

impl Half {
    /// Of two ways that may be taken.
    fn meet(self, other: Half) -> Half {
        match (self, other) {
            (Half::Open, half) | (half, Half::Open) => half,
            (a, b) if a == b => a,
            _ => Half::Other,
        }
    }

    /// Of an address and the offset added to it: exactly one side leads to a view, and the other
    /// is computed from none.
    fn added(self, other: Half) -> Half {
        match (self, other) {
            (Half::Other, half) | (half, Half::Other) => half,
            (Half::Open, half) | (half, Half::Open) => half,
            _ => Half::Other,
        }
    }
}

fn scalar_value(inst: &Inst, op: &Operand, k: u8) -> Option<Value> {
    let Operand::Scalar { code, .. } = *op else {
        return None;
    };
    let code = code.checked_add(k)?;
    let reg = Reg::S(code);
    if code == NULL || code == M0 || is_exec_reg(reg) || is_vcc_reg(reg) {
        return None;
    }
    inst.read(reg)
}

/// The [`Half`] of every value, as the low (`dword` 0) or high dword of an address: followed by
/// copies, by operations that leave the address bits alone, by the two halves of an added offset,
/// and by phis whose sources all lead to one view. An offset that is itself [`derived`] from a
/// view's address, such as the distance to another view, makes the sum something else. Every value
/// starts open and only ever moves down, from open to a view to something else, so this ends. A sum
/// does not move down by itself: it is of one view while the other side is something else, and of
/// none while both are views.
fn halves(
    program: &Program,
    entry: &HashMap<Value, (usize, u32)>,
    derived: &HashSet<Value>,
    const_u32: &HashMap<Value, u32>,
    dword: u32,
) -> HashMap<Value, Half> {
    let mut halves: HashMap<Value, Half> = HashMap::new();
    for (&value, &(field, at)) in entry {
        let half = if at == dword {
            Half::View(field)
        } else {
            Half::Other
        };
        halves.insert(value, half);
    }
    for block in &program.blocks {
        for phi in &block.phis {
            halves.insert(phi.value, Half::Open);
        }
        for inst in &block.insts {
            for &(_, value) in &inst.writes {
                halves.insert(value, Half::Open);
            }
        }
    }
    // A value with no definition here and no root field behind it is something else.
    let get = |halves: &HashMap<Value, Half>, value: Value| {
        halves.get(&value).copied().unwrap_or(Half::Other)
    };
    let constant = |inst: &Inst, op: &Operand| {
        inline_bits(op)
            .or_else(|| scalar_value(inst, op, 0).and_then(|v| const_u32.get(&v).copied()))
    };
    let transfer = |halves: &HashMap<Value, Half>, inst: &Inst, value: Value| -> Half {
        let of =
            |op: &Operand, k: u8| scalar_value(inst, op, k).map_or(Half::Other, |v| get(halves, v));
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return Half::Other;
        };
        let Some(at) = inst.writes.iter().position(|&(_, w)| w == value) else {
            return Half::Other;
        };
        // A sum of an address and an offset. An operand that is computed from a view's address
        // without being one is no offset: with it the sum may lie anywhere.
        let sum = |a: &Operand, b: &Operand| {
            let no_offset = |op: &Operand| {
                let Operand::Scalar { code, .. } = *op else {
                    return false;
                };
                of(op, 0) == Half::Other
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| derived.contains(&v))
            };
            if no_offset(a) || no_offset(b) {
                Half::Other
            } else {
                of(a, 0).added(of(b, 0))
            }
        };
        match (inst.name(), src.first(), src.get(1)) {
            ("s_mov_b32" | "s_mov_b64", Some(from), _) => {
                u8::try_from(at).map_or(Half::Other, |k| of(from, k))
            }
            // Bits of the high word above the address: the stride and the flags.
            (name @ ("s_or_b32" | "s_and_b32"), Some(a), Some(b)) if dword == 1 && at == 0 => {
                let (from, mask) = match (constant(inst, a), constant(inst, b)) {
                    (None, Some(mask)) => (a, mask),
                    (Some(mask), None) => (b, mask),
                    _ => return Half::Other,
                };
                let keeps = if name == "s_or_b32" {
                    mask & 0xFFFF == 0
                } else {
                    mask & 0xFFFF == 0xFFFF
                };
                if keeps { of(from, 0) } else { Half::Other }
            }
            // One such bit set or cleared in place.
            ("s_bitset0_b32" | "s_bitset1_b32", Some(bit), _) if dword == 1 && at == 0 => {
                match (dst, constant(inst, bit)) {
                    (Some(old), Some(bit)) if bit & 31 >= 16 => of(old, 0),
                    _ => Half::Other,
                }
            }
            ("s_add_u32", Some(a), Some(b)) if dword == 0 && at == 0 => sum(a, b),
            ("s_addc_u32", Some(a), Some(b)) if dword == 1 && at == 0 => sum(a, b),
            _ => Half::Other,
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if entry.contains_key(&phi.value) {
                    continue;
                }
                let half = program
                    .phi_sources(bi, phi)
                    .fold(get(&halves, phi.value), |half, source| {
                        half.meet(source.map_or(Half::Other, |v| get(&halves, v)))
                    });
                if half != get(&halves, phi.value) {
                    halves.insert(phi.value, half);
                    changed = true;
                }
            }
            for inst in &block.insts {
                for &(_, value) in &inst.writes {
                    let half = get(&halves, value).meet(transfer(&halves, inst, value));
                    if half != get(&halves, value) {
                        halves.insert(value, half);
                        changed = true;
                    }
                }
            }
        }
    }
    halves
}

/// Every value that is computed from either dword of a root view's address, by whatever scalar or
/// vector instruction, whether it still is an address or not. An address that goes through memory
/// (LDS, scratch, a buffer) is not followed.
fn derived(program: &Program, entry: &HashMap<Value, (usize, u32)>) -> HashSet<Value> {
    let mut derived: HashSet<Value> = entry
        .iter()
        .filter(|&(_, &(_, at))| at < 2)
        .map(|(&value, _)| value)
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !derived.contains(&phi.value)
                    && program
                        .phi_sources(bi, phi)
                        .flatten()
                        .any(|v| derived.contains(&v))
                {
                    derived.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let scalar = matches!(inst.fields, Fields::Sop { .. });
                // A comparison gives a mask, not a part of what it compares.
                if reads_memory(inst) || inst.name().starts_with("v_cmp") {
                    continue;
                }
                // SCC only decides, and so does EXEC for a vector instruction.
                let from = inst.reads.iter().any(|&(reg, v)| {
                    reg != Reg::Scc && (scalar || !is_exec_reg(reg)) && derived.contains(&v)
                });
                if from {
                    for &(_, value) in &inst.writes {
                        changed |= derived.insert(value);
                    }
                }
            }
        }
    }
    derived
}

/// Whether what `inst` writes comes from memory, so that an address it reads does not pass into
/// it. Every other instruction passes one on, so a kind that is not named here cannot lose it.
/// The DS shuffles move registers between lanes and reach no memory.
fn reads_memory(inst: &Inst) -> bool {
    match inst.fields {
        Fields::Smem { .. }
        | Fields::Buffer { .. }
        | Fields::Image { .. }
        | Fields::Flat { .. } => true,
        Fields::Ds { .. } => !matches!(
            inst.name(),
            "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"
        ),
        _ => false,
    }
}

enum Base {
    /// The address of this root field's view, in a descriptor that the program builds.
    View(usize),
    /// A root descriptor read whole and unchanged.
    Whole,
    Elsewhere,
}

/// What the buffer loads of a program take from root views.
#[derive(Default)]
pub(in crate::spirv::emit_stage) struct RootViewLoads {
    /// `(block, instruction) -> root field` for every buffer load whose base address the
    /// program takes from a root view while it builds the rest of the descriptor itself.
    pub bounded: HashMap<(usize, usize), usize>,
    /// Loads whose base address is computed from a root view's, but is not known to be one
    /// view's address on every way: they get no limit.
    pub unbounded: usize,
}

/// Where the base of the descriptor of the load `inst` comes from, given the halves of every
/// value as a low and as a high dword.
fn base_of(
    inst: &Inst,
    rsrc: &Operand,
    entry: &HashMap<Value, (usize, u32)>,
    low_halves: &HashMap<Value, Half>,
    high_halves: &HashMap<Value, Half>,
) -> Base {
    let (Some(low), Some(high)) = (scalar_value(inst, rsrc, 0), scalar_value(inst, rsrc, 1)) else {
        return Base::Elsewhere;
    };
    // A root descriptor read as it is, all four dwords, is bounded by its own size. With a
    // fourth dword of the program's own the size may no longer be checked as bytes.
    if let Some(&(field, 0)) = entry.get(&low)
        && (1..4u8).all(|k| {
            scalar_value(inst, rsrc, k)
                .is_some_and(|v| entry.get(&v) == Some(&(field, u32::from(k))))
        })
    {
        return Base::Whole;
    }
    match (low_halves.get(&low), high_halves.get(&high)) {
        (Some(&Half::View(a)), Some(&Half::View(b))) if a == b => Base::View(a),
        _ => Base::Elsewhere,
    }
}

pub(in crate::spirv::emit_stage) fn root_view_loads(
    program: &Program,
    sgpr_bindings: &[(Value, SgprBinding)],
    const_u32: &HashMap<Value, u32>,
) -> RootViewLoads {
    let entry: HashMap<Value, (usize, u32)> = sgpr_bindings
        .iter()
        .filter_map(|&(value, binding)| match binding {
            SgprBinding::Descriptor { field, dword } => Some((value, (field, dword))),
            _ => None,
        })
        .collect();
    let mut loads = RootViewLoads::default();
    if entry.is_empty() {
        return loads;
    }
    let derived = derived(program, &entry);
    let low_halves = halves(program, &entry, &derived, const_u32, 0);
    let high_halves = halves(program, &entry, &derived, const_u32, 1);
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let rsrc = match &inst.fields {
                Fields::Smem { base, .. } if name.starts_with("s_buffer_load") => base,
                Fields::Buffer { rsrc, .. } if name.contains("buffer_load") => rsrc,
                _ => continue,
            };
            match base_of(inst, rsrc, &entry, &low_halves, &high_halves) {
                Base::View(field) => {
                    loads.bounded.insert((bi, ii), field);
                }
                Base::Elsewhere
                    if (0..2u8).any(|k| {
                        let Operand::Scalar { code, .. } = *rsrc else {
                            return false;
                        };
                        code.checked_add(k)
                            .and_then(|code| inst.read(Reg::S(code)))
                            .is_some_and(|v| derived.contains(&v))
                    }) =>
                {
                    loads.unbounded += 1;
                }
                Base::Elsewhere | Base::Whole => {}
            }
        }
    }
    loads
}
