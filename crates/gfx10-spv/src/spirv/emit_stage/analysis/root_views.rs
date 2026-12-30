//! Which buffer loads take their base from a root view
//! ([`EmitOptions::with_root_view_limits`]).

use std::collections::{HashMap, HashSet};

use super::super::super::root::SgprBinding;
use super::super::super::{inline_bits, is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};

#[derive(Clone, Copy)]
enum Def {
    Phi(usize, usize),
    Inst(usize, usize),
}

struct Trace<'a> {
    program: &'a Program,
    const_u32: &'a HashMap<Value, u32>,
    entry: HashMap<Value, (usize, u32)>,
    defs: HashMap<Value, Def>,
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

impl Trace<'_> {
    fn constant(&self, inst: &Inst, op: &Operand) -> Option<u32> {
        inline_bits(op)
            .or_else(|| scalar_value(inst, op, 0).and_then(|v| self.const_u32.get(&v).copied()))
    }

    /// The root field whose dword `dword` (0: address low, 1: address high) `value` comes from,
    /// by copies, by operations that leave the address bits alone, by the two halves of an
    /// added offset, and by phis whose arguments all do. `None` when any way leads elsewhere.
    fn field(&self, value: Value, dword: u32, seen: &mut HashSet<Value>) -> Option<Option<usize>> {
        // `Some(None)`: already on this path, which decides nothing.
        if !seen.insert(value) {
            return Some(None);
        }
        if let Some(&(field, at)) = self.entry.get(&value) {
            return (at == dword).then_some(Some(field));
        }
        match *self.defs.get(&value)? {
            Def::Phi(block, phi) => {
                let mut found = None;
                for &arg in &self.program.blocks[block].phis[phi].args {
                    if let Some(field) = self.field(arg, dword, seen)? {
                        if found.is_some_and(|f| f != field) {
                            return None;
                        }
                        found = Some(field);
                    }
                }
                Some(found)
            }
            Def::Inst(block, index) => {
                let inst = &self.program.blocks[block].insts[index];
                let Fields::Sop { src, .. } = &inst.fields else {
                    return None;
                };
                let at = inst.writes.iter().position(|&(_, w)| w == value)?;
                match inst.name() {
                    "s_mov_b32" | "s_mov_b64" => {
                        let from = scalar_value(inst, src.first()?, u8::try_from(at).ok()?)?;
                        self.field(from, dword, seen)
                    }
                    // Bits of the high word above the address: the stride and the flags.
                    name @ ("s_or_b32" | "s_and_b32") if dword == 1 => {
                        let [a, b] = [src.first()?, src.get(1)?];
                        let (from, mask) = match (self.constant(inst, a), self.constant(inst, b)) {
                            (None, Some(mask)) => (a, mask),
                            (Some(mask), None) => (b, mask),
                            _ => return None,
                        };
                        let keeps = if name == "s_or_b32" {
                            mask & 0xFFFF == 0
                        } else {
                            mask & 0xFFFF == 0xFFFF
                        };
                        keeps.then_some(())?;
                        self.field(scalar_value(inst, from, 0)?, dword, seen)
                    }
                    // One such bit set or cleared in place.
                    "s_bitset0_b32" | "s_bitset1_b32" if dword == 1 => {
                        let Fields::Sop { dst: Some(old), .. } = &inst.fields else {
                            return None;
                        };
                        let bit = self.constant(inst, src.first()?)? & 31;
                        (bit >= 16).then_some(())?;
                        self.field(scalar_value(inst, old, 0)?, dword, seen)
                    }
                    // An offset added to the base: exactly one side leads to a root view.
                    "s_add_u32" if dword == 0 => self.one_side(inst, src, dword, seen),
                    "s_addc_u32" if dword == 1 => self.one_side(inst, src, dword, seen),
                    _ => None,
                }
            }
        }
    }

    fn one_side(
        &self,
        inst: &Inst,
        src: &[Operand],
        dword: u32,
        seen: &mut HashSet<Value>,
    ) -> Option<Option<usize>> {
        let mut found = None;
        for op in src.iter().take(2) {
            if let Some(value) = scalar_value(inst, op, 0) {
                let mut path = seen.clone();
                if let Some(field) = self.field(value, dword, &mut path) {
                    if found.is_some() {
                        return None;
                    }
                    *seen = path;
                    found = Some(field);
                }
            }
        }
        found
    }

    /// Whether some way of computing `value` starts at the low dword of a root view.
    fn mentions(&self, value: Value, seen: &mut HashSet<Value>) -> bool {
        if !seen.insert(value) {
            return false;
        }
        if let Some(&(_, at)) = self.entry.get(&value) {
            return at == 0;
        }
        match self.defs.get(&value) {
            None => false,
            Some(&Def::Phi(block, phi)) => self.program.blocks[block].phis[phi]
                .args
                .iter()
                .any(|&arg| self.mentions(arg, seen)),
            Some(&Def::Inst(block, index)) => {
                let inst = &self.program.blocks[block].insts[index];
                let Fields::Sop { dst, src, .. } = &inst.fields else {
                    return false;
                };
                // The destination too: an operation in place reads its old value.
                src.iter().chain(dst).any(|op| {
                    (0..2u8)
                        .any(|k| scalar_value(inst, op, k).is_some_and(|v| self.mentions(v, seen)))
                })
            }
        }
    }

    /// Where the base of the descriptor of the load `inst` comes from.
    fn base(&self, inst: &Inst, rsrc: &Operand) -> Base {
        let (Some(low), Some(high)) = (scalar_value(inst, rsrc, 0), scalar_value(inst, rsrc, 1))
        else {
            return Base::Elsewhere;
        };
        // A root descriptor read as it is, all four dwords, is bounded by its own size. With a
        // fourth dword of the program's own the size may no longer be checked as bytes.
        if let Some(&(field, 0)) = self.entry.get(&low)
            && (1..4u8).all(|k| {
                scalar_value(inst, rsrc, k)
                    .is_some_and(|v| self.entry.get(&v) == Some(&(field, u32::from(k))))
            })
        {
            return Base::Whole;
        }
        match self.field(low, 0, &mut HashSet::new()).flatten() {
            Some(field) if self.field(high, 1, &mut HashSet::new()) == Some(Some(field)) => {
                Base::View(field)
            }
            _ => Base::Elsewhere,
        }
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
    /// Loads whose base starts at a root view on some way, but not at one view's address as a
    /// whole on every way: they get no limit.
    pub unbounded: usize,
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
    let mut defs = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, Def::Phi(bi, pi));
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, value) in &inst.writes {
                defs.insert(value, Def::Inst(bi, ii));
            }
        }
    }
    let trace = Trace {
        program,
        const_u32,
        entry,
        defs,
    };
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let rsrc = match &inst.fields {
                Fields::Smem { base, .. } if name.starts_with("s_buffer_load") => base,
                Fields::Buffer { rsrc, .. } if name.contains("buffer_load") => rsrc,
                _ => continue,
            };
            match trace.base(inst, rsrc) {
                Base::View(field) => {
                    loads.bounded.insert((bi, ii), field);
                }
                Base::Elsewhere
                    if scalar_value(inst, rsrc, 0)
                        .is_some_and(|low| trace.mentions(low, &mut HashSet::new())) =>
                {
                    loads.unbounded += 1;
                }
                Base::Elsewhere | Base::Whole => {}
            }
        }
    }
    loads
}
