//! The bound that a root view puts on a buffer load whose descriptor the program builds itself
//! ([`EmitOptions::with_root_view_limits`]).

use super::super::root::SgprBinding;
use super::*;

/// `(bounded, unbounded)`: how many buffer loads of `program` get a root view limit under
/// [`EmitOptions::with_root_view_limits`] with these bindings, and how many start at a root view
/// on some way but cannot be bounded (their base can also be something else). For a host that
/// wants to know what it is not protected against.
pub fn root_view_load_counts(program: &Program, bindings: &[(u8, SgprBinding)]) -> (usize, usize) {
    let entry: Vec<(Value, SgprBinding)> = bindings
        .iter()
        .filter_map(|&(sgpr, binding)| {
            program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::S(sgpr))
                .map(|&(_, value)| (value, binding))
        })
        .collect();
    let constants = super::super::exec::collect_const_u32(program, true);
    let loads = super::analysis::root_view_loads(program, &entry, &constants);
    (loads.bounded.len(), loads.unbounded)
}

impl StageEmit<'_> {
    /// The address of the last byte of the root view that the current instruction's buffer base
    /// comes from, as a `u64`; `None` for every other load. A view that reaches past the end of
    /// the address space ends there. A view of 0 bytes has no last byte: it gives 0, which no
    /// access through a bound base reaches.
    pub(super) fn root_view_last(
        &self,
        writer: &mut Writer,
        at: usize,
    ) -> Result<Option<u32>, ShaderError> {
        let Some(&member) = self.root_views.get(&self.current_site.get()) else {
            return Ok(None);
        };
        let pointer_type = self
            .push_uvec4_pointer
            .expect("a descriptor root field is a uvec4 member");
        let vector_type = self.uvec4_type.expect("uvec4 for a descriptor root field");
        let chain = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[pointer_type, chain, self.push, self.index_constants[member]],
        );
        let descriptor = writer.id();
        writer.op(OP_LOAD, &[vector_type, descriptor, chain]);
        let mut dwords = [0u32; 3];
        for (lane, dword) in (0u32..).zip(dwords.iter_mut()) {
            *dword = writer.id();
            writer.op(
                OP_COMPOSITE_EXTRACT,
                &[self.u32_type, *dword, descriptor, lane],
            );
        }
        let high = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, high, dwords[1], self.u32_constants[&0xFFFF]],
        );
        // The same canonical form that a load gives its own address.
        let base = self.pack_u64(writer, dwords[0], high);
        let base = self.sign_extend_48bit(writer, base, at)?;
        let size = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, size, dwords[2]]);
        let to_last = writer.id();
        writer.op(
            OP_I_SUB,
            &[self.u64_type, to_last, size, self.u64_constants[&1]],
        );
        let sum = writer.id();
        writer.op(OP_IADD, &[self.u64_type, sum, base, to_last]);
        let wrapped = self.compare(writer, OP_U_LESS_THAN, sum, base);
        let sum = self.select(
            writer,
            self.u64_type,
            wrapped,
            self.u64_constants[&u64::MAX],
            sum,
        );
        let empty = self.compare(writer, OP_I_EQUAL, dwords[2], self.zero);
        Ok(Some(self.select(
            writer,
            self.u64_type,
            empty,
            self.u64_constants[&0],
            sum,
        )))
    }

    /// `allowed && address + bytes - 1 <= view last`, or `allowed` as it is for a load that no
    /// root view bounds. `allowed` already says that the access does not wrap past the end of
    /// the address space and that its base is not 0 (`mubuf_bounds`).
    pub(super) fn within_root_view(
        &self,
        writer: &mut Writer,
        allowed: u32,
        address: u32,
        bytes: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let Some(last) = self.root_view_last(writer, at)? else {
            return Ok(allowed);
        };
        let to_end = writer.id();
        writer.op(
            OP_I_SUB,
            &[self.u64_type, to_end, bytes, self.u64_constants[&1]],
        );
        let end = writer.id();
        writer.op(OP_IADD, &[self.u64_type, end, address, to_end]);
        let fits = writer.id();
        writer.op(OP_U_GREATER_THAN_EQUAL, &[self.bool_type, fits, last, end]);
        let both = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, both, allowed, fits]);
        Ok(both)
    }
}
