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
    let loads = super::analysis::root_view_loads(program, &entry, &std::collections::HashMap::new());
    (loads.bounded.len(), loads.unbounded)
}

impl StageEmit<'_> {
    /// The address one past the root view that the current instruction's buffer base comes
    /// from, as a `u64`; `None` for every other load. A view of 0 bytes ends at its base.
    pub(super) fn root_view_end(&self, writer: &mut Writer) -> Option<u32> {
        let &member = self.root_views.get(&self.current_site.get())?;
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
        let base = self.pack_u64(writer, dwords[0], high);
        let size = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, size, dwords[2]]);
        let end = writer.id();
        writer.op(OP_IADD, &[self.u64_type, end, base, size]);
        Some(end)
    }

    /// `allowed && address + bytes <= view end`, or `allowed` as it is for a load that no root
    /// view bounds.
    pub(super) fn within_root_view(
        &self,
        writer: &mut Writer,
        allowed: u32,
        address: u32,
        bytes: u32,
    ) -> u32 {
        let Some(end) = self.root_view_end(writer) else {
            return allowed;
        };
        let last = writer.id();
        writer.op(OP_IADD, &[self.u64_type, last, address, bytes]);
        let fits = writer.id();
        writer.op(OP_U_GREATER_THAN_EQUAL, &[self.bool_type, fits, end, last]);
        let both = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, both, allowed, fits]);
        both
    }
}
