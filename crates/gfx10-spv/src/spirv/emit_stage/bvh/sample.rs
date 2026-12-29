//! The ray sample recorder behind
//! `BvhTelemetry::CountersAndRaySamplesAt`: one out-of-line function per
//! module, called by the BVH helper after it has its result. Layout and arming
//! are described in [`crate::spirv::bvh_samples`].
//!
//! It has no loops and returns nothing, so it cannot change the shader's
//! control flow or results. An invocation's decision lives in one `Private`
//! word: `0` undecided, `1` not sampled, otherwise
//! `0x8000_0000 | generation << 12 | ray << 8 | next_step`.

use super::{ResolvedBvhSpec, program_uses_bvh};
use crate::ir::Program;
use crate::spirv::bvh_samples::{self as layout, flag, header_word, word};
use crate::spirv::emit_stage::StageEmit;
use crate::spirv::writer::*;
use crate::spirv::{BvhAddressMode, HelperClass};

const STATE_NOT_SAMPLED: u32 = 1;
const STATE_SAMPLED: u32 = 0x8000_0000;
const STATE_GENERATION_SHIFT: u32 = 12;
const STATE_RAY_SHIFT: u32 = 8;
const STATE_STEP_MASK: u32 = 0xFF;

const _: () = assert!(layout::MAX_RAYS.is_power_of_two() && layout::MAX_RAYS <= 16);
const _: () = assert!(layout::MAX_STEPS.is_power_of_two() && layout::MAX_STEPS <= STATE_STEP_MASK);

/// Reserved SPIR-V ids and fixed parameters of the sample recorder.
#[derive(Clone, Copy)]
pub(in crate::spirv::emit_stage) struct BvhSampleIds {
    pub(in crate::spirv::emit_stage) function: u32,
    pub(in crate::spirv::emit_stage) function_type: u32,
    /// The `Private` `u32` holding the invocation's decision.
    pub(in crate::spirv::emit_stage) state: u32,
    pub(in crate::spirv::emit_stage) sample_offset: u32,
    pub(in crate::spirv::emit_stage) shader_tag: u32,
    pub(in crate::spirv::emit_stage) address_mode: BvhAddressMode,
}

/// Values the BVH helper hands to the recorder.
#[derive(Clone, Copy)]
pub(super) struct BvhSampleArgs {
    pub(super) telem_bda: u32,
    pub(super) active: u32,
    pub(super) site: u32,
    pub(super) node_pointer: u32,
    pub(super) node_type: u32,
    pub(super) guest_address: u32,
    pub(super) resolved_address: u32,
    /// `type_ok`, `is_known`, `in_size`, `in_va48`.
    pub(super) guards: [u32; 4],
    pub(super) descriptor: [u32; 4],
    pub(super) extent: u32,
    pub(super) origin: [u32; 3],
    pub(super) direction: [u32; 3],
    pub(super) inverse_direction: [u32; 3],
    pub(super) result: u32,
}

impl BvhSampleArgs {
    fn operands(&self) -> Vec<u32> {
        let mut out = vec![
            self.telem_bda,
            self.active,
            self.site,
            self.node_pointer,
            self.node_type,
            self.guest_address,
            self.resolved_address,
        ];
        out.extend(self.guards);
        out.extend(self.descriptor);
        out.push(self.extent);
        out.extend(self.origin);
        out.extend(self.direction);
        out.extend(self.inverse_direction);
        out.push(self.result);
        out
    }
}

/// The recorder's parameter types, in [`BvhSampleArgs::operands`] order.
pub(in crate::spirv::emit_stage) fn bvh_sample_parameter_types(
    u32_ty: u32,
    u64_ty: u32,
    bool_ty: u32,
    result_struct: u32,
) -> Vec<u32> {
    let mut out = vec![u64_ty, bool_ty, u32_ty, u64_ty, u32_ty, u64_ty, u64_ty];
    out.extend([bool_ty; 4]);
    out.extend([u32_ty; 14]);
    out.push(result_struct);
    out
}

/// Constants the recorder and its call sites need.
pub(in crate::spirv::emit_stage) fn collect_bvh_sample_constants(
    program: &Program,
    sample_offset: u32,
    shader_tag: u32,
    u32_bits: &mut Vec<u32>,
    u64_bits: &mut Vec<u64>,
) {
    debug_assert!(program_uses_bvh(program));
    u32_bits.extend([
        0,
        1,
        STATE_STEP_MASK,
        STATE_RAY_SHIFT,
        STATE_GENERATION_SHIFT,
        STATE_SAMPLED,
        STATE_NOT_SAMPLED,
        SCOPE_DEVICE,
        MEMORY_SEMANTICS_RELAXED,
        layout::ARM_GENERATION_SHIFT,
        layout::ARM_COUNT_MASK,
        layout::MAX_GENERATION,
        layout::MAX_RAYS,
        layout::MAX_RAYS - 1,
        layout::MAX_STEPS,
        layout::CHECKSUM_SEED,
        layout::CHECKSUM_PRIME,
        flag::NODE_VALID,
        flag::NODE_READ,
        flag::ADDRESS_HOOK,
        flag::DESCRIPTOR_TYPE_OK,
        flag::NODE_TYPE_KNOWN,
        flag::IN_SIZE,
        flag::IN_ADDRESS_RANGE,
        shader_tag,
    ]);
    u32_bits.extend(
        program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .filter(|inst| {
                matches!(
                    inst.name(),
                    "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
                )
            })
            .map(|inst| inst.machine.offset as u32),
    );
    u64_bits.extend([
        0,
        32,
        u64::from(sample_offset),
        u64::from(layout::HEADER_BYTES),
        u64::from(layout::RECORD_BYTES),
    ]);
    u64_bits.extend((0..layout::RECORD_DWORDS as u64).map(|k| 4 * k));
}

impl StageEmit<'_> {
    pub(super) fn call_bvh_sample(
        &self,
        writer: &mut Writer,
        ids: BvhSampleIds,
        args: BvhSampleArgs,
    ) {
        let result = writer.id();
        let mut operands = vec![self.void_type, result, ids.function];
        operands.extend(args.operands());
        writer.op(OP_FUNCTION_CALL, &operands);
    }

    pub(in crate::spirv::emit_stage) fn emit_bvh_sample(
        &self,
        writer: &mut Writer,
        ids: BvhSampleIds,
        spec: ResolvedBvhSpec,
    ) {
        let (u32_ty, u64_ty, bool_ty) = (self.u32_type, self.u64_type, self.bool_type);
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];
        let (scope, relaxed) = (ku32(SCOPE_DEVICE), ku32(MEMORY_SEMANTICS_RELAXED));

        writer.op(
            OP_FUNCTION,
            &[
                self.void_type,
                ids.function,
                self.helper_fn_control(HelperClass::Heavy),
                ids.function_type,
            ],
        );
        let param = |w: &mut Writer, ty: u32| {
            let id = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[ty, id]);
            id
        };
        let telem_bda = param(writer, u64_ty);
        let active = param(writer, bool_ty);
        let site = param(writer, u32_ty);
        let node_pointer = param(writer, u64_ty);
        let node_type = param(writer, u32_ty);
        let guest_address = param(writer, u64_ty);
        let resolved_address = param(writer, u64_ty);
        let guards: [u32; 4] = std::array::from_fn(|_| param(writer, bool_ty));
        let descriptor: [u32; 4] = std::array::from_fn(|_| param(writer, u32_ty));
        let extent = param(writer, u32_ty);
        let origin: [u32; 3] = std::array::from_fn(|_| param(writer, u32_ty));
        let direction: [u32; 3] = std::array::from_fn(|_| param(writer, u32_ty));
        let inverse: [u32; 3] = std::array::from_fn(|_| param(writer, u32_ty));
        let result_struct = self
            .bvh_helper
            .map(|helper| helper.result_struct)
            .expect("the recorder is emitted with the BVH helper");
        let result = param(writer, result_struct);

        let labels: [u32; 13] = std::array::from_fn(|_| writer.id());
        let [
            entry,
            load_blk,
            claim_blk,
            armed_blk,
            add_blk,
            add_merge,
            claim_merge,
            decided_blk,
            write_blk,
            read_blk,
            words_blk,
            done_blk,
            ret_blk,
        ] = labels;

        // Nothing without a device address or on an inactive lane.
        writer.op(OP_LABEL, &[entry]);
        let has_bda = self.bvh_cmp(writer, OP_I_NOT_EQUAL, telem_bda, ku64(0));
        let go = self.bvh_bool(writer, OP_LOGICAL_AND, has_bda, active);
        writer.op(OP_SELECTION_MERGE, &[ret_blk, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[go, load_blk, ret_blk]);

        writer.op(OP_LABEL, &[load_blk]);
        let state = writer.id();
        writer.op(OP_LOAD, &[u32_ty, state, ids.state]);
        let undecided = self.bvh_cmp(writer, OP_I_EQUAL, state, ku32(0));
        writer.op(OP_SELECTION_MERGE, &[decided_blk, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[undecided, claim_blk, decided_blk]);

        // First intersection. Disarmed, the arm word is the only access.
        writer.op(OP_LABEL, &[claim_blk]);
        let arm_address = self.bvh_u64(
            writer,
            OP_IADD,
            telem_bda,
            ku64(u64::from(ids.sample_offset)),
        );
        let arm_pointer = writer.id();
        writer.op(
            OP_CONVERT_U_TO_PTR,
            &[self.value_pointer, arm_pointer, arm_address],
        );
        let arm = writer.id();
        writer.op(OP_ATOMIC_LOAD, &[u32_ty, arm, arm_pointer, scope, relaxed]);
        let arm_generation = self.bvh_u32(
            writer,
            OP_SHIFT_RIGHT_LOGICAL,
            arm,
            ku32(layout::ARM_GENERATION_SHIFT),
        );
        let arm_count = self.bvh_u32(writer, OP_BITWISE_AND, arm, ku32(layout::ARM_COUNT_MASK));
        let armed = self.bvh_cmp(writer, OP_I_NOT_EQUAL, arm_generation, ku32(0));
        writer.op(OP_SELECTION_MERGE, &[claim_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[armed, armed_blk, claim_merge]);

        // Armed: count this invocation, and take a slot when its number is on
        // the stride and one is free, so the slot count cannot run into the
        // generation. A shader the header's tag does not name adds nothing to
        // the count and takes no slot. The tag, the stride and the number only
        // decide whether to ask; none reaches an address.
        writer.op(OP_LABEL, &[armed_blk]);
        let header_pointer = |writer: &mut Writer, header: usize| {
            let address = self.bvh_u64(writer, OP_IADD, arm_address, ku64(4 * header as u64));
            let pointer = writer.id();
            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
            pointer
        };
        let stride_pointer = header_pointer(writer, header_word::STRIDE);
        let stride = writer.id();
        writer.op(
            OP_ATOMIC_LOAD,
            &[u32_ty, stride, stride_pointer, scope, relaxed],
        );
        let only_pointer = header_pointer(writer, header_word::ONLY);
        let only = writer.id();
        writer.op(
            OP_ATOMIC_LOAD,
            &[u32_ty, only, only_pointer, scope, relaxed],
        );
        let every = self.bvh_cmp(writer, OP_I_EQUAL, only, ku32(0));
        let named = self.bvh_cmp(writer, OP_I_EQUAL, only, ku32(ids.shader_tag));
        let wanted = self.bvh_bool(writer, OP_LOGICAL_OR, every, named);
        let one = self.bvh_sel(writer, u32_ty, wanted, ku32(1), ku32(0));
        let asked_pointer = header_pointer(writer, header_word::ASKED);
        let number = writer.id();
        writer.op(
            OP_ATOMIC_I_ADD,
            &[u32_ty, number, asked_pointer, scope, relaxed, one],
        );
        // Strides 0 and 1 take every number.
        let divisor = self.bvh_umax(writer, stride, ku32(1));
        let remainder = self.bvh_u32(writer, OP_U_MOD, number, divisor);
        let on_stride = self.bvh_cmp(writer, OP_I_EQUAL, remainder, ku32(0));
        let picked = self.bvh_bool(writer, OP_LOGICAL_AND, on_stride, wanted);
        let free = self.bvh_cmp(writer, OP_U_LESS_THAN, arm_count, ku32(layout::MAX_RAYS));
        let want = self.bvh_bool(writer, OP_LOGICAL_AND, picked, free);
        writer.op(OP_SELECTION_MERGE, &[add_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[want, add_blk, add_merge]);

        writer.op(OP_LABEL, &[add_blk]);
        let old = writer.id();
        writer.op(
            OP_ATOMIC_I_ADD,
            &[u32_ty, old, arm_pointer, scope, relaxed, ku32(1)],
        );
        let generation = self.bvh_u32(
            writer,
            OP_SHIFT_RIGHT_LOGICAL,
            old,
            ku32(layout::ARM_GENERATION_SHIFT),
        );
        let count = self.bvh_u32(writer, OP_BITWISE_AND, old, ku32(layout::ARM_COUNT_MASK));
        // The slot must belong to the arming whose stride picked it.
        let same_arming = self.bvh_cmp(writer, OP_I_EQUAL, generation, arm_generation);
        let got_slot = self.bvh_cmp(writer, OP_U_LESS_THAN, count, ku32(layout::MAX_RAYS));
        let ok = self.bvh_bool(writer, OP_LOGICAL_AND, same_arming, got_slot);
        // The count of `n` armed rays runs up to the limit, so counting down
        // from the last slot fills slots `0..n`.
        let ray = self.bvh_u32(writer, OP_BITWISE_XOR, count, ku32(layout::MAX_RAYS - 1));
        let generation_bits = self.bvh_u32(
            writer,
            OP_SHIFT_LEFT_LOGICAL,
            generation,
            ku32(STATE_GENERATION_SHIFT),
        );
        let ray_bits = self.bvh_u32(writer, OP_SHIFT_LEFT_LOGICAL, ray, ku32(STATE_RAY_SHIFT));
        let tagged = self.bvh_u32(writer, OP_BITWISE_OR, ku32(STATE_SAMPLED), generation_bits);
        let tagged = self.bvh_u32(writer, OP_BITWISE_OR, tagged, ray_bits);
        let claimed = self.bvh_sel(writer, u32_ty, ok, tagged, ku32(STATE_NOT_SAMPLED));
        writer.op(OP_BRANCH, &[add_merge]);

        writer.op(OP_LABEL, &[add_merge]);
        let asked_for = writer.id();
        writer.op(
            OP_PHI,
            &[
                u32_ty,
                asked_for,
                ku32(STATE_NOT_SAMPLED),
                armed_blk,
                claimed,
                add_blk,
            ],
        );
        writer.op(OP_BRANCH, &[claim_merge]);

        writer.op(OP_LABEL, &[claim_merge]);
        let decided = writer.id();
        writer.op(
            OP_PHI,
            &[
                u32_ty,
                decided,
                ku32(STATE_NOT_SAMPLED),
                claim_blk,
                asked_for,
                add_merge,
            ],
        );
        writer.op(OP_STORE, &[ids.state, decided]);
        writer.op(OP_BRANCH, &[decided_blk]);

        writer.op(OP_LABEL, &[decided_blk]);
        let current = writer.id();
        writer.op(
            OP_PHI,
            &[u32_ty, current, state, load_blk, decided, claim_merge],
        );
        let sampled_bit = self.bvh_u32(writer, OP_BITWISE_AND, current, ku32(STATE_SAMPLED));
        let sampled = self.bvh_cmp(writer, OP_I_NOT_EQUAL, sampled_bit, ku32(0));
        let step = self.bvh_u32(writer, OP_BITWISE_AND, current, ku32(STATE_STEP_MASK));
        let room = self.bvh_cmp(writer, OP_U_LESS_THAN, step, ku32(layout::MAX_STEPS));
        let record = self.bvh_bool(writer, OP_LOGICAL_AND, sampled, room);
        writer.op(OP_SELECTION_MERGE, &[done_blk, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[record, write_blk, done_blk]);

        writer.op(OP_LABEL, &[write_blk]);
        let next = self.bvh_u32(writer, OP_IADD, current, ku32(1));
        writer.op(OP_STORE, &[ids.state, next]);
        let generation_shifted = self.bvh_u32(
            writer,
            OP_SHIFT_RIGHT_LOGICAL,
            current,
            ku32(STATE_GENERATION_SHIFT),
        );
        let generation = self.bvh_u32(
            writer,
            OP_BITWISE_AND,
            generation_shifted,
            ku32(layout::MAX_GENERATION),
        );
        let ray_shifted = self.bvh_u32(
            writer,
            OP_SHIFT_RIGHT_LOGICAL,
            current,
            ku32(STATE_RAY_SHIFT),
        );
        // Both indices are bounded before the address is formed: the ray by
        // this mask, the step by `room`.
        let ray = self.bvh_u32(
            writer,
            OP_BITWISE_AND,
            ray_shifted,
            ku32(layout::MAX_RAYS - 1),
        );
        let ray_first = self.bvh_u32(writer, OP_I_MUL, ray, ku32(layout::MAX_STEPS));
        let index = self.bvh_u32(writer, OP_IADD, ray_first, step);
        let index64 = self.bvh_u64_from_u32(writer, index);
        let record_offset = self.bvh_u64(
            writer,
            OP_I_MUL,
            index64,
            ku64(u64::from(layout::RECORD_BYTES)),
        );
        let region = self.bvh_u64(
            writer,
            OP_IADD,
            telem_bda,
            ku64(u64::from(ids.sample_offset)),
        );
        let records = self.bvh_u64(
            writer,
            OP_IADD,
            region,
            ku64(u64::from(layout::HEADER_BYTES)),
        );
        let record_address = self.bvh_u64(writer, OP_IADD, records, record_offset);
        let read = self.bvh_cmp(writer, OP_I_NOT_EQUAL, resolved_address, ku64(0));
        writer.op(OP_SELECTION_MERGE, &[words_blk, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[read, read_blk, words_blk]);

        // Node words, never past the smallest node the specification has, except
        // that a box32 node is read to its own size: its bounds need it.
        writer.op(OP_LABEL, &[read_blk]);
        let smallest = spec.box16_size.min(spec.box32_size).min(spec.tri_size);
        let readable = (smallest as usize / 4).min(layout::NODE_WORDS);
        let box32_words = (spec.box32_size as usize / 4).min(layout::NODE_WORDS);
        let load_words = |writer: &mut Writer, words: std::ops::Range<usize>| -> Vec<u32> {
            words
                .map(|k| {
                    let address = if k == 0 {
                        resolved_address
                    } else {
                        self.bvh_u64(writer, OP_IADD, resolved_address, ku64(4 * k as u64))
                    };
                    self.bvh_phys_load(writer, address)
                })
                .collect()
        };
        let mut loaded = load_words(writer, 0..readable);
        let mut read_end = read_blk;
        if box32_words > readable {
            let (wide_blk, wide_merge) = (writer.id(), writer.id());
            let is_box32 = self.bvh_cmp(writer, OP_I_EQUAL, node_type, ku32(spec.box32_node_type));
            writer.op(OP_SELECTION_MERGE, &[wide_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_box32, wide_blk, wide_merge]);

            writer.op(OP_LABEL, &[wide_blk]);
            let wide = load_words(writer, readable..box32_words);
            writer.op(OP_BRANCH, &[wide_merge]);

            writer.op(OP_LABEL, &[wide_merge]);
            for value in wide {
                let merged = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, merged, ku32(0), read_blk, value, wide_blk],
                );
                loaded.push(merged);
            }
            read_end = wide_merge;
        }
        writer.op(OP_BRANCH, &[words_blk]);

        writer.op(OP_LABEL, &[words_blk]);
        let mut values = [ku32(0); layout::RECORD_DWORDS];
        for (k, &value) in loaded.iter().enumerate() {
            let merged = writer.id();
            writer.op(
                OP_PHI,
                &[u32_ty, merged, ku32(0), write_blk, value, read_end],
            );
            values[word::NODE + k] = merged;
        }

        let [type_ok, known, in_size, in_range] = guards;
        let valid = self.bvh_bool(writer, OP_LOGICAL_AND, type_ok, known);
        let valid = self.bvh_bool(writer, OP_LOGICAL_AND, valid, in_size);
        let valid = self.bvh_bool(writer, OP_LOGICAL_AND, valid, in_range);
        let hook = match ids.address_mode {
            BvhAddressMode::GuestVaHook => flag::ADDRESS_HOOK,
            BvhAddressMode::Direct => 0,
        };
        let mut flags = ku32(hook);
        for (condition, bit) in [
            (valid, flag::NODE_VALID),
            (read, flag::NODE_READ),
            (type_ok, flag::DESCRIPTOR_TYPE_OK),
            (known, flag::NODE_TYPE_KNOWN),
            (in_size, flag::IN_SIZE),
            (in_range, flag::IN_ADDRESS_RANGE),
        ] {
            let value = self.bvh_sel(writer, u32_ty, condition, ku32(bit), ku32(0));
            flags = self.bvh_u32(writer, OP_BITWISE_OR, flags, value);
        }

        values[word::GENERATION] = generation;
        values[word::SHADER_TAG] = ku32(ids.shader_tag);
        values[word::RAY] = ray;
        values[word::STEP] = step;
        values[word::SITE] = site;
        values[word::FLAGS] = flags;
        values[word::NODE_TYPE] = node_type;
        for (at, wide) in [
            (word::NODE_POINTER, node_pointer),
            (word::GUEST_ADDRESS, guest_address),
            (word::RESOLVED_ADDRESS, resolved_address),
        ] {
            let lo = writer.id();
            writer.op(OP_U_CONVERT, &[u32_ty, lo, wide]);
            let upper = self.bvh_u64(writer, OP_SHIFT_RIGHT_LOGICAL, wide, ku64(32));
            let hi = writer.id();
            writer.op(OP_U_CONVERT, &[u32_ty, hi, upper]);
            values[at] = lo;
            values[at + 1] = hi;
        }
        values[word::DESCRIPTOR..word::DESCRIPTOR + 4].copy_from_slice(&descriptor);
        values[word::EXTENT] = extent;
        values[word::ORIGIN..word::ORIGIN + 3].copy_from_slice(&origin);
        values[word::DIRECTION..word::DIRECTION + 3].copy_from_slice(&direction);
        values[word::INVERSE_DIRECTION..word::INVERSE_DIRECTION + 3].copy_from_slice(&inverse);
        for k in 0..4 {
            let value = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[u32_ty, value, result, k]);
            values[word::RESULT + k as usize] = value;
        }

        let mut checksum = ku32(layout::CHECKSUM_SEED);
        for &value in &values[1..] {
            let mixed = self.bvh_u32(writer, OP_BITWISE_XOR, checksum, value);
            checksum = self.bvh_u32(writer, OP_I_MUL, mixed, ku32(layout::CHECKSUM_PRIME));
        }
        values[word::CHECKSUM] = checksum;

        // The checksum goes last.
        for k in (1..layout::RECORD_DWORDS).chain([word::CHECKSUM]) {
            let address = if k == 0 {
                record_address
            } else {
                self.bvh_u64(writer, OP_IADD, record_address, ku64(4 * k as u64))
            };
            let pointer = writer.id();
            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
            writer.op(OP_STORE, &[pointer, values[k], MEMORY_ACCESS_ALIGNED, 4]);
        }
        writer.op(OP_BRANCH, &[done_blk]);

        writer.op(OP_LABEL, &[done_blk]);
        writer.op(OP_BRANCH, &[ret_blk]);

        writer.op(OP_LABEL, &[ret_blk]);
        writer.op(OP_RETURN, &[]);
        writer.op(OP_FUNCTION_END, &[]);
    }
}
