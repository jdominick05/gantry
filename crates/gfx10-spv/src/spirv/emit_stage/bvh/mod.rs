//! Lowering for `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`
//! (RFC 0017).
//!
//! Under the default [`BvhMode::Refuse`], both opcodes refuse by their exact
//! ISA name so existing callers and SPIR-V outputs stay unchanged. Under
//! explicit opt-in [`BvhMode::StubMiss`] and [`BvhMode::Software`], the emitter
//! runs the shared public RDNA 2 §8.2.10 static restriction checks, T#
//! descriptor checks (including `TYPE = 8` when constant), and sequential/NSA
//! address VGPR checks. [`BvhMode::StubMiss`] writes `0xFFFF_FFFF` into all
//! four destination VGPRs (EXEC-masked). [`BvhMode::Software`] fails closed
//! with `"bvh node spec"` when its [`BvhSpec`] is incomplete or unsupported,
//! and otherwise emits a single out-of-line `DontInline` SPIR-V helper per
//! module for `box16` / `box32` 4-child intersection, growth, sorting,
//! watertight triangle (`0..=3`) intersection in both return modes, and
//! `Size`-guarded `PhysicalStorageBuffer64` loads.

mod helper;
mod sample;
mod tri;

pub(super) use sample::{BvhSampleIds, bvh_sample_parameter_types, collect_bvh_sample_constants};

use super::*;

/// GLSL.std.450 opcodes used by the `NativeFloatPreserve` BVH lowering.
pub(super) const GLSL_F_MIN: u32 = 37;
pub(super) const GLSL_F_MAX: u32 = 40;
pub(super) const GLSL_UNPACK_HALF_2X16: u32 = 62;

/// Number of `NoContraction` float ops per child in the box half of the BVH
/// helper (3 axes × 2 bounds × (`OpFSub` + `OpFMul`) = 12).
pub(super) const BVH_BOX_NO_CONTRACTION: usize = 12;

/// Number of `NoContraction` float ops in the triangle half of the BVH helper
/// (2 shear muls + 9 translate subs + 15 shear ops + 9 edge ops + 2 denom adds
/// + 5 distance ops + 1 extent bound mul = 43).
pub(super) const BVH_TRI_NO_CONTRACTION: usize = 43;

/// Whether a box node can be read once as 16-byte-aligned 128-bit vectors
/// (`uvec4` child pointers at offset 0; `box32` six `vec4<f32>` at offsets
/// `16..112`; `box16` three `uvec4` at offsets `16..64`).
///
/// Requires `BvhAddressMode::Direct` (so `node_addr = (base_40 << 8) +
/// (gran_idx << granule_shift)` is statically a multiple of 16 whenever
/// `granule_shift >= 4`; `GuestVaHook` returns an opaque host address whose
/// alignment is not statically known) and the standard GFX10 contiguous node
/// offsets.
pub(super) fn box_uses_vec4_loads(spec: ResolvedBvhSpec, address_mode: BvhAddressMode) -> bool {
    address_mode == BvhAddressMode::Direct
        && spec.granule_shift >= 4
        && spec.box16_child_offsets == [0, 4, 8, 12]
        && spec.box16_bounds_offsets == [16, 28, 40, 52]
        && spec.box32_child_offsets == [0, 4, 8, 12]
        && spec.box32_bounds_offsets == [16, 40, 64, 88]
}

/// Whether a triangle node can be read once as four 16-byte-aligned 128-bit
/// `uvec4` vectors at offsets `0, 16, 32, 48`.
pub(super) fn tri_uses_vec4_loads(spec: ResolvedBvhSpec, address_mode: BvhAddressMode) -> bool {
    address_mode == BvhAddressMode::Direct
        && spec.granule_shift >= 4
        && spec.tri_vertex_offsets == [0, 12, 24, 36, 48]
        && spec.tri_id_offset == 60
}

/// Reserved `NoContraction` result IDs for the shared BVH helper.
///
/// `CheckedPortable` (and `NativeFloatPreserve` when 16-byte-aligned vector
/// loads are unavailable) uses `box_first` (12 IDs) inside the 4-child loop and
/// leaves `box_unrolled` as `None`. When `NativeFloatPreserve` reads a box node
/// once as 128-bit vectors and tests the 4 children unrolled, children `1..4`
/// use `box_unrolled` (36 IDs).
#[derive(Clone, Copy)]
pub(in crate::spirv::emit_stage) struct BvhNoContractionIds {
    pub(super) box_first: [u32; BVH_BOX_NO_CONTRACTION],
    pub(super) tri: [u32; BVH_TRI_NO_CONTRACTION],
    pub(super) box_unrolled: Option<[u32; BVH_BOX_NO_CONTRACTION * 3]>,
}

impl BvhNoContractionIds {
    pub(super) fn box_child(&self, child: usize) -> &[u32] {
        if child == 0 {
            &self.box_first
        } else {
            let extra = self
                .box_unrolled
                .as_ref()
                .expect("unrolled box NoContraction IDs");
            let start = (child - 1) * BVH_BOX_NO_CONTRACTION;
            &extra[start..start + BVH_BOX_NO_CONTRACTION]
        }
    }
}

/// Validated, concrete copy of a complete [`BvhSpec`] ready for codegen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedBvhSpec {
    pub(super) granule_shift: u8,
    pub(super) pointer_base_relative: bool,
    pub(super) type_mask: u32,
    pub(super) type_shift: u8,
    pub(super) box16_node_type: u32,
    pub(super) box32_node_type: u32,
    pub(super) tri_node_type: u32,
    pub(super) index_shift: u8,
    pub(super) empty_child: u32,
    pub(super) box16_size: u32,
    pub(super) box16_granules: u32,
    pub(super) box16_child_offsets: [u32; 4],
    pub(super) box16_bounds_offsets: [u32; 4],
    pub(super) box32_size: u32,
    pub(super) box32_granules: u32,
    pub(super) box32_child_offsets: [u32; 4],
    pub(super) box32_bounds_offsets: [u32; 4],
    pub(super) tri_size: u32,
    pub(super) tri_granules: u32,
    pub(super) tri_vertex_offsets: [u32; 5],
    pub(super) tri_id_offset: u32,
    pub(super) miss_pointer: u32,
    pub(super) grow_allowance_steps: u32,
    pub(super) invalid: [u32; 4],
}

impl ResolvedBvhSpec {
    /// Validate and unpack `spec`, returning `None` when any RFC 0017 §5.1
    /// cell is unset or outside the layout contracts supported by BV2/BV3.
    pub(super) fn from_spec(spec: BvhSpec) -> Option<Self> {
        let granule_bytes = spec.granule_bytes?;
        let pointer_base_relative = spec.pointer_base_relative?;
        let type_mask = spec.type_mask?;
        let type_shift = spec.type_shift?;
        let box16_node_type = spec.box16_node_type?;
        let box32_node_type = spec.box_node_type?;
        let tri_node_type = spec.tri_node_type?;
        let addr_shift = spec.addr_shift?;
        let index_shift = spec.index_shift?;
        let empty_child = spec.empty_child?;
        let box16_size = spec.box16_size?;
        let box16_child_offsets = spec.box16_child_offsets?;
        let box16_bounds_offsets = spec.box16_bounds_offsets?;
        let box32_size = spec.box_size?;
        let box32_child_offsets = spec.box_child_offsets?;
        let box32_bounds_offsets = spec.box_bounds_offsets?;
        let box_bounds_bits = spec.box_bounds_bits?;
        let tri_size = spec.tri_size?;
        let tri_v = spec.tri_vertex_offsets?;
        let tri_id_offset = spec.tri_id_offset?;
        let miss_pointer = spec.miss_pointer?;
        let tie_rule = spec.tie_rule?;
        let unsorted_order = spec.unsorted_order?;
        let grow_allowance_steps = spec.grow_allowance_steps?;
        let tri_formula = spec.tri_formula?;
        let invalid = spec.invalid?;

        if !granule_bytes.is_power_of_two() || granule_bytes < 4 {
            return None;
        }
        let granule_shift = granule_bytes.trailing_zeros() as u8;
        let tri_end_type = tri_node_type.checked_add(3)?;
        let tri_range = tri_node_type..=tri_end_type;
        if type_shift >= 32
            || index_shift >= 64
            || granule_shift < index_shift
            || granule_shift - index_shift != addr_shift
            || box16_node_type == box32_node_type
            || tri_range.contains(&box16_node_type)
            || tri_range.contains(&box32_node_type)
            || box_bounds_bits != 32
            || tie_rule != 0
            || unsorted_order != 0
            || tri_formula != 0
        {
            return None;
        }
        if box16_size == 0
            || box16_size % granule_bytes != 0
            || box32_size == 0
            || box32_size % granule_bytes != 0
            || tri_size == 0
            || tri_size % granule_bytes != 0
        {
            return None;
        }
        let offsets_ok = |offs: &[u32], width: u32, size: u32| {
            offs.iter()
                .all(|&o| o % 4 == 0 && o.checked_add(width).is_some_and(|end| end <= size))
        };
        let v3 = tri_v[2].checked_add(12)?;
        let v4 = v3.checked_add(12)?;
        let tri_vertex_offsets = [tri_v[0], tri_v[1], tri_v[2], v3, v4];
        if !offsets_ok(&box16_child_offsets, 4, box16_size)
            || !offsets_ok(&box16_bounds_offsets, 12, box16_size)
            || !offsets_ok(&box32_child_offsets, 4, box32_size)
            || !offsets_ok(&box32_bounds_offsets, 24, box32_size)
            || !offsets_ok(&tri_vertex_offsets, 12, tri_size)
            || tri_id_offset % 4 != 0
            || !tri_id_offset
                .checked_add(4)
                .is_some_and(|end| end <= tri_size)
        {
            return None;
        }
        Some(Self {
            granule_shift,
            pointer_base_relative,
            type_mask,
            type_shift,
            box16_node_type,
            box32_node_type,
            tri_node_type,
            index_shift,
            empty_child,
            box16_size,
            box16_granules: box16_size / granule_bytes,
            box16_child_offsets,
            box16_bounds_offsets,
            box32_size,
            box32_granules: box32_size / granule_bytes,
            box32_child_offsets,
            box32_bounds_offsets,
            tri_size,
            tri_granules: tri_size / granule_bytes,
            tri_vertex_offsets,
            tri_id_offset,
            miss_pointer,
            grow_allowance_steps,
            invalid,
        })
    }
}

/// Exact `OpName` exported for the opt-in `BvhAddressMode::GuestVaHook`
/// translation function `(guest_va: u64, byte_len: u32) -> u64`.
pub(super) const BVH_TRANSLATE_VA_NAME: &str = "gantry_bvh_translate_va";

/// Reserved SPIR-V IDs for the opt-in `DontInline` VA-translation hook
/// (`BvhAddressMode::GuestVaHook`).
#[derive(Clone, Copy)]
pub(super) struct BvhVaHookIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
}

/// Reserved SPIR-V IDs for the single per-module `DontInline` BVH helper.
#[derive(Clone, Copy)]
pub(super) struct BvhHelperIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) result_struct: u32,
    pub(super) no_contraction: BvhNoContractionIds,
    pub(super) va_hook: Option<BvhVaHookIds>,
    pub(super) telem_add_fn: Option<u32>,
    pub(super) samples: Option<BvhSampleIds>,
    pub(super) calls: Option<BvhCallIds>,
}

/// The private count of node tests that [`BvhCallLimit`] bounds.
#[derive(Clone, Copy)]
pub(super) struct BvhCallIds {
    pub(super) variable: u32,
    pub(super) limit: BvhCallLimit,
}

impl BvhCallIds {
    /// The node tests let through. The count goes one past it, so it stops
    /// short of the largest `u32`.
    pub(super) fn bound(self) -> u32 {
        self.limit.calls.get().min(u32::MAX - 1)
    }
}

/// Whether `program` contains any BVH node-test instruction.
pub(super) fn program_uses_bvh(program: &Program) -> bool {
    program.blocks.iter().any(|block| {
        block.insts.iter().any(|inst| {
            matches!(
                inst.name(),
                "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
            )
        })
    })
}

/// Why `program` cannot take the iteration bound. An invocation that the bound
/// ends returns at once, so a wave that waits for it would wait for ever.
pub(super) fn loop_bound_refusal(program: &Program) -> Option<&'static str> {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .find_map(|inst| {
            let name = inst.name();
            if name == "s_barrier" {
                Some("bvh loop bound with a barrier")
            } else if name.starts_with("ds_gws") || name.starts_with("ds_ordered") {
                Some("bvh loop bound with a wave ordering operation")
            } else {
                None
            }
        })
}

/// Which loops of `plan` hold a node test, for the iteration bound. Each of
/// them gets a split header, so the bound has a block of its own in the loop
/// body to sit in.
pub(super) fn bound_traversal_loops(program: &Program, plan: &mut crate::cfg::Plan) -> Vec<bool> {
    let holds_test: Vec<bool> = program
        .blocks
        .iter()
        .map(|block| {
            block.insts.iter().any(|inst| {
                matches!(
                    inst.name(),
                    "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
                )
            })
        })
        .collect();
    let bounded: Vec<bool> = plan
        .loops
        .iter()
        .map(|lp| {
            holds_test
                .iter()
                .enumerate()
                .any(|(block, &test)| test && lp.body[block])
        })
        .collect();
    for which in 0..plan.loops.len() {
        let header = plan.loops[which].header;
        if bounded[which] && plan.header_body[header].is_none() {
            plan.header_body[header] = Some(plan.label_count());
        }
    }
    bounded
}

/// The private count of iterations that the loop bound limits.
#[derive(Clone)]
pub(super) struct BvhLoopIds {
    pub(super) variable: u32,
    pub(super) limit: u32,
    /// By loop: whether it holds a node test.
    pub(super) bounded: Vec<bool>,
}

/// Push all `u32`, `f32`, and `u64` constants required by the software BVH
/// helper and A16/box16 half widening. Called only when software BVH emission
/// is active so non-BVH modules remain byte-identical.
pub(super) fn collect_bvh_constants(
    spec: ResolvedBvhSpec,
    float_mode: BvhFloatMode,
    u32_bits: &mut Vec<u32>,
    f32_bits: &mut Vec<u32>,
    u64_bits: &mut Vec<u64>,
) {
    u32_bits.extend(MIX_U32S);
    f32_bits.push(MIX_SUBNORMAL_SCALE);
    u32_bits.extend([
        0,
        1,
        2,
        3,
        4,
        6,
        8,
        23,
        24,
        28,
        31,
        97,
        127,
        128,
        252,
        253,
        380,
        381,
        0xFF,
        0x3FF,
        0x3F80_0000,
        0x7F80_0000,
        0x7FC0_0000,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFF80_0000,
        0xFFFF_FFFF,
        spec.type_mask,
        u32::from(spec.type_shift),
        spec.box16_node_type,
        spec.box32_node_type,
        spec.tri_node_type,
        spec.tri_id_offset,
        spec.empty_child,
        spec.miss_pointer,
        spec.grow_allowance_steps,
    ]);
    u32_bits.extend(spec.invalid);
    u32_bits.extend(spec.box16_child_offsets);
    u32_bits.extend(spec.box16_bounds_offsets);
    u32_bits.extend(spec.box32_child_offsets);
    u32_bits.extend(spec.box32_bounds_offsets);
    u32_bits.extend(spec.tri_vertex_offsets);

    u64_bits.extend([
        0,
        1,
        2,
        3,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
        52,
        56,
        60,
        u64::from(spec.index_shift),
        u64::from(spec.granule_shift),
        u64::from(spec.box16_granules - 1),
        u64::from(spec.box32_granules - 1),
        u64::from(spec.tri_granules - 1),
        u64::from(spec.box16_size),
        u64::from(spec.box32_size),
        u64::from(spec.tri_size),
        u64::from(spec.tri_id_offset),
        1u64 << 48,
    ]);

    if float_mode == BvhFloatMode::NativeFloatPreserve {
        u32_bits.extend([0x0080_0000, 0x3000_0000, 0x7F00_0000]);
        f32_bits.extend([0x0000_0000, 0x7F80_0000]);
        u64_bits.extend([64, 80, 96]);
    }
}

impl StageEmit<'_> {
    pub(super) fn image_bvh_intersect(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        wide: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        match self.bvh_mode {
            BvhMode::Refuse => {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            BvhMode::StubMiss | BvhMode::Software(_) => {}
        }
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim,
            unorm,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };

        if *dmask != 0xF {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh dmask",
            });
        }
        if *d16 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh d16",
            });
        }
        if !*r128 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh r128",
            });
        }
        if !*unorm {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh unorm",
            });
        }
        if *dim != 0 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh dim",
            });
        }
        if *tfe || *lwe {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh tfe lwe",
            });
        }

        let Operand::Scalar {
            code: rsrc_base,
            dwords: 4,
        } = *rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor",
            });
        };
        if self.masked_bvh_refused(inst, rsrc_base) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh masked descriptor",
            });
        }

        let mut const_words = [0u32; 4];
        let mut all_const = true;
        let mut tsharp_values = [Value(0); 4];
        for i in 0..4u8 {
            let code = rsrc_base.checked_add(i).ok_or(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor",
            })?;
            let value = self.check_bvh_sgpr(defined, inst, code, offset)?;
            tsharp_values[usize::from(i)] = value;
            if let Some(&bits) = self.const_u32.get(&value) {
                const_words[usize::from(i)] = bits;
            } else {
                all_const = false;
            }
        }
        if all_const && (const_words[3] >> 28) != 8 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor type",
            });
        }

        let expected_addr_dwords = match (wide, *a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let addr_regs = flatten_bvh_addr(addr, expected_addr_dwords, offset)?;
        let mut addr_values = Vec::with_capacity(addr_regs.len());
        for reg in addr_regs {
            let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
                offset,
                what: "image address",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image address is not defined",
                });
            }
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            let _ = self.slot(value, offset)?;
            addr_values.push(value);
        }

        let Operand::Vector {
            reg: vdst,
            dwords: 4,
        } = *data
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            });
        };
        if inst.writes.len() != 4 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            });
        }

        let mut dst_values = [None; 4];
        for (i, slot) in dst_values.iter_mut().enumerate() {
            let dst_reg = Reg::V(vdst.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            })?);
            let Some(&(_, value)) = inst.writes.iter().find(|&&(reg, _)| reg == dst_reg) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "bvh destination",
                });
            };
            *slot = Some(value);
        }

        if let BvhMode::Software(spec) = self.bvh_mode {
            let Some(_resolved) = ResolvedBvhSpec::from_spec(spec) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "bvh node spec",
                });
            };
            let Some(helper) = self.bvh_helper else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "bvh node spec",
                });
            };
            return self.call_bvh_helper(
                writer,
                defined,
                inst,
                helper,
                wide,
                *a16,
                &addr_values,
                tsharp_values,
                dst_values.map(|v| v.expect("validated dst")),
            );
        }

        let miss = self.constant(Ty::U32, u32::MAX, offset)?;
        for value in dst_values.into_iter().flatten() {
            let ty = self.ty(value);
            let dst = self.slot(value, offset)?;
            let typed_miss = self.coerce(writer, miss, Ty::U32, ty);
            if !self.uses_exec {
                self.put(writer, dst, typed_miss, ty, ty);
            }
            self.finish_vector(writer, defined, inst, value, typed_miss, ty)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn call_bvh_helper(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        helper: BvhHelperIds,
        wide: bool,
        a16: bool,
        addr_values: &[Value],
        tsharp_values: [Value; 4],
        dst_values: [Value; 4],
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let read_u32 = |writer: &mut Writer, v: Value| -> Result<u32, ShaderError> {
            Ok(self.coerce(writer, self.slot(v, offset)?, self.ty(v), Ty::U32))
        };

        let mut a = Vec::with_capacity(addr_values.len());
        for &v in addr_values {
            a.push(read_u32(writer, v)?);
        }
        let mut t = [0u32; 4];
        for i in 0..4 {
            t[i] = read_u32(writer, tsharp_values[i])?;
        }

        let ptr64 = if wide {
            let lo64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, lo64, a[0]]);
            let hi64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, hi64, a[1]]);
            let hi_shifted = writer.id();
            writer.op(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.u64_type, hi_shifted, hi64, self.u64_constants[&32]],
            );
            let full = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u64_type, full, lo64, hi_shifted]);
            full
        } else {
            let p = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, p, a[0]]);
            p
        };

        let base = usize::from(wide);
        let extent = a[base + 1];
        let orig = [a[base + 2], a[base + 3], a[base + 4]];
        let (dir, inv) = if a16 {
            let w0 = a[base + 5];
            let w1 = a[base + 6];
            let w2 = a[base + 7];
            // Step 1: in NativeFloatPreserve without ray-sample recording,
            // UnpackHalf2x16 matches half_to_f32 on every finite normal,
            // f16 subnormal (exact normal f32 >= 2^-24), +/-0.0, and +/-Inf;
            // any f16 NaN payload is rejected by ray_bad / t12_bad (or unread
            // for non-dominant inv) and can never reach an output. When ray
            // sample recording is active, dir/inv words are written verbatim
            // into the sample buffer and checksummed, so keep half_to_f32 so
            // NaN payloads stay canonical.
            if self.bvh_float_mode == BvhFloatMode::NativeFloatPreserve && helper.samples.is_none()
            {
                let v2f = self.v2float_type.expect("v2float for BVH UnpackHalf2x16");
                let unpack_pair = |writer: &mut Writer, word: u32| -> (u32, u32) {
                    let pair = writer.id();
                    writer.op(
                        OP_EXT_INST,
                        &[v2f, pair, self.glsl, GLSL_UNPACK_HALF_2X16, word],
                    );
                    let f0 = writer.id();
                    writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, f0, pair, 0]);
                    let f1 = writer.id();
                    writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, f1, pair, 1]);
                    let b0 = writer.id();
                    writer.op(OP_BITCAST, &[self.u32_type, b0, f0]);
                    let b1 = writer.id();
                    writer.op(OP_BITCAST, &[self.u32_type, b1, f1]);
                    (b0, b1)
                };
                let (d0, d1) = unpack_pair(writer, w0);
                let (d2, i0) = unpack_pair(writer, w1);
                let (i1, i2) = unpack_pair(writer, w2);
                ([d0, d1, d2], [i0, i1, i2])
            } else {
                let half_u32 =
                    |writer: &mut Writer, word: u32, high: bool| -> Result<u32, ShaderError> {
                        let f = self.half_to_f32(writer, word, high, offset)?;
                        let bits = writer.id();
                        writer.op(OP_BITCAST, &[self.u32_type, bits, f]);
                        Ok(bits)
                    };
                (
                    [
                        half_u32(writer, w0, false)?,
                        half_u32(writer, w0, true)?,
                        half_u32(writer, w1, false)?,
                    ],
                    [
                        half_u32(writer, w1, true)?,
                        half_u32(writer, w2, false)?,
                        half_u32(writer, w2, true)?,
                    ],
                )
            }
        } else {
            (
                [a[base + 5], a[base + 6], a[base + 7]],
                [a[base + 8], a[base + 9], a[base + 10]],
            )
        };

        let active = self
            .memory_guard(writer, defined, inst)?
            .unwrap_or(self.true_id);
        let call_res = writer.id();
        if let Some((lo_member, hi_member)) = self.bvh_telemetry_members
            && helper.telem_add_fn.is_some()
        {
            let lo_ptr = writer.id();
            writer.op(
                OP_ACCESS_CHAIN,
                &[
                    self.push_member_pointer,
                    lo_ptr,
                    self.push,
                    self.index_constants[lo_member],
                ],
            );
            let lo = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, lo, lo_ptr]);
            let hi_ptr = writer.id();
            writer.op(
                OP_ACCESS_CHAIN,
                &[
                    self.push_member_pointer,
                    hi_ptr,
                    self.push,
                    self.index_constants[hi_member],
                ],
            );
            let hi = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, hi, hi_ptr]);
            let lo64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, lo64, lo]);
            let hi64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, hi64, hi]);
            let hi_shifted = writer.id();
            writer.op(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.u64_type, hi_shifted, hi64, self.u64_constants[&32]],
            );
            let telem_bda = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u64_type, telem_bda, lo64, hi_shifted]);
            let mut operands = vec![
                helper.result_struct,
                call_res,
                helper.function,
                ptr64,
                extent,
                orig[0],
                orig[1],
                orig[2],
                dir[0],
                dir[1],
                dir[2],
                inv[0],
                inv[1],
                inv[2],
                t[0],
                t[1],
                t[2],
                t[3],
                active,
                telem_bda,
            ];
            if helper.samples.is_some() {
                operands.push(self.constant(Ty::U32, offset as u32, offset)?);
            }
            writer.op(OP_FUNCTION_CALL, &operands);
        } else {
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    helper.result_struct,
                    call_res,
                    helper.function,
                    ptr64,
                    extent,
                    orig[0],
                    orig[1],
                    orig[2],
                    dir[0],
                    dir[1],
                    dir[2],
                    inv[0],
                    inv[1],
                    inv[2],
                    t[0],
                    t[1],
                    t[2],
                    t[3],
                    active,
                ],
            );
        }

        for (i, value) in dst_values.into_iter().enumerate() {
            let ty = self.ty(value);
            let dst = self.slot(value, offset)?;
            let word = writer.id();
            writer.op(
                OP_COMPOSITE_EXTRACT,
                &[self.u32_type, word, call_res, i as u32],
            );
            let typed = self.coerce(writer, word, Ty::U32, ty);
            if !self.uses_exec {
                self.put(writer, dst, typed, ty, ty);
            }
            self.finish_vector(writer, defined, inst, value, typed, ty)?;
        }
        Ok(())
    }

    fn masked_bvh_refused(&self, inst: &Inst, rsrc_base: u8) -> bool {
        if !self.uses_exec || !memory_guard_needed(self.program, inst) {
            return false;
        }
        (0..4u8).any(|i| {
            rsrc_base
                .checked_add(i)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_none_or(|value| self.lane_varying.contains(&value))
        })
    }

    fn check_bvh_sgpr(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        offset: usize,
    ) -> Result<Value, ShaderError> {
        let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "bvh descriptor",
        })?;
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor is not defined",
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let _ = self.slot(value, offset)?;
        Ok(value)
    }
}

fn flatten_bvh_addr(
    addr: &[Operand],
    expected_dwords: u8,
    offset: usize,
) -> Result<Vec<u8>, ShaderError> {
    let bad = || ShaderError::Unsupported {
        offset,
        what: "image address",
    };
    let mut regs = Vec::with_capacity(usize::from(expected_dwords));
    for op in addr {
        let Operand::Vector { reg, dwords } = *op else {
            return Err(bad());
        };
        if dwords == 0 {
            return Err(bad());
        }
        for i in 0..dwords {
            regs.push(reg.checked_add(i).ok_or_else(bad)?);
        }
    }
    if regs.len() != usize::from(expected_dwords) {
        return Err(bad());
    }
    Ok(regs)
}
