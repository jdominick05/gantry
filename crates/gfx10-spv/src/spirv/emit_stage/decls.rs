use super::*;

pub(super) struct StageDecls {
    pub(super) header: HeaderIds,
    pub(super) slots: HashMap<Value, u32>,
    pub(super) decorated_slot_ids: BTreeSet<u32>,
    pub(super) mesh: Option<MeshEmit>,
    pub(super) const_offsets: BTreeMap<(usize, usize), [i32; 3]>,
    pub(super) legacy_mads: BTreeMap<(usize, usize), (Option<u32>, u32)>,
    pub(super) legacy_mul_product: Option<u32>,
    pub(super) legacy_products: BTreeMap<(usize, usize), u32>,
    pub(super) samplers: Option<u32>,
    pub(super) void: u32,
    pub(super) u32_type: u32,
    pub(super) u64_type: u32,
    pub(super) f32_type: u32,
    pub(super) f64_type: Option<u32>,
    pub(super) bool_type: u32,
    pub(super) vec3_type: u32,
    pub(super) uvec4_type: Option<u32>,
    pub(super) uvec2_type: Option<u32>,
    pub(super) texel_type: Option<u32>,
    pub(super) v2float_type: Option<u32>,
    pub(super) v3float_type: Option<u32>,
    pub(super) i32_type: Option<u32>,
    pub(super) ivec4_type: Option<u32>,
    pub(super) image_ids: [Option<ImageIds>; ImageShape::COUNT],
    pub(super) uint_image_ids: [Option<ImageIds>; ImageShape::COUNT],
    pub(super) sint_image_ids: [Option<ImageIds>; ImageShape::COUNT],
    pub(super) sampler_ids: Option<SamplerIds>,
    pub(super) storage_ids: [Option<StorageImageIds>; ImageShape::COUNT],
    pub(super) uint_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT],
    pub(super) uint_unknown_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT],
    pub(super) sint_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT],
    pub(super) atomic_image_ids: [Option<AtomicStorageImageIds>; ImageShape::COUNT],
    pub(super) atomic_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    pub(super) atomic64_image_ids: [Option<AtomicStorageImageIds>; ImageShape::COUNT],
    pub(super) atomic64_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    pub(super) cube_resinfo_helper: Option<CubeResinfoHelperIds>,
    pub(super) noncube_resinfo_helpers: [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT],
    pub(super) load_helpers: [Option<LoadHelperIds>; ImageShape::COUNT],
    pub(super) load_mip_helpers: [Option<LoadMipHelperIds>; ImageShape::COUNT],
    pub(super) image_sample_sites: BTreeMap<(usize, usize), SampleHelperKey>,
    pub(super) image_samples: BTreeMap<SampleHelperKey, SampleIds>,
    pub(super) cube_sample_sites: BTreeMap<(usize, usize), CubeSampleHelperKey>,
    pub(super) cube_samples: BTreeMap<CubeSampleHelperKey, CubeSampleIds>,
    pub(super) shift32: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) index_constants: Vec<u32>,
    pub(super) u32_constants: HashMap<u32, u32>,
    pub(super) f32_constants: HashMap<u32, u32>,
    pub(super) f64_constants: HashMap<u64, u32>,
    pub(super) u64_constants: HashMap<u64, u32>,
    pub(super) i32_constants: HashMap<i32, u32>,
    pub(super) ivec2_constants: HashMap<[i32; 2], u32>,
    pub(super) ivec3_constants: HashMap<[i32; 3], u32>,
    pub(super) zero: u32,
    pub(super) one: u32,
    pub(super) uvec2_zero: Option<u32>,
    pub(super) uvec3_zero: Option<u32>,
    pub(super) uvec4_zero: Option<u32>,
    pub(super) push_member_pointer: u32,
    pub(super) push_uvec2_pointer: Option<u32>,
    pub(super) push_uvec4_pointer: Option<u32>,
    pub(super) table_addr_parts: BTreeMap<usize, (u32, u32)>,
    pub(super) heap_parts: BTreeMap<usize, (u32, u32, u32)>,
    pub(super) value_pointer: u32,
    pub(super) bvh_uvec4_pointer: Option<u32>,
    pub(super) bvh_v4float_pointer: Option<u32>,
    pub(super) lds: Option<LdsIds>,
    pub(super) scratch_var: Option<u32>,
    pub(super) scratch_array_ptr: Option<u32>,
    pub(super) movrel_var: Option<u32>,
    pub(super) movrel_array_ptr: Option<u32>,
    pub(super) movrel_elem_ptr: Option<u32>,
    pub(super) format_table: Option<u32>,
    pub(super) format_table_elem_ptr: Option<u32>,
    pub(super) rodata_load_fn: Option<u32>,
    pub(super) function_type: u32,
    pub(super) lds_load: Option<u32>,
    pub(super) lds_store: Option<u32>,
    pub(super) lds_atomic_fns: BTreeMap<LdsAtomic, (u32, u32)>,
    pub(super) phys_atomic_fns: BTreeMap<PhysAtomicSpec, (u32, u32)>,
    pub(super) typed_fns: Option<TypedFns>,
    /// The runtime-format load helpers: for up to four components, and for one.
    pub(super) rt_load_fns: [Option<u32>; 2],
    pub(super) rt_atomic_load_fns: [Option<u32>; 2],
    pub(super) rt_load_d16_half_fn: Option<u32>,
    pub(super) unaligned_wide_store_fn: Option<u32>,
    pub(super) scratch_load_fn: Option<u32>,
    pub(super) scratch_store_fn: Option<u32>,
    pub(super) buffer_load_fn: Option<u32>,
    pub(super) buffer_atomic_load_fn: Option<u32>,
    pub(super) smem_load_x4_fn: Option<u32>,
    pub(super) mubuf_byte_off_fn: Option<u32>,
    pub(super) mubuf_bounds_fn: Option<u32>,
    pub(super) heap_load_dword_fn: Option<u32>,
    pub(super) heap_atomic_load_dword_fn: Option<u32>,
    pub(super) guarded_load_fn: Option<u32>,
    pub(super) guarded_load_x_fns: [Option<u32>; 3],
    pub(super) guarded_atomic_load_fn: Option<u32>,
    pub(super) guarded_atomic_load_x_fns: [Option<u32>; 3],
    pub(super) global_atomic_load_fn: Option<u32>,
    pub(super) global_atomic_load_x_fns: [Option<u32>; 3],
    pub(super) guarded_store_fn: Option<u32>,
    pub(super) guarded_store_x_fns: [Option<u32>; 3],
    pub(super) flush_denormal_fn: Option<u32>,
    pub(super) legacy_mul_fn: Option<u32>,
    pub(super) transcendental_fns: [Option<u32>; 3],
    pub(super) rfl_helpers: wave::ReadfirstlaneHelpers,
    pub(super) bvh_helper: Option<bvh::BvhHelperIds>,
    pub(super) bvh_loop: Option<bvh::BvhLoopIds>,
    pub(super) loop_limit: Option<loop_limit::LoopLimitIds>,
    pub(super) ladder_undefs: Option<(u32, u32, u32)>,
    pub(super) merge_undefs: Option<(u32, u32, u32)>,
    pub(super) labels: Vec<u32>,
    pub(super) casts: HashMap<(usize, usize, Value), u32>,
    pub(super) entry_args: HashMap<Value, u32>,
    pub(super) entry_undefs: Vec<(u32, Ty)>,
    pub(super) helpers: HelperTypes,
}

pub(super) fn emit_declarations(
    writer: &mut Writer,
    program: &Program,
    setup: &PreparedStage,
    header: ReservedHeader,
) -> StageDecls {
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_STRUCT: u32 = 30;
    const ADDRESSING_PHYSICAL_STORAGE: u32 = 5349;
    const STORAGE_PUSH_CONSTANT: u32 = 9;
    const STORAGE_INPUT: u32 = 1;

    let &PreparedStage {
        stage,
        dpp_ballot,
        lds_dwords,
        ref plan,
        uses_exec,
        efem_entry_exec,
        keeps_old,
        ref int_mask,
        ref live,
        ref graphics,
        wave_decision,
        uses_runtime_format,
        uses_f64,
        ref u32_bits,
        ref f32_bits,
        ref f64_bits,
        ref u64_bits,
        ref root_views,
        ref thread_ids,
        ref group_ids,
        ref sgprs,
        ref static_sampler_groups,
        ref static_sampler_sites,
        ref push_members,
        ref root_ptrs,
        ref pc_rel,
        bvh_telemetry_members,
        bvh_ray_samples,
        bvh_call_limit,
        ref bvh_loop_limit,
        ref loop_limit,
        bvh_address_mode,
        bvh_float_mode,
        bvh_spec,
        hw_ftz32,
        scratch_dwords,
        movrel_vgprs,
        ref values,
        ref scratch_undef_sgprs,
        ref types,
        ..
    } = setup;
    let ReservedHeader {
        slots,
        decorated_slot_ids,
        mesh,
        uses_typed_image,
        uses_image_load,
        uses_load_mip,
        uses_noncube_resinfo,
        uses_sample,
        image_sample_sites,
        image_samples,
        uses_storage,
        cube_sample_sites,
        cube_samples,
        uses_image_query,
        uses_v2float_grad,
        uses_gather,
        const_offsets,
        i32_set,
        ivec2_set,
        ivec3_set,
        cube_resinfo_helper,
        noncube_resinfo_helpers,
        load_helpers,
        load_mip_helpers,
        images_vars,
        uint_images_vars,
        sint_images_vars,
        samplers,
        storage_vars,
        uint_unknown_storage_vars,
        sint_storage_vars,
        storage_helpers,
        uint_storage_helpers,
        uint_unknown_storage_helpers,
        sint_storage_helpers,
        atomic_vars,
        atomic_fns,
        atomic64_vars,
        atomic64_fns,
        legacy_mads,
        legacy_mul_product,
        legacy_products,
        bvh_no_contraction,
        bvh_va_hook_fn,
        bvh_sample_state_var,
        bvh_calls_var,
        bvh_loop_var,
        ids,
        ..
    } = header;
    let HeaderIds {
        main,
        push,
        local_invocation,
        workgroup_id,
        subgroup_lane,
        helper_invocation,
        lds_variable,
        format_table,
        rodata_var,
        glsl,
        push_type,
    } = ids;

    let void = writer.id();
    writer.op(19, &[void]);
    let u32_type = writer.id();
    writer.op(OP_TYPE_INT, &[u32_type, 32, 0]);
    let u64_type = writer.id();
    writer.op(OP_TYPE_INT, &[u64_type, 64, 0]);
    let f32_type = writer.id();
    writer.op(OP_TYPE_FLOAT, &[f32_type, 32]);
    let f64_type = uses_f64.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_FLOAT, &[id, 64]);
        id
    });
    let bool_type = writer.id();
    writer.op(OP_TYPE_BOOL, &[bool_type]);
    let vec3_type = writer.id();
    writer.op(OP_TYPE_VECTOR, &[vec3_type, u32_type, 3]);
    let has_uvec2_member = push_members
        .iter()
        .any(|(_, member)| *member == RootMember::UVec2);
    let has_uvec4_member = push_members
        .iter()
        .any(|(_, member)| *member == RootMember::UVec4);
    // RFC 0006: a module with a wave decision declares the ballot's uvec4;
    // S7c's `fi = 0` DPP does the same; RFC 0008 root descriptors use `uvec4`;
    // `image_get_resinfo` cube helper returns `uvec4`.
    let is_noncompare_sample_op = |op: MimgOp| {
        !matches!(op, MimgOp::GetLod)
            && !matches!(op, MimgOp::Sample(m) | MimgOp::Gather4(m) if m.compare)
    };
    let has_noncompare_sample = image_samples.keys().any(|k| is_noncompare_sample_op(k.op))
        || cube_samples.keys().any(|k| is_noncompare_sample_op(k.op));
    let need_smem_load_x4 = program.blocks.iter().enumerate().any(|(bi, block)| {
        block.insts.iter().enumerate().any(|(ii, inst)| {
            inst.name() == "s_load_dwordx4"
                && !setup.wait_loads.contains(&(bi, ii))
                && matches!(
                    &inst.fields,
                    Fields::Smem {
                        base: Operand::Scalar { code: base, .. },
                        ..
                    } if base.checked_add(1).is_some()
                        && !matches!(
                            inst.read(Reg::S(*base)).and_then(|v| root_ptrs.get(&v)),
                            Some(PtrClass::Heap(_))
                        )
                        && !pc_rel.is_pc_smem_base(inst, *base)
                )
                && inst.writes.len() == 4
                && matches!(
                    inst.writes.first().map(|(reg, _)| *reg),
                    Some(Reg::S(dest)) if u32::from(dest) % 4 == 0
                )
        })
    });
    let mut need_guarded_load_x = [false; 3];
    let mut need_guarded_atomic_load_x = [false; 3];
    let mut need_global_atomic_load_x = [false; 3];
    let mut need_guarded_store_x = [false; 3];
    let mut need_legacy_mul = false;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let wait_load = setup.wait_loads.contains(&(bi, ii));
            need_legacy_mul |= alu::uses_legacy_mul(name)
                && (!hw_ftz32 || alu::known_operands(inst) == alu::KnownOperands::Nothing);
            if let Some(op) = mubuf_op(inst)
                && typed_access(inst).is_none()
                && !matches!(
                    &inst.fields,
                    Fields::Buffer {
                        rsrc: Operand::Scalar { code, .. },
                        ..
                    } if pc_rel.is_pc_smem_base(inst, *code)
                )
            {
                match op {
                    MubufOp::LoadDwords(d @ 2..=4) => {
                        let idx = (d - 2) as usize;
                        if wait_load {
                            need_guarded_atomic_load_x[idx] = true;
                        } else {
                            need_guarded_load_x[idx] = true;
                        }
                    }
                    MubufOp::StoreDwords(d @ 2..=4) => {
                        need_guarded_store_x[(d - 2) as usize] = true;
                    }
                    _ => {}
                }
            }
            if let Some(op) = parse_global(name)
                && !matches!(
                    &inst.fields,
                    Fields::Flat {
                        saddr: Some(Operand::Scalar { code: saddr, .. }),
                        addr,
                        ..
                    } if pc_rel.is_pc_global_addr(inst, *saddr, addr.as_ref())
                )
            {
                let guard = (uses_exec && memory_guard_needed(program, inst)) || efem_entry_exec;
                match op {
                    GlobalOp::LoadDwords(d @ 2..=4) => {
                        let idx = (d - 2) as usize;
                        if wait_load {
                            need_global_atomic_load_x[idx] = true;
                        } else if guard || super::memory::base_only(inst) {
                            need_guarded_load_x[idx] = true;
                        }
                    }
                    GlobalOp::StoreDwords(d @ 2..=4)
                        if guard || super::memory::base_only(inst) =>
                    {
                        need_guarded_store_x[(d - 2) as usize] = true;
                    }
                    _ => {}
                }
            }
        }
    }
    let need_vec_load_x2 = need_guarded_load_x[0]
        || need_guarded_atomic_load_x[0]
        || need_global_atomic_load_x[0];
    let need_vec_load_x3 = need_guarded_load_x[1]
        || need_guarded_atomic_load_x[1]
        || need_global_atomic_load_x[1];
    let need_vec_load_x4 = need_guarded_load_x[2]
        || need_guarded_atomic_load_x[2]
        || need_global_atomic_load_x[2];
    let bvh_native = bvh_spec.is_some() && bvh_float_mode == BvhFloatMode::NativeFloatPreserve;
    let bvh_native_box_vec4 =
        bvh_native && bvh_spec.is_some_and(|spec| bvh::box_uses_vec4_loads(spec, bvh_address_mode));
    let bvh_native_tri_vec4 =
        bvh_native && bvh_spec.is_some_and(|spec| bvh::tri_uses_vec4_loads(spec, bvh_address_mode));
    let bvh_native_vec4 = bvh_native_box_vec4 || bvh_native_tri_vec4;
    let uvec4_type = (wave_decision
        || int_mask.ballot
        || dpp_ballot
        || has_uvec4_member
        || cube_resinfo_helper.is_some()
        || uses_noncube_resinfo.iter().any(|&on| on)
        || uses_image_load.iter().any(|&on| on)
        || uses_load_mip.iter().any(|&on| on)
        || has_noncompare_sample
        || uses_storage.iter().any(|&on| on)
        || uses_runtime_format
        || graphics.uses_uvec4_output
        || bvh_native_vec4
        || need_smem_load_x4
        || need_vec_load_x4)
        .then(|| {
            let id = writer.id();
            writer.op(OP_TYPE_VECTOR, &[id, u32_type, 4]);
            id
        });
    let needs_uvec2_images = [ImageShape::D1Array, ImageShape::D2, ImageShape::Cube]
        .into_iter()
        .any(|s| {
            images_vars[s.index()].is_some()
                || storage_vars[s.index()].is_some()
                || atomic_vars[s.index()].is_some()
                || atomic64_vars[s.index()].is_some()
        });
    let uvec2_type =
        (needs_uvec2_images || has_uvec2_member || uses_f64 || need_vec_load_x2).then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, u32_type, 2]);
        id
    });
    let texel_type = (images_vars.iter().any(Option::is_some)
        || storage_vars.iter().any(Option::is_some)
        || mesh.is_some()
        || graphics.vars.values().any(|v| matches!(v.kind, 2 | 3 | 6))
        || bvh_native_box_vec4)
        .then(|| {
            let id = writer.id();
            writer.op(OP_TYPE_VECTOR, &[id, f32_type, 4]);
            id
        });
    let needs_v2float = uses_sample[ImageShape::D1Array.index()]
        || uses_sample[ImageShape::D2.index()]
        || uses_v2float_grad
        || !cube_sample_sites.is_empty()
        || uses_image_query
        || graphics.uses_unpack_half
        || bvh_native;
    let v2float_type = needs_v2float.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, f32_type, 2]);
        id
    });
    let needs_v3float = uses_sample[ImageShape::D2Array.index()]
        || uses_sample[ImageShape::D3.index()]
        || uses_sample[ImageShape::Cube.index()]
        || uses_sample[ImageShape::CubeArray.index()]
        || !graphics.bary_loads.is_empty();
    let v3float_type = needs_v3float.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, f32_type, 3]);
        id
    });
    let has_typed_images = uses_typed_image.iter().any(|&on| on);
    let has_storage = uses_storage.iter().any(|&on| on);
    let needs_i32 = uses_gather
        || !i32_set.is_empty()
        || has_typed_images
        || has_storage
        || graphics.uses_i32_output;
    let i32_type = needs_i32.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_INT, &[id, 32, 1]);
        id
    });
    let needs_ivec4 = uses_image_load.iter().any(|&on| on)
        || uses_load_mip.iter().any(|&on| on)
        || has_noncompare_sample
        || has_storage
        || graphics.uses_ivec4_output;
    let ivec4_type = needs_ivec4.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, i32_type.expect("i32"), 4]);
        id
    });
    let ivec2_type = (!ivec2_set.is_empty()).then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, i32_type.expect("i32"), 2]);
        id
    });
    let ivec3_type = (!ivec3_set.is_empty()).then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_VECTOR, &[id, i32_type.expect("i32"), 3]);
        id
    });
    // RFC 0005 section 4.3's fixed types. Each sampled-image variable holds a
    // UniformConstant runtime array of `%float/%uint/%int <dim> 0 <arrayed> 0 1 Unknown`
    // aliased on set 0 binding 0.
    let declare_sampled_image = |writer: &mut Writer,
                                 var_opt: Option<u32>,
                                 scalar_ty: u32,
                                 shape: ImageShape|
     -> Option<ImageIds> {
        let variable = var_opt?;
        let (dim, arrayed) = shape.spirv_dim_arrayed();
        let image = writer.id();
        writer.op(OP_TYPE_IMAGE, &[image, scalar_ty, dim, 0, arrayed, 0, 1, 0]);
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, image]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_UNIFORM_CONSTANT, image]);
        Some(ImageIds {
            variable,
            image,
            element,
            array_pointer,
        })
    };
    let image_ids: [Option<ImageIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        declare_sampled_image(writer, images_vars[i], f32_type, ImageShape::ALL[i])
    });
    let uint_image_ids: [Option<ImageIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        declare_sampled_image(writer, uint_images_vars[i], u32_type, ImageShape::ALL[i])
    });
    let sint_image_ids: [Option<ImageIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        uint_images_vars[i]?;
        declare_sampled_image(
            writer,
            sint_images_vars[i],
            i32_type.expect("i32 for typed image"),
            ImageShape::ALL[i],
        )
    });
    // RFC 0005 section 4.3's sampler half: `OpTypeSampler` in a
    // `UniformConstant` runtime array, `OpTypeSampledImage` per sampled
    // dimension, and the scalar/`v2float`/`v3float`/`v4float` normalized coordinates.
    let sampler_ids = samplers.map(|variable| {
        let sampler = writer.id();
        writer.op(OP_TYPE_SAMPLER, &[sampler]);
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, sampler]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[element, STORAGE_UNIFORM_CONSTANT, sampler],
        );
        let sampled = std::array::from_fn(|i| {
            if !uses_sample[i] {
                return None;
            }
            let image = image_ids[i]
                .expect("sampled dimension needs image array")
                .image;
            let sampled_ty = writer.id();
            writer.op(OP_TYPE_SAMPLED_IMAGE, &[sampled_ty, image]);
            let coord_ty = match ImageShape::ALL[i].components() {
                1 => f32_type,
                2 => v2float_type.expect("v2float for 2-component sample"),
                3 => v3float_type.expect("v3float for 3-component sample"),
                _ => texel_type.expect("v4float for 4-component sample"),
            };
            Some((sampled_ty, coord_ty))
        });
        let uint_sampled = std::array::from_fn(|i| {
            if !uses_sample[i] {
                return None;
            }
            let image = uint_image_ids[i]
                .expect("sampled dimension needs uint image array")
                .image;
            let sampled_ty = writer.id();
            writer.op(OP_TYPE_SAMPLED_IMAGE, &[sampled_ty, image]);
            Some(sampled_ty)
        });
        let sint_sampled = std::array::from_fn(|i| {
            if !uses_sample[i] {
                return None;
            }
            let image = sint_image_ids[i]
                .expect("sampled dimension needs sint image array")
                .image;
            let sampled_ty = writer.id();
            writer.op(OP_TYPE_SAMPLED_IMAGE, &[sampled_ty, image]);
            Some(sampled_ty)
        });
        SamplerIds {
            variable,
            sampler,
            element,
            array_pointer,
            sampled,
            uint_sampled,
            sint_sampled,
        }
    });
    let storage_coord_type = |shape: ImageShape| -> Option<u32> {
        storage_coord_type(shape, u32_type, uvec2_type, vec3_type)
    };
    let mut declare_storage = |shape: ImageShape| -> Option<StorageImageIds> {
        let i = shape.index();
        let variable = storage_vars[i]?;
        let coord_type = storage_coord_type(shape)?;
        let (dim, arrayed) = shape.spirv_dim_arrayed();
        let texel = texel_type.expect("vec4 for storage image");
        let image = writer.id();
        writer.op(OP_TYPE_IMAGE, &[image, f32_type, dim, 0, arrayed, 0, 2, 0]);
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, image]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_UNIFORM_CONSTANT, image]);
        let store = storage_helpers[i].map(|helper| {
            let function_type = writer.id();
            writer.op(
                OP_TYPE_FUNCTION,
                &[function_type, void, u32_type, coord_type, texel, bool_type],
            );
            StorageStoreIds {
                function: helper.function,
                function_type,
                slot_param: helper.slot_param,
                loaded_image: helper.loaded_image,
            }
        });
        Some(StorageImageIds {
            variable,
            image,
            element,
            array_pointer,
            store,
        })
    };
    let storage_ids: [Option<StorageImageIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| declare_storage(ImageShape::ALL[i]));
    let mut declare_atomic_storage = |shape: ImageShape| -> Option<AtomicStorageImageIds> {
        let i = shape.index();
        let variable = atomic_vars[i]?;
        let (dim, arrayed) = shape.spirv_dim_arrayed();
        let image = writer.id();
        writer.op(
            OP_TYPE_IMAGE,
            &[image, u32_type, dim, 0, arrayed, 0, 2, IMAGE_FORMAT_R32UI],
        );
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, image]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_UNIFORM_CONSTANT, image]);
        let texel_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[texel_ptr, STORAGE_CLASS_IMAGE, u32_type]);
        Some(AtomicStorageImageIds {
            variable,
            image,
            array_pointer,
            element,
            texel_ptr,
        })
    };
    let atomic_image_ids: [Option<AtomicStorageImageIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| declare_atomic_storage(ImageShape::ALL[i]));
    let mut declare_atomic64_storage = |shape: ImageShape| -> Option<AtomicStorageImageIds> {
        let i = shape.index();
        let variable = atomic64_vars[i]?;
        let (dim, arrayed) = shape.spirv_dim_arrayed();
        let image = writer.id();
        writer.op(
            OP_TYPE_IMAGE,
            &[image, u64_type, dim, 0, arrayed, 0, 2, IMAGE_FORMAT_R64UI],
        );
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, image]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_UNIFORM_CONSTANT, image]);
        let texel_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[texel_ptr, STORAGE_CLASS_IMAGE, u64_type]);
        Some(AtomicStorageImageIds {
            variable,
            image,
            array_pointer,
            element,
            texel_ptr,
        })
    };
    let atomic64_image_ids: [Option<AtomicStorageImageIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| declare_atomic64_storage(ImageShape::ALL[i]));
    let mut declared_fn_types: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut fn_type_id = |writer: &mut Writer, sig: Vec<u32>| -> u32 {
        *declared_fn_types.entry(sig.clone()).or_insert_with(|| {
            let id = writer.id();
            let mut ops = Vec::with_capacity(1 + sig.len());
            ops.push(id);
            ops.extend_from_slice(&sig);
            writer.op(OP_TYPE_FUNCTION, &ops);
            id
        })
    };
    let uint_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        let helper = uint_storage_helpers[i]?;
        let atomic = atomic_image_ids[i]?;
        let coord_type = storage_coord_type(ImageShape::ALL[i])?;
        let u4 = uvec4_type.expect("uvec4 for uint storage image");
        let function_type = fn_type_id(writer, vec![void, u32_type, coord_type, u4, bool_type]);
        Some(StorageImageIds {
            variable: atomic.variable,
            image: atomic.image,
            element: atomic.element,
            array_pointer: atomic.array_pointer,
            store: Some(StorageStoreIds {
                function: helper.function,
                function_type,
                slot_param: helper.slot_param,
                loaded_image: helper.loaded_image,
            }),
        })
    });
    let mut declare_unknown_storage = |var_opt: Option<u32>,
                                       helper_opt: Option<StorageHelperIds>,
                                       shape: ImageShape,
                                       scalar_ty: Option<u32>,
                                       vec_ty: Option<u32>|
     -> Option<StorageImageIds> {
        let variable = var_opt?;
        let coord_type = storage_coord_type(shape)?;
        let scalar_ty = scalar_ty?;
        let texel = vec_ty?;
        let (dim, arrayed) = shape.spirv_dim_arrayed();
        let image = writer.id();
        writer.op(OP_TYPE_IMAGE, &[image, scalar_ty, dim, 0, arrayed, 0, 2, 0]);
        let array = writer.id();
        writer.op(OP_TYPE_RUNTIME_ARRAY, &[array, image]);
        let array_pointer = writer.id();
        writer.op(
            OP_TYPE_POINTER,
            &[array_pointer, STORAGE_UNIFORM_CONSTANT, array],
        );
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_UNIFORM_CONSTANT, image]);
        let store = helper_opt.map(|helper| {
            let function_type =
                fn_type_id(writer, vec![void, u32_type, coord_type, texel, bool_type]);
            StorageStoreIds {
                function: helper.function,
                function_type,
                slot_param: helper.slot_param,
                loaded_image: helper.loaded_image,
            }
        });
        Some(StorageImageIds {
            variable,
            image,
            element,
            array_pointer,
            store,
        })
    };
    let uint_unknown_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            declare_unknown_storage(
                uint_unknown_storage_vars[i],
                uint_unknown_storage_helpers[i],
                ImageShape::ALL[i],
                Some(u32_type),
                uvec4_type,
            )
        });
    let sint_storage_ids: [Option<StorageImageIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        declare_unknown_storage(
            sint_storage_vars[i],
            sint_storage_helpers[i],
            ImageShape::ALL[i],
            i32_type,
            ivec4_type,
        )
    });
    let mut atomic_fns = atomic_fns;
    for (&(shape_idx, _), func) in atomic_fns.iter_mut() {
        let coord_type = storage_coord_type(ImageShape::ALL[shape_idx]).expect("coord type");
        let sig = if func.compare_exchange {
            vec![
                u32_type, u32_type, coord_type, u32_type, u32_type, bool_type,
            ]
        } else {
            vec![u32_type, u32_type, coord_type, u32_type, bool_type]
        };
        func.function_type = fn_type_id(writer, sig);
    }
    let mut atomic64_fns = atomic64_fns;
    for (&(shape_idx, _), func) in atomic64_fns.iter_mut() {
        let coord_type = storage_coord_type(ImageShape::ALL[shape_idx]).expect("coord type");
        let sig = if func.compare_exchange {
            vec![
                u64_type, u32_type, coord_type, u64_type, u64_type, bool_type,
            ]
        } else {
            vec![u64_type, u32_type, coord_type, u64_type, bool_type]
        };
        func.function_type = fn_type_id(writer, sig);
    }
    let cube_resinfo_helper = cube_resinfo_helper.map(|mut helper| {
        let u4 = uvec4_type.expect("uvec4 for cube resinfo");
        helper.function_type = fn_type_id(
            writer,
            vec![u4, u32_type, u32_type, u32_type, u32_type, bool_type],
        );
        helper
    });
    let noncube_resinfo_helpers: [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            noncube_resinfo_helpers[i].map(|mut helper| {
                let u4 = uvec4_type.expect("uvec4 for resinfo");
                helper.function_type =
                    fn_type_id(writer, vec![u4, u32_type, u32_type, u32_type, u32_type]);
                helper
            })
        });
    let load_helpers: [Option<LoadHelperIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        load_helpers[i].map(|mut helper| {
            let u4 = uvec4_type.expect("uvec4 for image_load");
            let coord_ty = storage_coord_type(ImageShape::ALL[i]).expect("coord type");
            helper.function_type =
                fn_type_id(writer, vec![u4, u32_type, u32_type, u32_type, coord_ty]);
            helper
        })
    });
    let load_mip_helpers: [Option<LoadMipHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            load_mip_helpers[i].map(|mut helper| {
                let u4 = uvec4_type.expect("uvec4 for load_mip");
                let coord_ty = storage_coord_type(ImageShape::ALL[i]).expect("coord type");
                helper.function_type = fn_type_id(
                    writer,
                    vec![u4, u32_type, u32_type, u32_type, coord_ty, u32_type],
                );
                helper
            })
        });
    let mut image_samples = image_samples;
    for (&key, sample) in image_samples.iter_mut() {
        let ret = match key.op {
            MimgOp::GetLod => v2float_type.expect("v2float for get_lod"),
            MimgOp::Sample(mods) if mods.compare => f32_type,
            MimgOp::Gather4(mods) if mods.compare => {
                texel_type.expect("v4float for compare gather")
            }
            _ => uvec4_type.expect("uvec4 for sample"),
        };
        let coord_ty = if matches!(key.op, MimgOp::GetLod) {
            match key.shape.query_lod_components() {
                1 => f32_type,
                2 => v2float_type.expect("v2float for query_lod"),
                _ => v3float_type.expect("v3float for query_lod"),
            }
        } else {
            sampler_ids.expect("samplers").sampled[key.shape.index()]
                .expect("sampled type")
                .1
        };
        let mut sig = vec![
            ret, u32_type, u32_type, u32_type, u32_type, u32_type, coord_ty,
        ];
        match key.op {
            MimgOp::Sample(mods) => {
                if mods.bias {
                    sig.push(f32_type);
                }
                if mods.lod {
                    sig.push(f32_type);
                }
                if mods.compare {
                    sig.push(f32_type);
                }
                if mods.grad {
                    let g_ty = match key.shape.grad_components() {
                        1 => f32_type,
                        2 => v2float_type.expect("v2float grad"),
                        _ => v3float_type.expect("v3float grad"),
                    };
                    sig.push(g_ty);
                    sig.push(g_ty);
                }
                if mods.clamp {
                    sig.push(f32_type);
                }
            }
            MimgOp::Gather4(mods) => {
                if mods.compare {
                    sig.push(f32_type);
                }
                if key.gather4_4tap {
                    if mods.lod {
                        sig.push(f32_type);
                    }
                    if mods.offset {
                        sig.push(u32_type);
                    }
                }
            }
            _ => {}
        }
        sample.function_type = fn_type_id(writer, sig);
    }
    let mut cube_samples = cube_samples;
    for (&key, site) in cube_samples.iter_mut() {
        let v3 = v3float_type.expect("v3float for cube sample");
        let ret = match key.op {
            MimgOp::GetLod => v2float_type.expect("v2float for cube get_lod"),
            MimgOp::Sample(mods) if mods.compare => f32_type,
            MimgOp::Gather4(mods) if mods.compare => {
                texel_type.expect("v4float for cube compare gather")
            }
            _ => uvec4_type.expect("uvec4 for cube sample"),
        };
        let mut sig = vec![ret, u32_type, u32_type, u32_type, u32_type, u32_type, v3];
        if !matches!(key.op, MimgOp::GetLod) {
            sig.push(f32_type);
        }
        sig.push(bool_type);
        match key.op {
            MimgOp::Sample(mods) => {
                if mods.bias {
                    sig.push(f32_type);
                }
                if mods.lod {
                    sig.push(f32_type);
                }
                if mods.compare {
                    sig.push(f32_type);
                }
                if mods.grad {
                    sig.push(v3);
                    sig.push(v3);
                }
                if mods.clamp {
                    sig.push(f32_type);
                }
            }
            MimgOp::Gather4(mods) => {
                if mods.compare {
                    sig.push(f32_type);
                }
            }
            _ => {}
        }
        site.function_type = fn_type_id(writer, sig);
    }
    let shift32 = writer.id();
    writer.op(OP_CONSTANT, &[u32_type, shift32, 32]);
    let true_id = writer.id();
    writer.op(OP_CONSTANT_TRUE, &[bool_type, true_id]);
    let false_id = writer.id();
    writer.op(OP_CONSTANT_FALSE, &[bool_type, false_id]);
    let index_constants: Vec<u32> = (0..push_members.len() as u32)
        .map(|member| {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[u32_type, id, member]);
            id
        })
        .collect();

    let mut u32_constants: HashMap<u32, u32> = HashMap::new();
    for &bits in u32_bits.iter().chain(&graphics.extra_u32_consts) {
        if !u32_constants.contains_key(&bits) {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[u32_type, id, bits]);
            u32_constants.insert(bits, id);
        }
    }
    let mut f32_constants: HashMap<u32, u32> = HashMap::new();
    for &bits in f32_bits.iter().chain(&graphics.extra_f32_consts) {
        if !f32_constants.contains_key(&bits) {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[f32_type, id, bits]);
            f32_constants.insert(bits, id);
        }
    }
    // Signed SMEM immediate offsets, sign-extended to 64 bits so the add to
    // the address wraps as the hardware's does.
    let mut u64_constants: HashMap<u64, u32> = HashMap::new();
    for &bits in u64_bits {
        if !u64_constants.contains_key(&bits) {
            let id = writer.id();
            writer.op(
                OP_CONSTANT,
                &[u64_type, id, bits as u32, (bits >> 32) as u32],
            );
            u64_constants.insert(bits, id);
        }
    }
    if !atomic64_fns.is_empty() && !u64_constants.contains_key(&0) {
        let id = writer.id();
        writer.op(OP_CONSTANT, &[u64_type, id, 0, 0]);
        u64_constants.insert(0, id);
    }
    if (need_vec_load_x2 || need_vec_load_x3 || need_vec_load_x4 || need_guarded_store_x != [false; 3])
        && !u64_constants.contains_key(&4)
    {
        let id = writer.id();
        writer.op(OP_CONSTANT, &[u64_type, id, 4, 0]);
        u64_constants.insert(4, id);
    }
    let mut f64_constants: HashMap<u64, u32> = HashMap::new();
    if let Some(f64_ty) = f64_type {
        for &bits in f64_bits {
            if !f64_constants.contains_key(&bits) {
                let id = writer.id();
                writer.op(OP_CONSTANT, &[f64_ty, id, bits as u32, (bits >> 32) as u32]);
                f64_constants.insert(bits, id);
            }
        }
    }
    if need_legacy_mul && !hw_ftz32 && !u32_constants.contains_key(&MIN_NORMAL) {
        let id = writer.id();
        writer.op(OP_CONSTANT, &[u32_type, id, MIN_NORMAL]);
        u32_constants.insert(MIN_NORMAL, id);
    }
    let zero = *u32_constants.get(&0).expect("zero constant");
    let one = *u32_constants.get(&1).expect("one constant");
    let mut i32_constants: HashMap<i32, u32> = HashMap::new();
    if let Some(i32_ty) = i32_type {
        for &val in &i32_set {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[i32_ty, id, val as u32]);
            i32_constants.insert(val, id);
        }
    }
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    let uvec2_zero = need_vec_load_x2.then(|| {
        let u2 = uvec2_type.expect("uvec2 for uvec2_zero");
        let id = writer.id();
        writer.op(OP_CONSTANT_COMPOSITE, &[u2, id, zero, zero]);
        id
    });
    let uvec3_zero = need_vec_load_x3.then(|| {
        let id = writer.id();
        writer.op(OP_CONSTANT_COMPOSITE, &[vec3_type, id, zero, zero, zero]);
        id
    });
    let uvec4_zero = (uses_image_load.iter().any(|&on| on)
        || uses_load_mip.iter().any(|&on| on)
        || has_noncompare_sample
        || need_smem_load_x4
        || need_vec_load_x4)
        .then(|| {
            let u4 = uvec4_type.expect("uvec4 for uvec4_zero");
            let id = writer.id();
            writer.op(OP_CONSTANT_COMPOSITE, &[u4, id, zero, zero, zero, zero]);
            id
        });
    let mut ivec2_constants: HashMap<[i32; 2], u32> = HashMap::new();
    if let Some(ivec2_ty) = ivec2_type {
        for &pair in &ivec2_set {
            let id = writer.id();
            writer.op(
                OP_CONSTANT_COMPOSITE,
                &[
                    ivec2_ty,
                    id,
                    i32_constants[&pair[0]],
                    i32_constants[&pair[1]],
                ],
            );
            ivec2_constants.insert(pair, id);
        }
    }
    let mut ivec3_constants: HashMap<[i32; 3], u32> = HashMap::new();
    if let Some(ivec3_ty) = ivec3_type {
        for &triple in &ivec3_set {
            let id = writer.id();
            writer.op(
                OP_CONSTANT_COMPOSITE,
                &[
                    ivec3_ty,
                    id,
                    i32_constants[&triple[0]],
                    i32_constants[&triple[1]],
                    i32_constants[&triple[2]],
                ],
            );
            ivec3_constants.insert(triple, id);
        }
    }

    let mut struct_operands = vec![push_type];
    for &(_, member) in push_members {
        struct_operands.push(match member {
            RootMember::U32 => u32_type,
            RootMember::UVec2 => uvec2_type.expect("uvec2 for root member"),
            RootMember::UVec4 => uvec4_type.expect("uvec4 for root member"),
        });
    }
    writer.op(OP_TYPE_STRUCT, &struct_operands);
    let push_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_pointer, STORAGE_PUSH_CONSTANT, push_type],
    );
    let push_member_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_member_pointer, STORAGE_PUSH_CONSTANT, u32_type],
    );
    let push_uvec2_pointer = uvec2_type.filter(|_| has_uvec2_member).map(|ty| {
        let id = writer.id();
        writer.op(OP_TYPE_POINTER, &[id, STORAGE_PUSH_CONSTANT, ty]);
        id
    });
    let push_uvec4_pointer = uvec4_type.filter(|_| has_uvec4_member).map(|ty| {
        let id = writer.id();
        writer.op(OP_TYPE_POINTER, &[id, STORAGE_PUSH_CONSTANT, ty]);
        id
    });
    let table_addr_parts: BTreeMap<usize, (u32, u32)> = sgprs
        .iter()
        .filter_map(|&(_, _, source)| match source {
            PushSource::TablePtr { member_index } => Some(member_index),
            // #372: the sampler table's address is read at an image
            // instruction even when the S# group SGPRs are program-written
            // (not program inputs), so the member comes from the bindings.
            PushSource::StaticSampler { member_index, .. } => Some(member_index),
            _ => None,
        })
        .chain(
            static_sampler_groups
                .values()
                .map(|&(member_index, _)| member_index),
        )
        .chain(
            static_sampler_sites
                .values()
                .map(|&(member_index, _)| member_index),
        )
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|member_index| (member_index, (writer.id(), writer.id())))
        .collect();
    // RFC 0013 section 6.2: a heap root's `uvec4` is read once; words 0-2 are
    // the heap's address halves and its size in bytes.
    let heap_parts: BTreeMap<usize, (u32, u32, u32)> = sgprs
        .iter()
        .filter_map(|&(_, _, source)| match source {
            PushSource::HeapPtr { member_index } | PushSource::HeapHi { member_index } => {
                Some(member_index)
            }
            _ => None,
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|member_index| (member_index, (writer.id(), writer.id(), writer.id())))
        .collect();
    let value_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[value_pointer, ADDRESSING_PHYSICAL_STORAGE, u32_type],
    );
    let phys_uvec4_pointer = (bvh_native_vec4 || need_smem_load_x4).then(|| {
        let u4 = uvec4_type.expect("uvec4 for 128-bit physical loads");
        let id = writer.id();
        writer.op(OP_TYPE_POINTER, &[id, ADDRESSING_PHYSICAL_STORAGE, u4]);
        id
    });
    let bvh_uvec4_pointer = bvh_native_vec4.then(|| phys_uvec4_pointer.expect("phys uvec4 ptr"));
    let smem_uvec4_pointer = need_smem_load_x4.then(|| phys_uvec4_pointer.expect("phys uvec4 ptr"));
    let bvh_v4float_pointer = bvh_native_box_vec4.then(|| {
        let v4 = texel_type.expect("v4float for BVH box32 128-bit loads");
        let id = writer.id();
        writer.op(OP_TYPE_POINTER, &[id, ADDRESSING_PHYSICAL_STORAGE, v4]);
        id
    });
    // RFC 0007 section 5.1: one flat `Workgroup` array of `u32`, sized by the
    // program's allocation. It has no initializer, no binding and no struct.
    let mut lds_array_ty: Option<u32> = None;
    let lds = lds_variable.map(|variable| {
        let bound = *u32_constants.get(&lds_dwords).expect("lds length");
        let array = writer.id();
        writer.op(OP_TYPE_ARRAY, &[array, u32_type, bound]);
        lds_array_ty = Some(array);
        let array_pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[array_pointer, STORAGE_WORKGROUP, array]);
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_WORKGROUP, u32_type]);
        LdsIds {
            variable,
            array_pointer,
            element,
            bound,
        }
    });
    let scratch_types = (scratch_dwords > 0).then(|| {
        let array = if scratch_dwords == lds_dwords
            && let Some(existing) = lds_array_ty
        {
            existing
        } else {
            let bound = *u32_constants.get(&scratch_dwords).expect("scratch length");
            let id = writer.id();
            writer.op(OP_TYPE_ARRAY, &[id, u32_type, bound]);
            id
        };
        let array_pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[array_pointer, STORAGE_FUNCTION, array]);
        let element = writer.id();
        writer.op(OP_TYPE_POINTER, &[element, STORAGE_FUNCTION, u32_type]);
        let var = writer.id();
        (var, array_pointer, element)
    });
    let scratch_var = scratch_types.map(|(v, _, _)| v);
    let scratch_array_ptr = scratch_types.map(|(_, p, _)| p);
    let scratch_elem_ptr = scratch_types.map(|(_, _, e)| e);
    let movrel_types = movrel_vgprs.map(|vgprs| {
        let bound = *u32_constants.get(&vgprs).expect("movrel length");
        let array = writer.id();
        writer.op(OP_TYPE_ARRAY, &[array, u32_type, bound]);
        let array_pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[array_pointer, STORAGE_FUNCTION, array]);
        let element = scratch_elem_ptr.unwrap_or_else(|| {
            let id = writer.id();
            writer.op(OP_TYPE_POINTER, &[id, STORAGE_FUNCTION, u32_type]);
            id
        });
        let var = writer.id();
        (var, array_pointer, element)
    });
    let movrel_var = movrel_types.map(|(v, _, _)| v);
    let movrel_array_ptr = movrel_types.map(|(_, p, _)| p);
    let movrel_elem_ptr = movrel_types.map(|(_, _, e)| e);
    let format_table_ids = format_table.map(|table_var| {
        let uvec4_ty = uvec4_type.expect("uvec4 for format table");
        let bound = *u32_constants.get(&128).expect("format table length");
        let array_ty = writer.id();
        writer.op(OP_TYPE_ARRAY, &[array_ty, uvec4_ty, bound]);
        let array_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[array_ptr, STORAGE_PRIVATE, array_ty]);
        let elem_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[elem_ptr, STORAGE_PRIVATE, uvec4_ty]);
        let mut row_ids = Vec::with_capacity(128);
        for code in 0..128u8 {
            let words = table_row_words(code);
            let row_id = writer.id();
            writer.op(
                OP_CONSTANT_COMPOSITE,
                &[
                    uvec4_ty,
                    row_id,
                    u32_constants[&words[0]],
                    u32_constants[&words[1]],
                    u32_constants[&words[2]],
                    u32_constants[&words[3]],
                ],
            );
            row_ids.push(row_id);
        }
        let init_id = writer.id();
        let mut init_ops = Vec::with_capacity(130);
        init_ops.push(array_ty);
        init_ops.push(init_id);
        init_ops.extend(row_ids);
        writer.op(OP_CONSTANT_COMPOSITE, &init_ops);
        (table_var, array_ptr, elem_ptr, init_id)
    });
    let rodata_table_ids = rodata_var.map(|table_var| {
        let bound = *u32_constants
            .get(&pc_rel.rodata_dwords())
            .expect("rodata table length");
        let array_ty = writer.id();
        writer.op(OP_TYPE_ARRAY, &[array_ty, u32_type, bound]);
        let array_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[array_ptr, STORAGE_PRIVATE, array_ty]);
        let elem_ptr = writer.id();
        writer.op(OP_TYPE_POINTER, &[elem_ptr, STORAGE_PRIVATE, u32_type]);
        let words = pc_rel.rodata_words(program);
        let mut init_ops = Vec::with_capacity(words.len() + 2);
        let init_id = writer.id();
        init_ops.push(array_ty);
        init_ops.push(init_id);
        init_ops.extend(words.into_iter().map(|w| u32_constants[&w]));
        writer.op(OP_CONSTANT_COMPOSITE, &init_ops);
        (table_var, array_ptr, elem_ptr, init_id)
    });
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);
    let rodata_load_type =
        rodata_var.map(|_| fn_type_id(writer, vec![u32_type, u64_type, bool_type]));
    let rodata_load_fn = rodata_var.map(|_| writer.id());
    // S7a's guarded LDS load and store (RFC 0007 section 5.3). Their selection
    // must not split the IR block whose successor phis name.
    let lds_load_type = lds.map(|_| fn_type_id(writer, vec![u32_type, u32_type, bool_type]));
    let lds_store_type = lds.map(|_| fn_type_id(writer, vec![void, u32_type, u32_type, bool_type]));
    let lds_load = lds.map(|_| writer.id());
    let lds_store = lds.map(|_| writer.id());
    // Shared OpTypeFunction `(u32, u32, bool) -> u32` across plain LDS atomics
    // and LDS sub-dword loads to avoid duplicate OpTypeFunction declarations.
    let mut u32_u32_u32_bool_ty: Option<u32> = None;
    let mut lds_atomic_fns: BTreeMap<LdsAtomic, (u32, u32)> = BTreeMap::new();
    let mut lds_subword_loads: [Option<(u32, u32)>; 4] = [None; 4];
    let mut lds_subword_stores: [Option<(u32, u32)>; 2] = [None; 2];
    if lds.is_some() {
        let mut compare_type = None;
        let mut sub_store_type = None;
        for block in &program.blocks {
            for inst in &block.insts {
                let Some(access) = lds_access(inst.name()) else {
                    continue;
                };
                match access.kind {
                    LdsKind::Atomic(atomic) => {
                        let ty = if atomic.compare_exchange {
                            *compare_type.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u32_type, u32_type, u32_type, bool_type],
                                );
                                id
                            })
                        } else {
                            *u32_u32_u32_bool_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u32_type, u32_type, bool_type],
                                );
                                id
                            })
                        };
                        lds_atomic_fns
                            .entry(atomic)
                            .or_insert_with(|| (writer.id(), ty));
                    }
                    LdsKind::Subword(sub) => {
                        if access.store {
                            let idx = usize::from(sub.is_16bit());
                            if lds_subword_stores[idx].is_none() {
                                let ty = *sub_store_type.get_or_insert_with(|| {
                                    let id = writer.id();
                                    writer.op(
                                        OP_TYPE_FUNCTION,
                                        &[id, void, u32_type, u32_type, u32_type, bool_type],
                                    );
                                    id
                                });
                                lds_subword_stores[idx] = Some((writer.id(), ty));
                            }
                        } else {
                            let idx = sub.index();
                            if lds_subword_loads[idx].is_none() {
                                let ty = *u32_u32_u32_bool_ty.get_or_insert_with(|| {
                                    let id = writer.id();
                                    writer.op(
                                        OP_TYPE_FUNCTION,
                                        &[id, u32_type, u32_type, u32_type, bool_type],
                                    );
                                    id
                                });
                                lds_subword_loads[idx] = Some((writer.id(), ty));
                            }
                        }
                    }
                    LdsKind::Dwords(_) => {}
                }
            }
        }
    }
    // S5b's bounds-checked dword load and guarded PhysicalStorageBuffer
    // dword/subword/atomic helpers.
    let (
        mut buffer_load,
        mut buffer_atomic_load,
        mut mubuf_byte_off,
        mut mubuf_bounds,
        mut heap_load_dword,
        mut heap_atomic_load_dword,
        mut guarded_load,
        mut guarded_atomic_load,
        mut global_atomic_load,
        mut guarded_store,
    ) = (
        false, false, false, false, false, false, false, false, false, false,
    );
    let has_heap_root = root_ptrs
        .values()
        .any(|class| matches!(class, PtrClass::Heap(_)));
    let mut phys_atomic_fns: BTreeMap<PhysAtomicSpec, (u32, u32)> = BTreeMap::new();
    let mut phys_subword_loads: [Option<(u32, u32)>; 4] = [None; 4];
    let mut phys_wait_subword_loads: [Option<(u32, u32)>; 4] = [None; 4];
    let mut phys_subword_stores: [Option<(u32, u32)>; 2] = [None; 2];
    let (mut phys_atomic_plain_ty, mut phys_atomic_cmp_ty) = (None, None);
    let mut typed_fns: Option<TypedFns> = None;
    let mut phys_sub_store_ty = None;
    let mut need_rt_load = [false; 2];
    let mut need_rt_atomic_load = [false; 2];
    let mut need_rt_load_d16 = false;
    let mut need_unaligned_wide_store = false;
    let (mut need_scratch_load, mut need_scratch_store) = (false, false);
    let mut scratch_subword_loads: [Option<(u32, u32)>; 4] = [None; 4];
    let mut scratch_subword_stores: [Option<(u32, u32)>; 2] = [None; 2];
    let (mut scr_sub_load_ty, mut scr_sub_store_ty) = (None, None);
    let mut need_flush_denormal = false;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let wait_load = setup.wait_loads.contains(&(bi, ii));
            need_flush_denormal |= !hw_ftz32 && alu::uses_flush_denormal(name);
            if buffer_load_dwords(name) != 0 {
                if wait_load {
                    buffer_atomic_load = true;
                } else {
                    buffer_load = true;
                }
            }
            if has_heap_root && crate::spirv::pc_rel::smem_load_dwords(name).is_some() {
                if wait_load {
                    heap_atomic_load_dword = true;
                } else {
                    heap_load_dword = true;
                }
            }
            mubuf_byte_off |= is_runtime_format(inst);
            mubuf_bounds |= mubuf_op(inst).is_some() || is_runtime_format(inst);
            let guard = (uses_exec && memory_guard_needed(program, inst)) || efem_entry_exec;
            if typed_access(inst).is_some() && typed_fns.is_none() {
                typed_fns = Some(TypedFns::reserve(writer, u32_type));
            }
            if is_runtime_format(inst)
                && let Some(op) = parse_typed_buffer(name)
            {
                if !op.store {
                    need_rt_load_d16 |= op.d16;
                    let sub_table = if wait_load {
                        need_rt_atomic_load[usize::from(op.comps == 1)] = true;
                        guarded_atomic_load = true;
                        &mut phys_wait_subword_loads
                    } else {
                        need_rt_load[usize::from(op.comps == 1)] = true;
                        guarded_load = true;
                        &mut phys_subword_loads
                    };
                    // The helper for one component takes its bytes out of a dword itself.
                    let subword: &[usize] = if op.comps == 1 { &[] } else { &[0, 2] };
                    for &idx in subword {
                        if sub_table[idx].is_none() {
                            let ty = *phys_atomic_plain_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, bool_type],
                                );
                                id
                            });
                            sub_table[idx] = Some((writer.id(), ty));
                        }
                    }
                } else {
                    guarded_store = true;
                    need_unaligned_wide_store = true;
                    for idx in [0usize, 1] {
                        if phys_subword_stores[idx].is_none() {
                            let ty = *phys_sub_store_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, void, u64_type, u32_type, u32_type, bool_type],
                                );
                                id
                            });
                            phys_subword_stores[idx] = Some((writer.id(), ty));
                        }
                    }
                }
            }
            if let Some(op) = mubuf_op(inst) {
                match op {
                    MubufOp::LoadDwords(d) => {
                        if typed_access(inst).is_some() || !(2..=4).contains(&d) {
                            if wait_load {
                                guarded_atomic_load = true;
                            } else {
                                guarded_load = true;
                            }
                        }
                    }
                    MubufOp::StoreDwords(d) => {
                        if typed_access(inst).is_some() || !(2..=4).contains(&d) {
                            guarded_store = true;
                        }
                        if let Some((_, Some(row))) = typed_access(inst)
                            && row.component_align_bytes() < 4
                        {
                            need_unaligned_wide_store = true;
                        }
                    }
                    MubufOp::LoadSubword(kind) | MubufOp::LoadSubwordD16 { kind, .. } => {
                        let idx = kind.index();
                        let sub_table = if wait_load {
                            &mut phys_wait_subword_loads
                        } else {
                            &mut phys_subword_loads
                        };
                        if sub_table[idx].is_none() {
                            let ty = *phys_atomic_plain_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, bool_type],
                                );
                                id
                            });
                            sub_table[idx] = Some((writer.id(), ty));
                        }
                    }
                    MubufOp::StoreSubword { is_16bit } | MubufOp::StoreSubwordD16 { is_16bit } => {
                        let idx = usize::from(is_16bit);
                        if phys_subword_stores[idx].is_none() {
                            let ty = *phys_sub_store_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, void, u64_type, u32_type, u32_type, bool_type],
                                );
                                id
                            });
                            phys_subword_stores[idx] = Some((writer.id(), ty));
                        }
                    }
                    MubufOp::Atomic(spec) => {
                        let ty = if spec.compare_exchange {
                            *phys_atomic_cmp_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, u32_type, bool_type],
                                );
                                id
                            })
                        } else {
                            *phys_atomic_plain_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, bool_type],
                                );
                                id
                            })
                        };
                        phys_atomic_fns
                            .entry(spec)
                            .or_insert_with(|| (writer.id(), ty));
                    }
                }
            }
            if let Some(op) = parse_global(name) {
                match op {
                    GlobalOp::LoadDwords(d) => {
                        if !(2..=4).contains(&d) {
                            if wait_load {
                                global_atomic_load = true;
                            } else if guard || super::memory::base_only(inst) {
                                guarded_load = true;
                            }
                        }
                    }
                    GlobalOp::StoreDwords(d) => {
                        if !(2..=4).contains(&d) && (guard || super::memory::base_only(inst)) {
                            guarded_store = true;
                        }
                    }
                    GlobalOp::LoadSubword(kind) => {
                        let idx = kind.index();
                        let sub_table = if wait_load {
                            &mut phys_wait_subword_loads
                        } else {
                            &mut phys_subword_loads
                        };
                        if sub_table[idx].is_none() {
                            let ty = *phys_atomic_plain_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, bool_type],
                                );
                                id
                            });
                            sub_table[idx] = Some((writer.id(), ty));
                        }
                    }
                    GlobalOp::StoreSubword { is_16bit } => {
                        let idx = usize::from(is_16bit);
                        if phys_subword_stores[idx].is_none() {
                            let ty = *phys_sub_store_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, void, u64_type, u32_type, u32_type, bool_type],
                                );
                                id
                            });
                            phys_subword_stores[idx] = Some((writer.id(), ty));
                        }
                    }
                    GlobalOp::Atomic(spec) => {
                        let ty = if spec.compare_exchange {
                            *phys_atomic_cmp_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, u32_type, bool_type],
                                );
                                id
                            })
                        } else {
                            *phys_atomic_plain_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, u64_type, u32_type, bool_type],
                                );
                                id
                            })
                        };
                        phys_atomic_fns
                            .entry(spec)
                            .or_insert_with(|| (writer.id(), ty));
                    }
                }
            }
            if let (Some(op), Some(arr_ptr)) = (parse_scratch(name), scratch_array_ptr) {
                match op {
                    ScratchOp::LoadDwords(_) => need_scratch_load = true,
                    ScratchOp::StoreDwords(_) => need_scratch_store = true,
                    ScratchOp::LoadSubword(kind) => {
                        let idx = kind.index();
                        if scratch_subword_loads[idx].is_none() {
                            let ty = *scr_sub_load_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, u32_type, arr_ptr, u32_type, u32_type, bool_type],
                                );
                                id
                            });
                            scratch_subword_loads[idx] = Some((writer.id(), ty));
                        }
                    }
                    ScratchOp::StoreSubword { is_16bit } => {
                        let idx = usize::from(is_16bit);
                        if scratch_subword_stores[idx].is_none() {
                            let ty = *scr_sub_store_ty.get_or_insert_with(|| {
                                let id = writer.id();
                                writer.op(
                                    OP_TYPE_FUNCTION,
                                    &[id, void, arr_ptr, u32_type, u32_type, u32_type, bool_type],
                                );
                                id
                            });
                            scratch_subword_stores[idx] = Some((writer.id(), ty));
                        }
                    }
                }
            }
        }
    }
    let rt_load_type =
        (need_rt_load != [false; 2] || need_rt_atomic_load != [false; 2]).then(|| {
            let u4 = uvec4_type.expect("uvec4 for runtime typed load helper");
            let mut sig = vec![
                u4, u32_type, u32_type, u32_type, u32_type, u64_type, u64_type, u64_type, u64_type,
                bool_type,
            ];
            if !root_views.is_empty() {
                sig.extend([u64_type, u64_type]);
            }
            fn_type_id(writer, sig)
        });
    let rt_load_fns = need_rt_load.map(|need| need.then(|| writer.id()));
    let rt_atomic_load_fns = need_rt_atomic_load.map(|need| need.then(|| writer.id()));
    let rt_load_d16_half_type =
        need_rt_load_d16.then(|| fn_type_id(writer, vec![u32_type, u32_type, u32_type]));
    let rt_load_d16_half_fn = need_rt_load_d16.then(|| writer.id());
    let unaligned_wide_store_type = need_unaligned_wide_store.then(|| {
        fn_type_id(
            writer,
            vec![
                void, u64_type, u32_type, u32_type, u32_type, bool_type, bool_type,
            ],
        )
    });
    let unaligned_wide_store_fn = need_unaligned_wide_store.then(|| writer.id());
    let scratch_load_type = need_scratch_load.then(|| {
        let arr_ptr = scratch_array_ptr.expect("scratch array ptr");
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[id, u32_type, arr_ptr, u32_type, bool_type],
        );
        id
    });
    let scratch_store_type = need_scratch_store.then(|| {
        let arr_ptr = scratch_array_ptr.expect("scratch array ptr");
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[id, void, arr_ptr, u32_type, u32_type, bool_type],
        );
        id
    });
    let scratch_load_fn = need_scratch_load.then(|| writer.id());
    let scratch_store_fn = need_scratch_store.then(|| writer.id());
    let buffer_load_type = if buffer_load || buffer_atomic_load {
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[id, u32_type, u64_type, u64_type, u64_type],
        );
        Some(id)
    } else {
        None
    };
    let buffer_load_fn = buffer_load.then(|| writer.id());
    let buffer_atomic_load_fn = buffer_atomic_load.then(|| writer.id());
    let smem_load_x4_type = need_smem_load_x4.then(|| {
        let u4 = uvec4_type.expect("uvec4 for smem_load_x4");
        let id = writer.id();
        writer.op(OP_TYPE_FUNCTION, &[id, u4, u64_type]);
        id
    });
    let smem_load_x4_fn = need_smem_load_x4.then(|| writer.id());
    let need_guard = alu::guarded_transcendentals(program, stage, &setup.scalar_const_u32);
    // One `f32 -> f32` type: a module may not declare it twice.
    let unary_f32_type = (need_flush_denormal || need_guard.contains(&true)).then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_FUNCTION, &[id, f32_type, f32_type]);
        id
    });
    let flush_denormal_type = unary_f32_type.filter(|_| need_flush_denormal);
    let flush_denormal_fn = need_flush_denormal.then(|| writer.id());
    let transcendental_type = unary_f32_type.filter(|_| need_guard.contains(&true));
    let transcendental_fns = need_guard.map(|needed| needed.then(|| writer.id()));
    let legacy_mul_type = need_legacy_mul.then(|| {
        let id = writer.id();
        writer.op(OP_TYPE_FUNCTION, &[id, f32_type, f32_type, f32_type]);
        id
    });
    let legacy_mul_fn = need_legacy_mul.then(|| writer.id());
    let mut rfl_standard = 0usize;
    let mut rfl_helper_off_no_exec = 0usize;
    let mut rfl_helper_off_quad = 0usize;
    let mut rfl_helper_off_quad_no_exec = 0usize;
    let mut rfl_quad_safe_wqm = 0usize;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if setup.wave_reduce.is_absorbed(bi, ii) || inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let site = (bi, ii);
            let mode = fragment_readfirstlane_mode(
                stage,
                program,
                &setup.wqm,
                setup.fragment_exec_classes.as_ref(),
                site,
            );
            let guarded_zero = pc_rel.is_guarded_rfl(site);
            match mode {
                ReadfirstlaneMode::QuadSafeWqm if uses_exec => rfl_quad_safe_wqm += 1,
                ReadfirstlaneMode::HelperOffQuad if uses_exec => rfl_helper_off_quad += 1,
                ReadfirstlaneMode::HelperOffQuad => rfl_helper_off_quad_no_exec += 1,
                ReadfirstlaneMode::Standard | ReadfirstlaneMode::HelperOffNoQuad
                    if !guarded_zero && uses_exec =>
                {
                    rfl_standard += 1;
                }
                ReadfirstlaneMode::HelperOffNoQuad if !guarded_zero => {
                    rfl_helper_off_no_exec += 1;
                }
                _ => {}
            }
        }
    }
    let need_rfl_standard = rfl_standard >= wave::RFL_STANDARD_OUTLINE_THRESHOLD;
    let need_rfl_helper_off_no_exec =
        rfl_helper_off_no_exec >= wave::RFL_STANDARD_OUTLINE_THRESHOLD;
    let need_rfl_helper_off_quad = rfl_helper_off_quad >= wave::RFL_QUAD_OUTLINE_THRESHOLD;
    let need_rfl_helper_off_quad_no_exec =
        rfl_helper_off_quad_no_exec >= wave::RFL_QUAD_OUTLINE_THRESHOLD;
    let need_rfl_quad_safe_wqm = rfl_quad_safe_wqm >= wave::RFL_QUAD_OUTLINE_THRESHOLD;
    let rfl_two_arg_ty = (need_rfl_standard || need_rfl_helper_off_quad || need_rfl_quad_safe_wqm)
        .then(|| fn_type_id(writer, vec![u32_type, u32_type, bool_type]));
    let rfl_one_arg_ty = (need_rfl_helper_off_no_exec || need_rfl_helper_off_quad_no_exec)
        .then(|| fn_type_id(writer, vec![u32_type, u32_type]));
    let rfl_helpers = wave::ReadfirstlaneHelpers {
        standard: need_rfl_standard.then(|| (writer.id(), rfl_two_arg_ty.expect("rfl 2-arg ty"))),
        helper_off_no_exec: need_rfl_helper_off_no_exec
            .then(|| (writer.id(), rfl_one_arg_ty.expect("rfl 1-arg ty"))),
        helper_off_quad: need_rfl_helper_off_quad
            .then(|| (writer.id(), rfl_two_arg_ty.expect("rfl 2-arg ty"))),
        helper_off_quad_no_exec: need_rfl_helper_off_quad_no_exec
            .then(|| (writer.id(), rfl_one_arg_ty.expect("rfl 1-arg ty"))),
        quad_safe_wqm: need_rfl_quad_safe_wqm
            .then(|| (writer.id(), rfl_two_arg_ty.expect("rfl 2-arg ty"))),
    };
    let mubuf_byte_off_type = mubuf_byte_off.then(|| {
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[
                id, u64_type, u32_type, u64_type, u64_type, u64_type, bool_type,
            ],
        );
        id
    });
    let mubuf_byte_off_fn = mubuf_byte_off.then(|| writer.id());
    let mubuf_bounds_type = mubuf_bounds.then(|| {
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[
                id, bool_type, u32_type, u32_type, u32_type, u64_type, u64_type, u64_type,
                u64_type, u64_type, u64_type, u64_type,
            ],
        );
        id
    });
    let mubuf_bounds_fn = mubuf_bounds.then(|| writer.id());
    let heap_load_dword_type = (heap_load_dword || heap_atomic_load_dword).then(|| {
        let id = writer.id();
        writer.op(
            OP_TYPE_FUNCTION,
            &[
                id, u32_type, u64_type, u64_type, u64_type, bool_type, u64_type, bool_type,
            ],
        );
        id
    });
    let heap_load_dword_fn = heap_load_dword.then(|| writer.id());
    let heap_atomic_load_dword_fn = heap_atomic_load_dword.then(|| writer.id());
    // The raw MUBUF access and a predicated global access share one guarded
    // helper per direction: the whole-access bounds check and the EXEC mask
    // are a single per-invocation boolean computed by the caller. The load
    // reads only inside the guarded block and returns 0 outside it; the store
    // drops the write there.
    let guarded_load_type = if guarded_load || guarded_atomic_load || global_atomic_load {
        Some(match rodata_load_type {
            Some(ty) => ty,
            None => {
                let id = writer.id();
                writer.op(OP_TYPE_FUNCTION, &[id, u32_type, u64_type, bool_type]);
                id
            }
        })
    } else {
        None
    };
    let guarded_store_type = if guarded_store {
        let id = writer.id();
        writer.op(OP_TYPE_FUNCTION, &[id, void, u64_type, u32_type, bool_type]);
        Some(id)
    } else {
        None
    };
    let guarded_load_fn = guarded_load.then(|| writer.id());
    let guarded_atomic_load_fn = guarded_atomic_load.then(|| writer.id());
    let global_atomic_load_fn = global_atomic_load.then(|| writer.id());
    let guarded_store_fn = guarded_store.then(|| writer.id());
    let vec_ret_ty = |w_idx: usize| -> u32 {
        match w_idx {
            0 => uvec2_type.expect("uvec2 for guarded_load_x2"),
            1 => vec3_type,
            _ => uvec4_type.expect("uvec4 for guarded_load_x4"),
        }
    };
    let guarded_load_x_types: [Option<u32>; 3] = std::array::from_fn(|i| {
        (need_guarded_load_x[i] || need_guarded_atomic_load_x[i] || need_global_atomic_load_x[i])
            .then(|| fn_type_id(writer, vec![vec_ret_ty(i), u64_type, bool_type]))
    });
    let guarded_store_x_types: [Option<u32>; 3] = std::array::from_fn(|i| {
        need_guarded_store_x[i].then(|| {
            let mut sig = vec![void, u64_type];
            sig.extend(std::iter::repeat_n(u32_type, i + 2));
            sig.push(bool_type);
            fn_type_id(writer, sig)
        })
    });
    let guarded_load_x_fns: [Option<u32>; 3] = need_guarded_load_x.map(|n| n.then(|| writer.id()));
    let guarded_atomic_load_x_fns: [Option<u32>; 3] =
        need_guarded_atomic_load_x.map(|n| n.then(|| writer.id()));
    let global_atomic_load_x_fns: [Option<u32>; 3] =
        need_global_atomic_load_x.map(|n| n.then(|| writer.id()));
    let guarded_store_x_fns: [Option<u32>; 3] =
        need_guarded_store_x.map(|n| n.then(|| writer.id()));
    let bvh_telem_add_fn = bvh_telemetry_members.map(|_| {
        let spec = PhysAtomicSpec {
            spirv_op: OP_ATOMIC_I_ADD,
            compare_exchange: false,
        };
        phys_atomic_fns
            .entry(spec)
            .or_insert_with(|| {
                let ty = *phys_atomic_plain_ty.get_or_insert_with(|| {
                    let id = writer.id();
                    writer.op(
                        OP_TYPE_FUNCTION,
                        &[id, u32_type, u64_type, u32_type, bool_type],
                    );
                    id
                });
                (writer.id(), ty)
            })
            .0
    });
    // The private decision word of the ray sample recorder.
    let bvh_sample_state = bvh_sample_state_var.map(|variable| {
        let pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[pointer, STORAGE_PRIVATE, u32_type]);
        (pointer, variable)
    });
    // The private count of node tests under a call limit.
    let bvh_calls = bvh_calls_var.map(|variable| {
        let pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[pointer, STORAGE_PRIVATE, u32_type]);
        (pointer, variable)
    });
    let bvh_loop_pointer = bvh_loop_var.map(|variable| {
        let pointer = writer.id();
        writer.op(OP_TYPE_POINTER, &[pointer, STORAGE_PRIVATE, u32_type]);
        (pointer, variable)
    });
    let bvh_helper = bvh_no_contraction.map(|no_contraction| {
        let result_struct = writer.id();
        writer.op(
            OP_TYPE_STRUCT,
            &[result_struct, u32_type, u32_type, u32_type, u32_type],
        );
        let function_type = writer.id();
        if bvh_sample_state.is_some() {
            // As the telemetry shape, plus the instruction offset.
            let mut types = vec![function_type, result_struct, u64_type];
            types.extend([u32_type; 14]);
            types.extend([bool_type, u64_type, u32_type]);
            writer.op(OP_TYPE_FUNCTION, &types);
        } else if bvh_telem_add_fn.is_some() {
            writer.op(
                OP_TYPE_FUNCTION,
                &[
                    function_type,
                    result_struct,
                    u64_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    bool_type,
                    u64_type,
                ],
            );
        } else {
            writer.op(
                OP_TYPE_FUNCTION,
                &[
                    function_type,
                    result_struct,
                    u64_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    u32_type,
                    bool_type,
                ],
            );
        }
        let va_hook = bvh_va_hook_fn.map(|function| {
            let va_hook_ty = writer.id();
            writer.op(
                OP_TYPE_FUNCTION,
                &[va_hook_ty, u64_type, u64_type, u32_type],
            );
            bvh::BvhVaHookIds {
                function,
                function_type: va_hook_ty,
            }
        });
        let samples = bvh_sample_state.zip(bvh_ray_samples).map(
            |((_, state), (sample_offset, shader_tag))| {
                let sample_type = writer.id();
                let mut types = vec![sample_type, void];
                types.extend(bvh::bvh_sample_parameter_types(
                    u32_type,
                    u64_type,
                    bool_type,
                    result_struct,
                ));
                writer.op(OP_TYPE_FUNCTION, &types);
                bvh::BvhSampleIds {
                    function: writer.id(),
                    function_type: sample_type,
                    state,
                    sample_offset,
                    shader_tag,
                    address_mode: bvh_address_mode,
                }
            },
        );
        bvh::BvhHelperIds {
            function: writer.id(),
            function_type,
            result_struct,
            no_contraction,
            va_hook,
            telem_add_fn: bvh_telem_add_fn,
            samples,
            calls: bvh_calls
                .zip(bvh_call_limit)
                .map(|((_, variable), limit)| bvh::BvhCallIds { variable, limit }),
        }
    });
    let loop_limit_report = loop_limit.as_ref().and_then(|plan| {
        let (lo_member, hi_member, word_offset) = plan.report?;
        let function_type = fn_type_id(writer, vec![void, u32_type]);
        Some(loop_limit::LoopLimitReportIds {
            function: writer.id(),
            function_type,
            lo_member,
            hi_member,
            word_offset,
        })
    });
    let input_pointer = (local_invocation.is_some() || workgroup_id.is_some() || mesh.is_some())
        .then(|| {
            let id = writer.id();
            writer.op(OP_TYPE_POINTER, &[id, STORAGE_INPUT, vec3_type]);
            id
        });
    let subgroup_lane_pointer =
        (subgroup_lane.is_some() || graphics.vars.values().any(|v| v.kind == 0)).then(|| {
            let id = writer.id();
            writer.op(OP_TYPE_POINTER, &[id, STORAGE_INPUT, u32_type]);
            id
        });
    let helper_inv_pointer = helper_invocation.map(|_| {
        let id = writer.id();
        writer.op(OP_TYPE_POINTER, &[id, STORAGE_INPUT, bool_type]);
        id
    });
    let demote_helper_type = graphics.emit_decls(
        writer,
        subgroup_lane_pointer,
        v3float_type,
        texel_type,
        uvec4_type,
        ivec4_type,
        f32_type,
        i32_type,
        bool_type,
        void,
        u32_constants.get(&3).copied(),
        &u32_constants,
    );
    if let Some(mesh) = mesh.as_ref() {
        let types = MeshTypes {
            void,
            u32_type,
            f32_type,
            bool_type,
            vec3_type,
            v4float: texel_type.expect("v4float for mesh"),
            input_vec3_pointer: input_pointer.expect("input pointer"),
            input_u32_pointer: subgroup_lane_pointer.expect("lane pointer"),
            constants: &u32_constants,
            zero,
            f32_zero: f32_constants.get(&0).copied(),
            f32_one: f32_constants.get(&0x3F80_0000).copied(),
            true_id,
        };
        mesh.emit_decls(writer, &types);
    }
    for images in image_ids
        .into_iter()
        .flatten()
        .chain(uint_image_ids.into_iter().flatten())
        .chain(sint_image_ids.into_iter().flatten())
    {
        writer.op(
            OP_VARIABLE,
            &[
                images.array_pointer,
                images.variable,
                STORAGE_UNIFORM_CONSTANT,
            ],
        );
    }
    if let Some(samplers) = sampler_ids {
        writer.op(
            OP_VARIABLE,
            &[
                samplers.array_pointer,
                samplers.variable,
                STORAGE_UNIFORM_CONSTANT,
            ],
        );
    }
    for storage in storage_ids
        .into_iter()
        .flatten()
        .chain(uint_unknown_storage_ids.into_iter().flatten())
        .chain(sint_storage_ids.into_iter().flatten())
    {
        writer.op(
            OP_VARIABLE,
            &[
                storage.array_pointer,
                storage.variable,
                STORAGE_UNIFORM_CONSTANT,
            ],
        );
    }
    for atomic_img in atomic_image_ids
        .into_iter()
        .flatten()
        .chain(atomic64_image_ids.into_iter().flatten())
    {
        writer.op(
            OP_VARIABLE,
            &[
                atomic_img.array_pointer,
                atomic_img.variable,
                STORAGE_UNIFORM_CONSTANT,
            ],
        );
    }
    writer.op(OP_VARIABLE, &[push_pointer, push, STORAGE_PUSH_CONSTANT]);
    if let Some((pointer, variable)) = bvh_sample_state {
        writer.op(
            OP_VARIABLE,
            &[pointer, variable, STORAGE_PRIVATE, u32_constants[&0]],
        );
    }
    if let Some((pointer, variable)) = bvh_calls {
        writer.op(
            OP_VARIABLE,
            &[pointer, variable, STORAGE_PRIVATE, u32_constants[&0]],
        );
    }
    if let Some((pointer, variable)) = bvh_loop_pointer {
        writer.op(
            OP_VARIABLE,
            &[pointer, variable, STORAGE_PRIVATE, u32_constants[&0]],
        );
    }
    if let (Some(local_inv), Some(pointer)) = (local_invocation, input_pointer) {
        writer.op(OP_VARIABLE, &[pointer, local_inv, STORAGE_INPUT]);
    }
    if let (Some(wg_id), Some(pointer)) = (workgroup_id, input_pointer) {
        writer.op(OP_VARIABLE, &[pointer, wg_id, STORAGE_INPUT]);
    }
    if let (Some(lane), Some(pointer)) = (subgroup_lane, subgroup_lane_pointer) {
        writer.op(OP_VARIABLE, &[pointer, lane, STORAGE_INPUT]);
    }
    if let (Some(helper_inv), Some(pointer)) = (helper_invocation, helper_inv_pointer) {
        writer.op(OP_VARIABLE, &[pointer, helper_inv, STORAGE_INPUT]);
    }
    if let Some(lds) = lds {
        writer.op(
            OP_VARIABLE,
            &[lds.array_pointer, lds.variable, STORAGE_WORKGROUP],
        );
    }
    if let Some((table_var, array_ptr, _, init_id)) = format_table_ids {
        writer.op(
            OP_VARIABLE,
            &[array_ptr, table_var, STORAGE_PRIVATE, init_id],
        );
    }
    if let Some((table_var, array_ptr, _, init_id)) = rodata_table_ids {
        writer.op(
            OP_VARIABLE,
            &[array_ptr, table_var, STORAGE_PRIVATE, init_id],
        );
    }

    // A VGPR or VCC read before it is written under `keeps_old`, or an unbound
    // scratch GP SGPR at/above `Io::initialized_sgprs`, has no defined value on
    // entry, so it gets an OpUndef instead of an undefined id. A GPR that `io`
    // binds to a thread id, push constant, group id, or graphics input is
    // defined by that load. The scratch-SGPR arm sits outside `keeps_old` so
    // conditional-write shaders without a keep-old instruction still emit it.
    for (reg, value) in &program.inputs {
        let is_old_undef = keeps_old
            && (is_vcc_reg(*reg) || matches!(reg, Reg::V(_)))
            && !thread_ids.iter().any(|(id, _)| id == value)
            && !group_ids.iter().any(|(id, _)| id == value)
            && !graphics.defined_vgprs.contains(value);
        let is_scratch_undef = scratch_undef_sgprs.contains(value);
        if is_old_undef || is_scratch_undef {
            let slot = slots[value];
            // Mask inputs are per-invocation booleans; ordinary dwords are u32.
            let ty = if types.get(value).copied() == Some(Ty::Bool) {
                bool_type
            } else {
                u32_type
            };
            writer.op(OP_UNDEF, &[ty, slot]);
        }
    }
    let ladder_undefs = (!plan.ladders.is_empty()).then(|| {
        let u32_undef = writer.id();
        writer.op(OP_UNDEF, &[u32_type, u32_undef]);
        let f32_undef = writer.id();
        writer.op(OP_UNDEF, &[f32_type, f32_undef]);
        let bool_undef = writer.id();
        writer.op(OP_UNDEF, &[bool_type, bool_undef]);
        (u32_undef, f32_undef, bool_undef)
    });
    let merge_undefs = plan
        .merges
        .iter()
        .any(|merge| merge.successors.len() > 1)
        .then(|| {
            let u32_undef = writer.id();
            writer.op(OP_UNDEF, &[u32_type, u32_undef]);
            let f32_undef = writer.id();
            writer.op(OP_UNDEF, &[f32_type, f32_undef]);
            let bool_undef = writer.id();
            writer.op(OP_UNDEF, &[bool_type, bool_undef]);
            (u32_undef, f32_undef, bool_undef)
        });

    // Labels for every block, synthetic continue block, the entry preheader,
    // every synthetic loop merge and the body of each split loop header,
    // before any branch names one.
    let labels: Vec<u32> = (0..plan.label_count()).map(|_| writer.id()).collect();

    // A phi argument whose type differs from the phi is converted on the edge,
    // in the predecessor, so the conversion dominates the phi's parent block.
    let mut casts: HashMap<(usize, usize, Value), u32> = HashMap::new();
    for (succ, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            if !live.contains(&phi.value) {
                continue;
            }
            let want = types.get(&phi.value).copied().unwrap_or(Ty::U32);
            for (pred, arg) in block.preds.iter().zip(&phi.args) {
                let eff_arg = pc_rel.mixed_phi_arg(phi.value, *arg);
                let have = types.get(&eff_arg).copied().unwrap_or(Ty::U32);
                if have != want {
                    casts
                        .entry((*pred, succ, phi.value))
                        .or_insert_with(|| writer.id());
                }
            }
        }
    }

    // The synthetic entry preheader is another predecessor of block 0. Each
    // live phi there needs the register's value before the loop: its program
    // input when the program names one, otherwise OpUndef (the hardware
    // register has no defined value at function entry).
    let entry_node = crate::cfg::Node::Entry.id(program.blocks.len(), plan.loops.len());
    let mut entry_args: HashMap<Value, u32> = HashMap::new();
    let mut entry_undefs: Vec<(u32, Ty)> = Vec::new();
    if plan.entry_preheader {
        for phi in &program.blocks[0].phis {
            if !live.contains(&phi.value) || root_ptrs.contains_key(&phi.value) {
                continue;
            }
            let want = types.get(&phi.value).copied().unwrap_or(Ty::U32);
            let is_pc_u32_phi = pc_rel.is_pc(phi.value) && want == Ty::U32;
            match program.inputs.iter().find(|(reg, _)| *reg == phi.reg) {
                // An uninitialized ordinary entry SGPR feeding a scalar pc_rel
                // phi materializes as 0u instead of OpUndef.
                Some(&(_, arg))
                    if is_pc_u32_phi
                        && matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC)
                        && (!values.contains(&arg) || scratch_undef_sgprs.contains(&arg)) =>
                {
                    entry_args.insert(phi.value, zero);
                }
                // The emitter defines this input (a push SGPR, a thread id,
                // or EXEC/VCC); it is the value before the loop.
                Some(&(_, arg)) if values.contains(&arg) => {
                    let have = types.get(&arg).copied().unwrap_or(Ty::U32);
                    let id = if have == want {
                        match root_ptrs.get(&arg) {
                            Some(&PtrClass::Table(member_index)) => table_addr_parts
                                .get(&member_index)
                                .map_or(slots[&arg], |&(lo_id, _)| lo_id),
                            Some(&PtrClass::Heap(member_index)) => heap_parts
                                .get(&member_index)
                                .map_or(slots[&arg], |&(lo_id, _, _)| lo_id),
                            Some(&PtrClass::HeapHi(member_index)) => heap_parts
                                .get(&member_index)
                                .map_or(slots[&arg], |&(_, hi_id, _)| hi_id),
                            None => slots[&arg],
                        }
                    } else {
                        *casts
                            .entry((entry_node, 0, phi.value))
                            .or_insert_with(|| writer.id())
                    };
                    entry_args.insert(phi.value, id);
                }
                // The register is not defined before the loop; the hardware
                // value is unspecified, which OpUndef models exactly.
                _ => {
                    let id = writer.id();
                    entry_undefs.push((id, want));
                    entry_args.insert(phi.value, id);
                }
            }
        }
    }

    StageDecls {
        header: HeaderIds {
            main,
            push,
            local_invocation,
            workgroup_id,
            subgroup_lane,
            helper_invocation,
            lds_variable,
            format_table,
            rodata_var,
            glsl,
            push_type,
        },
        slots,
        decorated_slot_ids,
        mesh,
        const_offsets,
        legacy_mads,
        legacy_mul_product,
        legacy_products,
        samplers,
        void,
        u32_type,
        u64_type,
        f32_type,
        f64_type,
        bool_type,
        vec3_type,
        uvec4_type,
        uvec2_type,
        texel_type,
        v2float_type,
        v3float_type,
        i32_type,
        ivec4_type,
        image_ids,
        uint_image_ids,
        sint_image_ids,
        sampler_ids,
        storage_ids,
        uint_storage_ids,
        uint_unknown_storage_ids,
        sint_storage_ids,
        atomic_image_ids,
        atomic_fns,
        atomic64_image_ids,
        atomic64_fns,
        cube_resinfo_helper,
        noncube_resinfo_helpers,
        load_helpers,
        load_mip_helpers,
        image_sample_sites,
        image_samples,
        cube_sample_sites,
        cube_samples,
        shift32,
        true_id,
        false_id,
        index_constants,
        u32_constants,
        f32_constants,
        f64_constants,
        u64_constants,
        i32_constants,
        ivec2_constants,
        ivec3_constants,
        zero,
        one,
        uvec2_zero,
        uvec3_zero,
        uvec4_zero,
        push_member_pointer,
        push_uvec2_pointer,
        push_uvec4_pointer,
        table_addr_parts,
        heap_parts,
        value_pointer,
        bvh_uvec4_pointer,
        bvh_v4float_pointer,
        lds,
        scratch_var,
        scratch_array_ptr,
        movrel_var,
        movrel_array_ptr,
        movrel_elem_ptr,
        format_table: format_table_ids.map(|(v, _, _, _)| v),
        format_table_elem_ptr: format_table_ids.map(|(_, _, e, _)| e),
        rodata_load_fn,
        function_type,
        lds_load,
        lds_store,
        lds_atomic_fns,
        phys_atomic_fns,
        typed_fns,
        rt_load_fns,
        rt_atomic_load_fns,
        rt_load_d16_half_fn,
        unaligned_wide_store_fn,
        scratch_load_fn,
        scratch_store_fn,
        buffer_load_fn,
        buffer_atomic_load_fn,
        smem_load_x4_fn,
        mubuf_byte_off_fn,
        mubuf_bounds_fn,
        heap_load_dword_fn,
        heap_atomic_load_dword_fn,
        guarded_load_fn,
        guarded_load_x_fns,
        guarded_atomic_load_fn,
        guarded_atomic_load_x_fns,
        global_atomic_load_fn,
        global_atomic_load_x_fns,
        guarded_store_fn,
        guarded_store_x_fns,
        flush_denormal_fn,
        legacy_mul_fn,
        transcendental_fns,
        rfl_helpers,
        bvh_helper,
        bvh_loop: bvh_loop_pointer.zip(bvh_loop_limit.as_ref()).map(
            |((_, variable), (limit, bounded))| bvh::BvhLoopIds {
                variable,
                limit: *limit,
                bounded: bounded.clone(),
            },
        ),
        loop_limit: loop_limit.as_ref().map(|plan| loop_limit::LoopLimitIds {
            limit: plan.limit,
            per_entry: plan.per_entry.clone(),
            report: loop_limit_report,
        }),
        ladder_undefs,
        merge_undefs,
        labels,
        casts,
        entry_args,
        entry_undefs,
        helpers: HelperTypes {
            buffer_load_type,
            smem_load_x4_type,
            smem_uvec4_pointer,
            mubuf_byte_off_type,
            mubuf_bounds_type,
            heap_load_dword_type,
            guarded_load_type,
            guarded_load_x_types,
            guarded_store_type,
            guarded_store_x_types,
            flush_denormal_type,
            transcendental_type,
            legacy_mul_type,
            lds_load_type,
            lds_store_type,
            lds_subword_loads,
            lds_subword_stores,
            phys_subword_loads,
            phys_wait_subword_loads,
            phys_subword_stores,
            rt_load_type,
            rt_load_d16_half_type,
            unaligned_wide_store_type,
            scratch_elem_ptr,
            scratch_load_type,
            scratch_store_type,
            scratch_subword_loads,
            scratch_subword_stores,
            rodata_var: rodata_table_ids.map(|(v, _, _, _)| v),
            rodata_elem_ptr: rodata_table_ids.map(|(_, _, e, _)| e),
            rodata_load_type,
            demote_helper_type,
            input_pointer,
            subgroup_lane_pointer,
        },
    }
}
