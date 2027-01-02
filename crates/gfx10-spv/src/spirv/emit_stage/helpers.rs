use super::*;

pub(super) fn storage_coord_type(
    shape: ImageShape,
    u32_type: u32,
    uvec2_type: Option<u32>,
    vec3_type: u32,
) -> Option<u32> {
    match shape.components() {
        1 => Some(u32_type),
        2 => uvec2_type,
        _ => Some(vec3_type),
    }
}

#[derive(Clone, Copy)]
pub(super) struct HelperTypes {
    pub(super) buffer_load_type: Option<u32>,
    pub(super) smem_load_x4_type: Option<u32>,
    pub(super) smem_uvec4_pointer: Option<u32>,
    pub(super) mubuf_byte_off_type: Option<u32>,
    pub(super) mubuf_bounds_type: Option<u32>,
    pub(super) heap_load_dword_type: Option<u32>,
    pub(super) guarded_load_type: Option<u32>,
    pub(super) guarded_load_x_types: [Option<u32>; 3],
    pub(super) guarded_store_type: Option<u32>,
    pub(super) guarded_store_x_types: [Option<u32>; 3],
    pub(super) flush_denormal_type: Option<u32>,
    pub(super) transcendental_type: Option<u32>,
    pub(super) legacy_mul_type: Option<u32>,
    pub(super) lds_load_type: Option<u32>,
    pub(super) lds_store_type: Option<u32>,
    pub(super) lds_subword_loads: [Option<(u32, u32)>; 4],
    pub(super) lds_subword_stores: [Option<(u32, u32)>; 2],
    pub(super) phys_subword_loads: [Option<(u32, u32)>; 4],
    pub(super) phys_wait_subword_loads: [Option<(u32, u32)>; 4],
    pub(super) phys_subword_stores: [Option<(u32, u32)>; 2],
    pub(super) rt_load_type: Option<u32>,
    pub(super) rt_load_d16_half_type: Option<u32>,
    pub(super) unaligned_wide_store_type: Option<u32>,
    pub(super) scratch_elem_ptr: Option<u32>,
    pub(super) scratch_load_type: Option<u32>,
    pub(super) scratch_store_type: Option<u32>,
    pub(super) scratch_subword_loads: [Option<(u32, u32)>; 4],
    pub(super) scratch_subword_stores: [Option<(u32, u32)>; 2],
    pub(super) rodata_var: Option<u32>,
    pub(super) rodata_elem_ptr: Option<u32>,
    pub(super) rodata_load_type: Option<u32>,
    pub(super) demote_helper_type: Option<u32>,
    pub(super) input_pointer: Option<u32>,
    pub(super) subgroup_lane_pointer: Option<u32>,
}

#[derive(Default)]
struct GuardedSiteCounts {
    buffer_load: usize,
    buffer_atomic_load: usize,
    smem_load_x4: usize,
    heap_load_dword: usize,
    heap_atomic_load_dword: usize,
    guarded_load: usize,
    guarded_load_x: [usize; 3],
    guarded_atomic_load: usize,
    guarded_atomic_load_x: [usize; 3],
    guarded_store: usize,
    guarded_store_x: [usize; 3],
    lds_load: usize,
    lds_store: usize,
    scratch_load: usize,
    scratch_store: usize,
    demote: usize,
}

impl GuardedSiteCounts {
    fn count(
        program: &Program,
        wait_loads: &std::collections::HashSet<(usize, usize)>,
        uses_exec: bool,
        efem_entry_exec: bool,
        pc_rel: &crate::spirv::pc_rel::PcRelPlan,
    ) -> Self {
        let mut c = Self::default();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let wait_load = wait_loads.contains(&(bi, ii));
                let buf_dwords = buffer_load_dwords(name) as usize;
                if buf_dwords > 0 {
                    if wait_load {
                        c.buffer_atomic_load += buf_dwords;
                    } else {
                        c.buffer_load += buf_dwords;
                    }
                    continue;
                }
                if let Some(d) = crate::spirv::pc_rel::smem_load_dwords(name) {
                    if wait_load {
                        c.heap_atomic_load_dword += d;
                    } else {
                        c.heap_load_dword += d;
                        if d == 4 {
                            c.smem_load_x4 += 1;
                        }
                    }
                    continue;
                }
                if let Some(g) = parse_global(name) {
                    let is_pc_diverted = matches!(
                        &inst.fields,
                        Fields::Flat {
                            saddr: Some(Operand::Scalar { code: saddr, .. }),
                            addr,
                            ..
                        } if pc_rel.is_pc_global_addr(inst, *saddr, addr.as_ref())
                    );
                    if !is_pc_diverted {
                        let guarded = ((uses_exec && memory_guard_needed(program, inst))
                            || efem_entry_exec)
                            || super::memory::base_only(inst);
                        match g {
                            GlobalOp::LoadDwords(d) => {
                                if !wait_load && guarded {
                                    if (2..=4).contains(&d) {
                                        c.guarded_load_x[(d - 2) as usize] += 1;
                                    } else {
                                        c.guarded_load += d as usize;
                                    }
                                }
                            }
                            GlobalOp::StoreDwords(d) => {
                                if guarded {
                                    if (2..=4).contains(&d) {
                                        c.guarded_store_x[(d - 2) as usize] += 1;
                                    } else {
                                        c.guarded_store += d as usize;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                if let Some(m) = mubuf_op(inst) {
                    let is_typed = typed_access(inst).is_some();
                    let is_pc_diverted = matches!(
                        &inst.fields,
                        Fields::Buffer {
                            rsrc: Operand::Scalar { code, .. },
                            ..
                        } if pc_rel.is_pc_smem_base(inst, *code)
                    );
                    if !is_pc_diverted {
                        match m {
                            MubufOp::LoadDwords(d) => {
                                if !is_typed && (2..=4).contains(&d) {
                                    let idx = (d - 2) as usize;
                                    if wait_load {
                                        c.guarded_atomic_load_x[idx] += 1;
                                    } else {
                                        c.guarded_load_x[idx] += 1;
                                    }
                                } else if wait_load {
                                    c.guarded_atomic_load += d as usize;
                                } else {
                                    c.guarded_load += d as usize;
                                }
                            }
                            MubufOp::StoreDwords(d) => {
                                if !is_typed && (2..=4).contains(&d) {
                                    c.guarded_store_x[(d - 2) as usize] += 1;
                                } else {
                                    c.guarded_store += d as usize;
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                if let Some(lds) = lds_access(name) {
                    if let LdsKind::Dwords(d) = lds.kind {
                        let calls = d as usize * if lds.pair { 2 } else { 1 };
                        if lds.store {
                            c.lds_store += calls;
                        } else {
                            c.lds_load += calls;
                        }
                    }
                    continue;
                }
                if let Some(is_store) = lds_addtid(name) {
                    if is_store {
                        c.lds_store += 1;
                    } else {
                        c.lds_load += 1;
                    }
                    continue;
                }
                if let Some(sc) = parse_scratch(name) {
                    match sc {
                        ScratchOp::LoadDwords(d) => c.scratch_load += d as usize,
                        ScratchOp::StoreDwords(d) => c.scratch_store += d as usize,
                        _ => {}
                    }
                    continue;
                }
                if name == "exp" {
                    c.demote += 1;
                }
            }
        }
        c
    }
}

impl StageEmit<'_> {
    pub(super) fn emit_helpers(
        &self,
        writer: &mut Writer,
        helpers: &HelperTypes,
        packed_float: bool,
    ) -> Result<(), ShaderError> {
        let sites = if self.helper_inline_policy == HelperInlinePolicy::InlineEligible {
            GuardedSiteCounts::count(
                self.program,
                self.wait_loads,
                self.uses_exec,
                self.efem_entry_exec,
                self.pc_rel,
            )
        } else {
            GuardedSiteCounts::default()
        };
        let small_branchless = self.helper_fn_control(HelperClass::SmallBranchless);
        let heavy = self.helper_fn_control(HelperClass::Heavy);
        let small_guarded =
            |n: usize| self.helper_fn_control(HelperClass::SmallGuarded { sites: n });
        let &HelperTypes {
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
            rodata_var,
            rodata_elem_ptr,
            rodata_load_type,
            demote_helper_type,
            input_pointer,
            subgroup_lane_pointer,
        } = helpers;
        let StageEmit {
            mesh,
            buffer_load: buffer_load_fn,
            buffer_atomic_load: buffer_atomic_load_fn,
            smem_load_x4: smem_load_x4_fn,
            mubuf_byte_off: mubuf_byte_off_fn,
            mubuf_bounds_fn,
            heap_load_dword: heap_load_dword_fn,
            heap_atomic_load_dword: heap_atomic_load_dword_fn,
            guarded_load: guarded_load_fn,
            guarded_load_x: guarded_load_x_fns,
            guarded_atomic_load: guarded_atomic_load_fn,
            guarded_atomic_load_x: guarded_atomic_load_x_fns,
            global_atomic_load: global_atomic_load_fn,
            global_atomic_load_x: global_atomic_load_x_fns,
            guarded_store: guarded_store_fn,
            guarded_store_x: guarded_store_x_fns,
            flush_denormal_fn,
            legacy_mul_fn,
            transcendental_fns,
            legacy_mul_product,
            u32_type,
            u64_type,
            f32_type,
            bool_type,
            vec3_type,
            void_type: void,
            value_pointer,
            zero,
            one,
            true_id,
            lds,
            lds_load,
            lds_store,
            lds_atomic_fns,
            u32_constants,
            u64_constants,
            phys_atomic_fns,
            typed_fns,
            rt_load_fns,
            rt_atomic_load_fns,
            rt_load_d16_half_fn,
            unaligned_wide_store_fn,
            scratch_array_ptr,
            scratch_load: scratch_load_fn,
            scratch_store: scratch_store_fn,
            storage: storage_ids,
            uint_storage: uint_storage_ids,
            uint_unknown_storage: uint_unknown_storage_ids,
            sint_storage: sint_storage_ids,
            uvec2_type,
            uvec4_type,
            ivec4_type,
            texel_type,
            atomic_fns,
            atomic_images: atomic_image_ids,
            atomic64_fns,
            atomic64_images: atomic64_image_ids,
            cube_resinfo_helper,
            noncube_resinfo_helpers,
            load_helpers,
            load_mip_helpers,
            image_samples,
            cube_samples,
            graphics,
            ..
        } = *self;
        let storage_coord_type = |shape: ImageShape| -> Option<u32> {
            storage_coord_type(shape, u32_type, uvec2_type, vec3_type)
        };
        if let Some(mesh) = mesh {
            let types = MeshTypes {
                void,
                u32_type,
                f32_type,
                bool_type,
                vec3_type,
                v4float: texel_type.expect("v4float for mesh"),
                input_vec3_pointer: input_pointer.expect("input pointer"),
                input_u32_pointer: subgroup_lane_pointer.expect("lane pointer"),
                constants: u32_constants,
                zero,
                f32_zero: self.f32_constants.get(&0).copied(),
                f32_one: self.f32_constants.get(&0x3F80_0000).copied(),
                true_id,
            };
            mesh.emit_helpers(writer, &types, self.helper_inline_policy);
        }
        if let (Some(function), Some(ty)) = (buffer_load_fn, buffer_load_type) {
            buffer_load_helper(
                writer,
                function,
                ty,
                small_guarded(sites.buffer_load),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
            );
        }
        if let (Some(function), Some(ty)) = (buffer_atomic_load_fn, buffer_load_type) {
            buffer_atomic_load_helper(
                writer,
                function,
                ty,
                small_guarded(sites.buffer_atomic_load),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u32_constants[&SCOPE_DEVICE],
                u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
            );
        }
        if let (Some(function), Some(ty), Some(u4_ptr), Some(u4), Some(u4_zero)) = (
            smem_load_x4_fn,
            smem_load_x4_type,
            smem_uvec4_pointer,
            uvec4_type,
            self.uvec4_zero,
        ) {
            smem_load_x4_helper(
                writer,
                function,
                ty,
                small_guarded(sites.smem_load_x4),
                u4,
                u64_type,
                bool_type,
                u4_ptr,
                u64_constants[&0],
                u4_zero,
            );
        }
        if let (Some(function), Some(ty)) = (mubuf_byte_off_fn, mubuf_byte_off_type) {
            mubuf_byte_off_helper(
                writer,
                function,
                ty,
                small_branchless,
                u32_type,
                u64_type,
                bool_type,
                u32_constants[&3],
                u32_constants[&21],
                u64_constants[&1],
                u64_constants[&2],
                u64_constants[&3],
            );
        }
        if let (Some(function), Some(ty)) = (mubuf_bounds_fn, mubuf_bounds_type) {
            mubuf_bounds_helper(
                writer,
                function,
                ty,
                small_branchless,
                u32_type,
                u64_type,
                bool_type,
                zero,
                one,
                u32_constants[&2],
                u32_constants[&3],
                u32_constants[&28],
                u64_constants[&1],
                u64_constants[&VSHARP_HALF_LIMIT],
                u64_constants[&0],
            );
        }
        if let (Some(function), Some(ty)) = (heap_load_dword_fn, heap_load_dword_type) {
            smem_heap_load_dword_helper(
                writer,
                function,
                ty,
                small_guarded(sites.heap_load_dword),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u64_constants[&4],
            );
        }
        if let (Some(function), Some(ty)) = (heap_atomic_load_dword_fn, heap_load_dword_type) {
            smem_heap_atomic_load_dword_helper(
                writer,
                function,
                ty,
                small_guarded(sites.heap_atomic_load_dword),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u64_constants[&4],
                u32_constants[&SCOPE_DEVICE],
                u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
            );
        }
        if let (Some(function), Some(ty)) = (guarded_load_fn, guarded_load_type) {
            guarded_load_helper(
                writer,
                function,
                ty,
                small_guarded(sites.guarded_load),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
            );
        }
        if let (Some(function), Some(ty)) = (guarded_atomic_load_fn, guarded_load_type) {
            guarded_atomic_load_helper(
                writer,
                function,
                ty,
                small_guarded(sites.guarded_atomic_load),
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u32_constants[&SCOPE_DEVICE],
                u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
            );
        }
        if let (Some(function), Some(ty)) = (global_atomic_load_fn, guarded_load_type) {
            global_atomic_load_helper(
                writer,
                function,
                ty,
                heavy,
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u32_constants[&3],
                u32_constants[&32],
                u64_constants[&4],
                u64_constants[&0xFFFF_FFFF_FFFF_FFFC],
                u32_constants[&SCOPE_DEVICE],
                u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
            );
        }
        if let (Some(function), Some(ty)) = (guarded_store_fn, guarded_store_type) {
            guarded_store_helper(
                writer,
                function,
                ty,
                small_guarded(sites.guarded_store),
                u32_type,
                u64_type,
                bool_type,
                void,
                value_pointer,
            );
        }
        let vec_types = [uvec2_type, Some(vec3_type), uvec4_type];
        let vec_zeros = [self.uvec2_zero, self.uvec3_zero, self.uvec4_zero];
        for i in 0..3 {
            let width = (i + 2) as u32;
            if let (Some(function), Some(ty), Some(ret_type), Some(vec_zero)) = (
                guarded_load_x_fns[i],
                guarded_load_x_types[i],
                vec_types[i],
                vec_zeros[i],
            ) {
                guarded_load_vec_helper(
                    writer,
                    width,
                    function,
                    ty,
                    small_guarded(sites.guarded_load_x[i]),
                    ret_type,
                    u32_type,
                    u64_type,
                    bool_type,
                    value_pointer,
                    u64_constants[&4],
                    vec_zero,
                );
            }
            if let (Some(function), Some(ty), Some(ret_type), Some(vec_zero)) = (
                guarded_atomic_load_x_fns[i],
                guarded_load_x_types[i],
                vec_types[i],
                vec_zeros[i],
            ) {
                guarded_atomic_load_vec_helper(
                    writer,
                    width,
                    function,
                    ty,
                    small_guarded(sites.guarded_atomic_load_x[i]),
                    ret_type,
                    u32_type,
                    u64_type,
                    bool_type,
                    value_pointer,
                    u64_constants[&4],
                    vec_zero,
                    u32_constants[&SCOPE_DEVICE],
                    u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
                );
            }
            if let (Some(function), Some(ty), Some(ret_type), Some(vec_zero)) = (
                global_atomic_load_x_fns[i],
                guarded_load_x_types[i],
                vec_types[i],
                vec_zeros[i],
            ) {
                global_atomic_load_vec_helper(
                    writer,
                    width,
                    function,
                    ty,
                    heavy,
                    ret_type,
                    u32_type,
                    u64_type,
                    bool_type,
                    value_pointer,
                    zero,
                    u32_constants[&3],
                    u32_constants[&32],
                    u64_constants[&4],
                    u64_constants[&0xFFFF_FFFF_FFFF_FFFC],
                    vec_zero,
                    u32_constants[&SCOPE_DEVICE],
                    u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
                );
            }
            if let (Some(function), Some(ty)) = (guarded_store_x_fns[i], guarded_store_x_types[i]) {
                guarded_store_vec_helper(
                    writer,
                    width,
                    function,
                    ty,
                    small_guarded(sites.guarded_store_x[i]),
                    u32_type,
                    u64_type,
                    bool_type,
                    void,
                    value_pointer,
                    u64_constants[&4],
                );
            }
        }
        if let Some(ty) = transcendental_type {
            let ids = alu::GuardIds {
                f32_type,
                u32_type,
                bool_type,
                glsl: self.glsl,
            };
            for (glsl_op, function) in (30..).zip(transcendental_fns) {
                if let Some(function) = function {
                    alu::guard_helper(
                        writer,
                        function,
                        ty,
                        small_branchless,
                        glsl_op,
                        &ids,
                        u32_constants,
                        &self.f32_constants,
                    );
                }
            }
        }
        if let (Some(function), Some(ty)) = (flush_denormal_fn, flush_denormal_type) {
            alu::flush_denormal_helper(
                writer,
                function,
                ty,
                small_branchless,
                f32_type,
                u32_type,
                bool_type,
                self.glsl,
                self.f32_constants[&MIN_NORMAL],
                u32_constants[&SIGN_BIT],
            );
        }
        if let (Some(function), Some(ty), Some(product_id)) =
            (legacy_mul_fn, legacy_mul_type, legacy_mul_product)
        {
            let f32_zero = self.hw_ftz32.then(|| self.f32_constants[&0]);
            if self.hw_ftz32 || flush_denormal_fn.is_some() {
                alu::legacy_mul_helper(
                    writer,
                    function,
                    ty,
                    small_branchless,
                    f32_type,
                    u32_type,
                    bool_type,
                    flush_denormal_fn,
                    product_id,
                    u32_constants[&ABS_MASK],
                    u32_constants.get(&MIN_NORMAL).copied(),
                    f32_zero,
                    zero,
                );
            }
        }
        if let (Some(lds), Some(function), Some(ty)) = (lds, lds_load, lds_load_type) {
            lds_load_helper(
                writer,
                function,
                ty,
                small_guarded(sites.lds_load),
                u32_type,
                bool_type,
                lds.element,
                lds.variable,
                zero,
            );
        }
        if let (Some(lds), Some(function), Some(ty)) = (lds, lds_store, lds_store_type) {
            lds_store_helper(
                writer,
                function,
                ty,
                small_guarded(sites.lds_store),
                u32_type,
                bool_type,
                void,
                lds.element,
                lds.variable,
            );
        }
        for (&atomic, &(function, ty)) in lds_atomic_fns {
            let (Some(lds), Some(scope), Some(semantics)) = (
                lds,
                u32_constants.get(&SCOPE_WORKGROUP).copied(),
                u32_constants.get(&MEMORY_SEMANTICS_RELAXED).copied(),
            ) else {
                continue;
            };
            lds_atomic_helper(
                writer,
                function,
                ty,
                heavy,
                u32_type,
                bool_type,
                lds.element,
                lds.variable,
                zero,
                scope,
                semantics,
                atomic,
            );
        }
        let make_subword_consts = || SubwordConsts {
            zero,
            one,
            three: u32_constants[&3],
            four_u64: u64_constants[&4],
            eight: u32_constants[&8],
            sixteen: u32_constants[&16],
            twenty_four: u32_constants[&24],
            mask_ff: u32_constants[&0xFF],
            mask_ffff: u32_constants[&0xFFFF],
            mask_keep_byte3: u32_constants[&0x00FF_FFFF],
            mask_keep_byte0: u32_constants[&0xFFFF_FF00],
        };
        let subword_kinds = [
            SubwordKind::U8,
            SubwordKind::I8,
            SubwordKind::U16,
            SubwordKind::I16,
        ];
        if let Some(lds) = lds {
            for (i, slot) in lds_subword_loads.iter().enumerate() {
                if let Some((function, ty)) = *slot {
                    subword_load_helper(
                        writer,
                        function,
                        ty,
                        heavy,
                        u32_type,
                        u64_type,
                        bool_type,
                        subword_kinds[i],
                        SubwordTarget::Workgroup {
                            element_pointer: lds.element,
                            array: lds.variable,
                            scope: u32_constants[&SCOPE_WORKGROUP],
                            semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                        },
                        make_subword_consts(),
                    );
                }
            }
            for (i, slot) in lds_subword_stores.iter().enumerate() {
                if let Some((function, ty)) = *slot {
                    subword_store_helper(
                        writer,
                        function,
                        ty,
                        heavy,
                        u32_type,
                        u64_type,
                        bool_type,
                        void,
                        i == 1,
                        SubwordTarget::Workgroup {
                            element_pointer: lds.element,
                            array: lds.variable,
                            scope: u32_constants[&SCOPE_WORKGROUP],
                            semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                        },
                        make_subword_consts(),
                    );
                }
            }
        }
        for (&spec, &(function, ty)) in phys_atomic_fns {
            guarded_phys_atomic_helper(
                writer,
                function,
                ty,
                heavy,
                u32_type,
                u64_type,
                bool_type,
                value_pointer,
                zero,
                u32_constants[&SCOPE_DEVICE],
                u32_constants[&MEMORY_SEMANTICS_RELAXED],
                spec,
            );
        }
        for (i, slot) in phys_subword_loads.iter().enumerate() {
            if let Some((function, ty)) = *slot {
                subword_load_helper(
                    writer,
                    function,
                    ty,
                    heavy,
                    u32_type,
                    u64_type,
                    bool_type,
                    subword_kinds[i],
                    SubwordTarget::Phys {
                        u64_type,
                        value_pointer,
                        scope: u32_constants[&SCOPE_DEVICE],
                        semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                    },
                    make_subword_consts(),
                );
            }
        }
        for (i, slot) in phys_wait_subword_loads.iter().enumerate() {
            if let Some((function, ty)) = *slot {
                subword_load_helper(
                    writer,
                    function,
                    ty,
                    heavy,
                    u32_type,
                    u64_type,
                    bool_type,
                    subword_kinds[i],
                    SubwordTarget::Phys {
                        u64_type,
                        value_pointer,
                        scope: u32_constants[&SCOPE_DEVICE],
                        semantics: u32_constants[&MEMORY_SEMANTICS_DEVICE_ACQUIRE],
                    },
                    make_subword_consts(),
                );
            }
        }
        for (i, slot) in phys_subword_stores.iter().enumerate() {
            if let Some((function, ty)) = *slot {
                subword_store_helper(
                    writer,
                    function,
                    ty,
                    heavy,
                    u32_type,
                    u64_type,
                    bool_type,
                    void,
                    i == 1,
                    SubwordTarget::Phys {
                        u64_type,
                        value_pointer,
                        scope: u32_constants[&SCOPE_DEVICE],
                        semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                    },
                    make_subword_consts(),
                );
            }
        }
        if let Some(fns) = typed_fns {
            self.typed_helpers(writer, fns, packed_float)?;
            for (loads, atomic) in [(rt_load_fns, false), (rt_atomic_load_fns, true)] {
                for (load, one) in loads.into_iter().zip([false, true]) {
                    if let (Some(function), Some(ty)) = (load, rt_load_type) {
                        self.rt_load_helper(writer, function, ty, fns, atomic, one)?;
                    }
                }
            }
            if let (Some(function), Some(ty)) = (rt_load_d16_half_fn, rt_load_d16_half_type) {
                self.rt_load_d16_half_helper(writer, function, ty)?;
            }
            if let (Some(function), Some(ty)) = (unaligned_wide_store_fn, unaligned_wide_store_type)
            {
                self.unaligned_wide_store_helper(writer, function, ty)?;
            }
        }
        if let (Some(arr_ptr), Some(elem_ptr)) = (scratch_array_ptr, scratch_elem_ptr) {
            if let (Some(function), Some(ty)) = (scratch_load_fn, scratch_load_type) {
                scratch_load_helper(
                    writer,
                    function,
                    ty,
                    small_guarded(sites.scratch_load),
                    u32_type,
                    bool_type,
                    arr_ptr,
                    elem_ptr,
                    zero,
                );
            }
            if let (Some(function), Some(ty)) = (scratch_store_fn, scratch_store_type) {
                scratch_store_helper(
                    writer,
                    function,
                    ty,
                    small_guarded(sites.scratch_store),
                    u32_type,
                    bool_type,
                    void,
                    arr_ptr,
                    elem_ptr,
                );
            }
            for (i, slot) in scratch_subword_loads.iter().enumerate() {
                if let Some((function, ty)) = *slot {
                    subword_load_helper(
                        writer,
                        function,
                        ty,
                        heavy,
                        u32_type,
                        u64_type,
                        bool_type,
                        subword_kinds[i],
                        SubwordTarget::Function {
                            array_pointer: arr_ptr,
                            element_pointer: elem_ptr,
                        },
                        make_subword_consts(),
                    );
                }
            }
            for (i, slot) in scratch_subword_stores.iter().enumerate() {
                if let Some((function, ty)) = *slot {
                    subword_store_helper(
                        writer,
                        function,
                        ty,
                        heavy,
                        u32_type,
                        u64_type,
                        bool_type,
                        void,
                        i == 1,
                        SubwordTarget::Function {
                            array_pointer: arr_ptr,
                            element_pointer: elem_ptr,
                        },
                        make_subword_consts(),
                    );
                }
            }
        }
        for (i, storage) in storage_ids.into_iter().enumerate() {
            let coord_type = storage_coord_type(ImageShape::ALL[i]);
            if let (Some(storage), Some(coord), Some(texel)) = (storage, coord_type, texel_type)
                && let Some(store) = storage.store
            {
                image_store_helper(
                    writer,
                    store.function,
                    store.function_type,
                    heavy,
                    u32_type,
                    coord,
                    texel,
                    bool_type,
                    void,
                    storage.image,
                    storage.element,
                    storage.variable,
                    store.slot_param,
                    store.loaded_image,
                );
            }
            if let (Some(storage), Some(coord), Some(texel)) =
                (uint_storage_ids[i], coord_type, uvec4_type)
                && let Some(store) = storage.store
            {
                image_store_helper(
                    writer,
                    store.function,
                    store.function_type,
                    heavy,
                    u32_type,
                    coord,
                    texel,
                    bool_type,
                    void,
                    storage.image,
                    storage.element,
                    storage.variable,
                    store.slot_param,
                    store.loaded_image,
                );
            }
            if let (Some(storage), Some(coord), Some(texel)) =
                (uint_unknown_storage_ids[i], coord_type, uvec4_type)
                && let Some(store) = storage.store
            {
                image_store_helper(
                    writer,
                    store.function,
                    store.function_type,
                    heavy,
                    u32_type,
                    coord,
                    texel,
                    bool_type,
                    void,
                    storage.image,
                    storage.element,
                    storage.variable,
                    store.slot_param,
                    store.loaded_image,
                );
            }
            if let (Some(storage), Some(coord), Some(texel)) =
                (sint_storage_ids[i], coord_type, ivec4_type)
                && let Some(store) = storage.store
            {
                image_store_helper(
                    writer,
                    store.function,
                    store.function_type,
                    heavy,
                    u32_type,
                    coord,
                    texel,
                    bool_type,
                    void,
                    storage.image,
                    storage.element,
                    storage.variable,
                    store.slot_param,
                    store.loaded_image,
                );
            }
        }
        for (&(shape_idx, op), &func) in atomic_fns {
            let shape = ImageShape::ALL[shape_idx];
            let coord_type = storage_coord_type(shape).expect("coord type");
            let img = atomic_image_ids[shape_idx].expect("atomic storage image");
            match op {
                ImageAtomicOp::Direct(spirv_op) => image_atomic_helper(
                    writer,
                    func.function,
                    func.function_type,
                    heavy,
                    u32_type,
                    u32_type,
                    coord_type,
                    bool_type,
                    img.element,
                    img.texel_ptr,
                    img.variable,
                    func.slot_param,
                    func.element_id,
                    zero,
                    zero,
                    u32_constants[&SCOPE_DEVICE],
                    u32_constants[&MEMORY_SEMANTICS_RELAXED],
                    spirv_op,
                    func.compare_exchange,
                ),
                ImageAtomicOp::Cas(cas_op) => image::emit_image_cas_atomic_helper(
                    writer,
                    func.function,
                    func.function_type,
                    heavy,
                    u32_type,
                    u32_type,
                    coord_type,
                    bool_type,
                    img.element,
                    img.texel_ptr,
                    img.variable,
                    func.slot_param,
                    func.element_id,
                    image::CasAtomicConsts {
                        zero_sample: zero,
                        zero,
                        one,
                        scope: u32_constants[&SCOPE_DEVICE],
                        semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                        float_bits: op.is_float_cas().then(|| {
                            (
                                u32_constants[&ABS_MASK],
                                u32_constants[&INF_BITS],
                                u32_constants[&SIGN_BIT],
                            )
                        }),
                    },
                    cas_op,
                ),
            }
        }
        for (&(shape_idx, op), &func) in atomic64_fns {
            let shape = ImageShape::ALL[shape_idx];
            let coord_type = storage_coord_type(shape).expect("coord type");
            let img = atomic64_image_ids[shape_idx].expect("atomic64 storage image");
            match op {
                ImageAtomicOp::Direct(spirv_op) => image_atomic_helper(
                    writer,
                    func.function,
                    func.function_type,
                    heavy,
                    u32_type,
                    u64_type,
                    coord_type,
                    bool_type,
                    img.element,
                    img.texel_ptr,
                    img.variable,
                    func.slot_param,
                    func.element_id,
                    zero,
                    u64_constants[&0],
                    u32_constants[&SCOPE_DEVICE],
                    u32_constants[&MEMORY_SEMANTICS_RELAXED],
                    spirv_op,
                    func.compare_exchange,
                ),
                ImageAtomicOp::Cas(cas_op) => image::emit_image_cas_atomic_helper(
                    writer,
                    func.function,
                    func.function_type,
                    heavy,
                    u32_type,
                    u64_type,
                    coord_type,
                    bool_type,
                    img.element,
                    img.texel_ptr,
                    img.variable,
                    func.slot_param,
                    func.element_id,
                    image::CasAtomicConsts {
                        zero_sample: zero,
                        zero: u64_constants[&0],
                        one: u64_constants[&1],
                        scope: u32_constants[&SCOPE_DEVICE],
                        semantics: u32_constants[&MEMORY_SEMANTICS_RELAXED],
                        float_bits: op.is_float_cas().then(|| {
                            (
                                u64_constants[&0x7FFF_FFFF_FFFF_FFFF],
                                u64_constants[&0x7FF0_0000_0000_0000],
                                u64_constants[&0x8000_0000_0000_0000],
                            )
                        }),
                    },
                    cas_op,
                ),
            }
        }
        if let Some(helper) = cube_resinfo_helper {
            self.emit_cube_resinfo_helper(writer, helper)?;
        }
        for (i, helper_opt) in noncube_resinfo_helpers.iter().enumerate() {
            if let Some(helper) = *helper_opt {
                self.emit_noncube_resinfo_helper(writer, ImageShape::ALL[i], helper)?;
            }
        }
        for (i, helper_opt) in load_helpers.iter().enumerate() {
            if let Some(helper) = *helper_opt {
                self.emit_load_helper(writer, ImageShape::ALL[i], helper)?;
            }
        }
        for (i, helper_opt) in load_mip_helpers.iter().enumerate() {
            if let Some(helper) = *helper_opt {
                self.emit_load_mip_helper(writer, ImageShape::ALL[i], helper)?;
            }
        }
        for (&key, &sample) in image_samples {
            self.emit_noncube_sample_helper(writer, key, sample)?;
        }
        for (&key, &sample) in cube_samples {
            self.emit_cube_sample_helper(writer, key, sample)?;
        }
        if let (Some(function), Some(ty)) = (graphics.demote_helper, demote_helper_type) {
            emit_demote_helper(
                writer,
                function,
                ty,
                small_guarded(sites.demote),
                void,
                bool_type,
            );
        }
        if let (Some(var), Some(elem_ptr), Some(function), Some(ty)) = (
            rodata_var,
            rodata_elem_ptr,
            self.rodata_load,
            rodata_load_type,
        ) {
            let span = self.pc_rel.rodata_span().expect("rodata span");
            super::pc_rel::rodata_load_helper(
                writer,
                function,
                ty,
                small_branchless,
                u32_type,
                u64_type,
                bool_type,
                elem_ptr,
                var,
                zero,
                u64_constants[&u64::from(span.0)],
                u64_constants[&2],
            );
        }
        if let (Some(helper), Some(spec)) = (self.bvh_helper, self.bvh_spec) {
            if let Some(va_hook) = helper.va_hook {
                self.emit_bvh_va_hook(writer, va_hook);
            }
            self.emit_bvh_helper(writer, helper, spec)?;
            if let Some(samples) = helper.samples {
                self.emit_bvh_sample(writer, samples, spec);
            }
        }
        if let Some(report) = self.loop_limit.as_ref().and_then(|l| l.report) {
            self.emit_loop_limit_report_helper(writer, report);
        }
        self.emit_readfirstlane_helpers(writer)?;
        Ok(())
    }
}
