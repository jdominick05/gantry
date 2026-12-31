use super::*;

pub(super) struct ReservedHeader {
    pub(super) slots: HashMap<Value, u32>,
    pub(super) mesh: Option<MeshEmit>,
    pub(super) uses_typed_image: [bool; ImageShape::COUNT],
    pub(super) uses_image_load: [bool; ImageShape::COUNT],
    pub(super) uses_load_mip: [bool; ImageShape::COUNT],
    pub(super) uses_noncube_resinfo: [bool; ImageShape::COUNT],
    pub(super) uses_sample: [bool; ImageShape::COUNT],
    pub(super) image_sample_sites: BTreeMap<(usize, usize), SampleHelperKey>,
    pub(super) image_samples: BTreeMap<SampleHelperKey, SampleIds>,
    pub(super) uses_storage: [bool; ImageShape::COUNT],
    pub(super) cube_sample_sites: BTreeMap<(usize, usize), CubeSampleHelperKey>,
    pub(super) cube_samples: BTreeMap<CubeSampleHelperKey, CubeSampleIds>,
    pub(super) uses_image_query: bool,
    pub(super) uses_v2float_grad: bool,
    pub(super) uses_gather: bool,
    pub(super) const_offsets: BTreeMap<(usize, usize), [i32; 3]>,
    pub(super) i32_set: BTreeSet<i32>,
    pub(super) ivec2_set: BTreeSet<[i32; 2]>,
    pub(super) ivec3_set: BTreeSet<[i32; 3]>,
    pub(super) cube_resinfo_helper: Option<CubeResinfoHelperIds>,
    pub(super) noncube_resinfo_helpers: [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT],
    pub(super) load_helpers: [Option<LoadHelperIds>; ImageShape::COUNT],
    pub(super) load_mip_helpers: [Option<LoadMipHelperIds>; ImageShape::COUNT],
    pub(super) images_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) uint_images_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) sint_images_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) samplers: Option<u32>,
    pub(super) storage_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) uint_unknown_storage_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) sint_storage_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    pub(super) uint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    pub(super) uint_unknown_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    pub(super) sint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    pub(super) atomic_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) atomic_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    pub(super) atomic64_vars: [Option<u32>; ImageShape::COUNT],
    pub(super) atomic64_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    pub(super) legacy_mads: BTreeMap<(usize, usize), (Option<u32>, u32)>,
    pub(super) legacy_mul_product: Option<u32>,
    pub(super) legacy_products: BTreeMap<(usize, usize), u32>,
    pub(super) bvh_no_contraction: Option<bvh::BvhNoContractionIds>,
    pub(super) bvh_va_hook_fn: Option<u32>,
    pub(super) bvh_sample_state_var: Option<u32>,
    /// The private count of node tests, under [`BvhCallLimit`].
    pub(super) bvh_calls_var: Option<u32>,
    /// The private count of loop iterations, under the loop bound.
    pub(super) bvh_loop_var: Option<u32>,
    pub(super) decorated_slot_ids: BTreeSet<u32>,
    pub(super) ids: HeaderIds,
}

pub(super) fn reserve_and_write_header(
    writer: &mut Writer,
    program: &Program,
    config: StageConfig,
    setup: &mut PreparedStage,
) -> ReservedHeader {
    let slots = allocate_slots(program, writer);
    setup.graphics.reserve_ids(writer);
    if !setup.graphics.per_vertex_live.is_empty() {
        setup
            .live
            .extend(setup.graphics.per_vertex_live.iter().copied());
        let mut changed = true;
        while changed {
            changed = false;
            for block in &program.blocks {
                for phi in &block.phis {
                    if setup.live.contains(&phi.value) {
                        for &arg in &phi.args {
                            changed |= setup.live.insert(arg);
                        }
                    }
                }
            }
        }
    }
    let mesh = setup
        .mesh_plan
        .take()
        .map(|plan| MeshEmit::reserve(plan, writer));
    let stage = setup.stage;
    let const_u32 = &setup.const_u32;

    // RFC 0005: an `image_load` makes the module declare the fixed texture set.
    // Each load gets one id for its loaded image descriptor, decorated
    // `NonUniform`. The T# word 0 id is decorated as well: the specification
    // only needs the consumed image, but older drivers relied on the index
    // decoration too and it is redundant, not wrong.
    // `split_irreducible` clones a block and leaves its instructions'
    // `machine.offset` shared with the original, so the site is the block and
    // instruction index, not the offset.
    let mut uses_load = [false; ImageShape::COUNT];
    let mut uses_typed_image = [false; ImageShape::COUNT];
    let mut uses_image_load = [false; ImageShape::COUNT];
    let mut image_load_slots: BTreeSet<u32> = BTreeSet::new();
    let mut uses_load_mip = [false; ImageShape::COUNT];
    let mut load_mip_slots: BTreeSet<u32> = BTreeSet::new();
    let mut uses_noncube_resinfo = [false; ImageShape::COUNT];
    let mut noncube_resinfo_slots: BTreeSet<u32> = BTreeSet::new();
    let mut uses_sample = [false; ImageShape::COUNT];
    let mut image_sample_sites: BTreeMap<(usize, usize), SampleHelperKey> = BTreeMap::new();
    let mut image_samples: BTreeMap<SampleHelperKey, SampleIds> = BTreeMap::new();
    let mut sample_texture_slots: BTreeSet<u32> = BTreeSet::new();
    let mut sample_sampler_slots: BTreeSet<u32> = BTreeSet::new();
    let mut uses_storage = [false; ImageShape::COUNT];
    let mut uses_storage_read = [false; ImageShape::COUNT];
    let mut uses_storage_write = [false; ImageShape::COUNT];
    let mut uses_atomic = [false; ImageShape::COUNT];
    let mut uses_atomic64 = [false; ImageShape::COUNT];
    let mut storage_slots: BTreeSet<u32> = BTreeSet::new();
    let mut atomic_ops: BTreeMap<(usize, ImageAtomicOp), ImageAtomicSpec> = BTreeMap::new();
    let mut atomic64_ops: BTreeMap<(usize, ImageAtomicOp), ImageAtomicSpec> = BTreeMap::new();
    let mut cube_resinfo_sites: BTreeMap<(usize, usize), Option<u32>> = BTreeMap::new();
    let mut cube_sample_sites: BTreeMap<(usize, usize), CubeSampleHelperKey> = BTreeMap::new();
    let mut cube_samples: BTreeMap<CubeSampleHelperKey, CubeSampleIds> = BTreeMap::new();
    let mut uses_image_query = false;
    let mut uses_min_lod = false;
    let mut uses_v2float_grad = false;
    let mut uses_gather = false;
    let mut const_offsets: BTreeMap<(usize, usize), [i32; 3]> = BTreeMap::new();
    let mut i32_set: BTreeSet<i32> = BTreeSet::new();
    if setup.graphics.uses_i32_output {
        i32_set.insert(0);
    }
    let mut ivec2_set: BTreeSet<[i32; 2]> = BTreeSet::new();
    let mut ivec3_set: BTreeSet<[i32; 3]> = BTreeSet::new();

    for (block_index, block) in program.blocks.iter().enumerate() {
        for (inst_index, inst) in block.insts.iter().enumerate() {
            let Some(mimg) = parse_mimg(inst.name()) else {
                continue;
            };
            let Fields::Image {
                addr,
                rsrc,
                sampler,
                dmask,
                dim,
                unorm,
                a16,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let is_cube = u32::from(*dim) == IMAGE_DIM_CUBE;
            if is_cube && !mimg.allows_cube() {
                continue;
            }
            let shape_opt = if is_cube {
                None
            } else {
                ImageShape::from_mimg_dim(*dim)
            };
            if !is_cube && shape_opt.is_none() {
                continue;
            }
            if let MimgOp::Gather4(mods) = mimg {
                let gather_shape = if is_cube {
                    Some(ImageShape::Cube)
                } else {
                    shape_opt.filter(|s| matches!(s, ImageShape::D2 | ImageShape::D2Array))
                };
                let lod_const_zero = gather_shape.is_some_and(|s| {
                    mods.lod
                        && !mods.bias
                        && !mods.clamp
                        && super::image::gather4_lod_is_const_zero(inst, s, mods, *a16, const_u32)
                });
                let gather4_4tap = gather_shape.is_some_and(|s| {
                    !is_cube && super::image::gather4_needs_4tap(inst, s, mods, *a16, const_u32)
                });
                if mods.bias
                    || mods.clamp
                    || (mods.lod && !lod_const_zero && !gather4_4tap)
                    || (stage == Stage::Fragment && !mods.lod && !mods.lod_zero)
                    || (is_cube && mods.offset)
                    || gather_shape.is_none()
                {
                    continue;
                }
            }
            if matches!(mimg, MimgOp::Sample(m) if m.compare) && shape_opt == Some(ImageShape::D3) {
                continue;
            }
            let rsrc_slot = match rsrc {
                Operand::Scalar { code, .. } => inst
                    .read(Reg::S(*code))
                    .and_then(|value| slots.get(&value).copied()),
                _ => None,
            };
            let sampler_slot = if setup
                .static_sampler_sites
                .contains_key(&(block_index, inst_index))
            {
                None
            } else {
                match sampler {
                    Some(Operand::Scalar { code, .. }) => inst
                        .read(Reg::S(*code))
                        .and_then(|value| slots.get(&value).copied()),
                    _ => None,
                }
            };

            match mimg {
                MimgOp::Load { mip: false } => {
                    let shape = shape_opt.expect("non-cube load");
                    uses_load[shape.index()] = true;
                    uses_typed_image[shape.index()] = true;
                    uses_image_load[shape.index()] = true;
                    if shape.is_storage_supported() {
                        uses_storage[shape.index()] = true;
                        uses_storage_read[shape.index()] = true;
                    }
                    if let Some(slot) = rsrc_slot {
                        image_load_slots.insert(slot);
                    }
                }
                MimgOp::Load { mip: true } => {
                    let shape = shape_opt.expect("non-cube load_mip");
                    uses_load[shape.index()] = true;
                    uses_typed_image[shape.index()] = true;
                    uses_load_mip[shape.index()] = true;
                    uses_image_query = true;
                    if shape.is_storage_supported() {
                        uses_storage[shape.index()] = true;
                        uses_storage_read[shape.index()] = true;
                    }
                    if let Some(slot) = rsrc_slot {
                        load_mip_slots.insert(slot);
                    }
                }
                MimgOp::GetResinfo => {
                    uses_image_query = true;
                    if is_cube {
                        uses_load[ImageShape::Cube.index()] = true;
                        uses_load[ImageShape::CubeArray.index()] = true;
                        uses_typed_image[ImageShape::Cube.index()] = true;
                        uses_typed_image[ImageShape::CubeArray.index()] = true;
                        cube_resinfo_sites.insert((block_index, inst_index), rsrc_slot);
                    } else {
                        let shape = shape_opt.expect("non-cube resinfo");
                        uses_load[shape.index()] = true;
                        uses_typed_image[shape.index()] = true;
                        uses_noncube_resinfo[shape.index()] = true;
                        if shape.is_storage_supported() {
                            uses_storage[shape.index()] = true;
                        }
                        if let Some(slot) = rsrc_slot {
                            noncube_resinfo_slots.insert(slot);
                        }
                    }
                }
                MimgOp::Store { .. } => {
                    let shape = shape_opt.expect("non-cube store");
                    uses_storage[shape.index()] = true;
                    uses_storage_write[shape.index()] = true;
                    if let Some(slot) = rsrc_slot {
                        storage_slots.insert(slot);
                    }
                }
                MimgOp::Atomic(spec) => {
                    let shape = shape_opt.expect("non-cube atomic");
                    let wide = (!spec.compare_exchange && *dmask == 0x3)
                        || (spec.compare_exchange && *dmask == 0xF);
                    if wide {
                        uses_atomic64[shape.index()] = true;
                        atomic64_ops.insert((shape.index(), spec.op), spec);
                        if let Operand::Scalar { code, .. } = rsrc
                            && let Some(slot64) = code
                                .checked_add(7)
                                .and_then(|c| inst.read(Reg::S(c)))
                                .and_then(|v| slots.get(&v).copied())
                        {
                            storage_slots.insert(slot64);
                        }
                    } else {
                        uses_atomic[shape.index()] = true;
                        atomic_ops.insert((shape.index(), spec.op), spec);
                    }
                    if let Some(slot) = rsrc_slot {
                        storage_slots.insert(slot);
                    }
                }
                MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_) => {
                    if is_cube && *unorm {
                        continue;
                    }
                    let gather4_4tap = matches!(
                        mimg,
                        MimgOp::Gather4(mods)
                            if !is_cube
                                && shape_opt.is_some_and(|s| {
                                    super::image::gather4_needs_4tap(
                                        inst,
                                        s,
                                        mods,
                                        *a16,
                                        const_u32,
                                    )
                                })
                    );
                    if matches!(mimg, MimgOp::GetLod) || (!is_cube && *unorm) || gather4_4tap {
                        uses_image_query = true;
                    }
                    if let MimgOp::Sample(mods) = mimg {
                        if mods.clamp {
                            uses_min_lod = true;
                        }
                        if mods.grad
                            && let Some(shape) = shape_opt
                            && shape.grad_components() == 2
                        {
                            uses_v2float_grad = true;
                        }
                    }
                    if let MimgOp::Gather4(mods) = mimg
                        && !mods.compare
                        && !gather4_4tap
                    {
                        uses_gather = true;
                        i32_set.extend(0..4);
                    }
                    let mods_opt = match mimg {
                        MimgOp::Sample(m) | MimgOp::Gather4(m) => Some(m),
                        _ => None,
                    };
                    if !is_cube
                        && !gather4_4tap
                        && let Some(mods) = mods_opt
                        && mods.offset
                    {
                        let shape = shape_opt.expect("non-cube offset");
                        let off_comps = shape.offset_components();
                        let const_word = addr.first().and_then(|op| {
                            if let Operand::Vector { reg, .. } = *op {
                                inst.read(Reg::V(reg))
                                    .and_then(|v| const_u32.get(&v).copied())
                            } else {
                                None
                            }
                        });
                        if let Some(word) = const_word {
                            let xyz = super::image::decode_const_image_offset(word);
                            const_offsets.insert((block_index, inst_index), xyz);
                            match off_comps {
                                1 => {
                                    i32_set.insert(xyz[0]);
                                }
                                2 => {
                                    i32_set.insert(xyz[0]);
                                    i32_set.insert(xyz[1]);
                                    ivec2_set.insert([xyz[0], xyz[1]]);
                                }
                                3 => {
                                    i32_set.extend(xyz);
                                    ivec3_set.insert(xyz);
                                }
                                _ => {}
                            }
                        }
                    }

                    let is_compare = matches!(
                        mimg,
                        MimgOp::Sample(m) | MimgOp::Gather4(m) if m.compare
                    );
                    let gather_comp = if matches!(mimg, MimgOp::Gather4(m) if !m.compare) {
                        // An empty `dmask` is refused where the site is
                        // emitted; the helper still needs a component.
                        dmask.trailing_zeros().min(3) as i32
                    } else {
                        0
                    };
                    let is_gather_g =
                        matches!(mimg, MimgOp::Gather4(m) if !m.compare) && gather_comp == 1;
                    if is_cube {
                        uses_sample[ImageShape::Cube.index()] = true;
                        uses_sample[ImageShape::CubeArray.index()] = true;
                        uses_load[ImageShape::Cube.index()] = true;
                        uses_load[ImageShape::CubeArray.index()] = true;
                        uses_typed_image[ImageShape::Cube.index()] = true;
                        uses_typed_image[ImageShape::CubeArray.index()] = true;
                        if let Some(slot) = rsrc_slot {
                            sample_texture_slots.insert(slot);
                        }
                        if let Some(slot) = sampler_slot {
                            sample_sampler_slots.insert(slot);
                        }
                        let key = CubeSampleHelperKey {
                            op: mimg.helper_key(),
                            gather_comp,
                        };
                        cube_sample_sites.insert((block_index, inst_index), key);
                        cube_samples.entry(key).or_insert_with(|| CubeSampleIds {
                            function: writer.id(),
                            function_type: writer.id(),
                            slot_param: writer.id(),
                            sampler_param: writer.id(),
                            cube_image: writer.id(),
                            uint_cube_image: (!is_compare).then(|| writer.id()),
                            sint_cube_image: (!is_compare).then(|| writer.id()),
                            cube_sampler: writer.id(),
                            cube_sampled: writer.id(),
                            uint_cube_sampled: (!is_compare).then(|| writer.id()),
                            stencil_cube_sampled: is_gather_g.then(|| writer.id()),
                            sint_cube_sampled: (!is_compare).then(|| writer.id()),
                            arr_image: writer.id(),
                            uint_arr_image: (!is_compare).then(|| writer.id()),
                            sint_arr_image: (!is_compare).then(|| writer.id()),
                            arr_sampler: writer.id(),
                            arr_sampled: writer.id(),
                            uint_arr_sampled: (!is_compare).then(|| writer.id()),
                            stencil_arr_sampled: is_gather_g.then(|| writer.id()),
                            sint_arr_sampled: (!is_compare).then(|| writer.id()),
                        });
                    } else if matches!(rsrc, Operand::Scalar { .. }) && sampler.is_some() {
                        let shape = shape_opt.expect("non-cube sample");
                        uses_sample[shape.index()] = true;
                        uses_load[shape.index()] = true;
                        uses_typed_image[shape.index()] = true;
                        if let Some(slot) = rsrc_slot {
                            sample_texture_slots.insert(slot);
                        }
                        if let Some(slot) = sampler_slot {
                            sample_sampler_slots.insert(slot);
                        }
                        let const_off = if !gather4_4tap
                            && let Some(mods) = mods_opt
                            && mods.offset
                            && let Some(&xyz) = const_offsets.get(&(block_index, inst_index))
                        {
                            let off_comps = shape.offset_components();
                            xyz[..usize::from(off_comps)]
                                .iter()
                                .all(|&c| (-8..=7).contains(&c))
                                .then(|| {
                                    let mut masked = [0i32; 3];
                                    masked[..usize::from(off_comps)]
                                        .copy_from_slice(&xyz[..usize::from(off_comps)]);
                                    masked
                                })
                        } else {
                            None
                        };
                        let key = SampleHelperKey {
                            shape,
                            op: mimg.helper_key(),
                            gather4_4tap,
                            gather_comp,
                            unorm: *unorm,
                            const_off,
                        };
                        image_sample_sites.insert((block_index, inst_index), key);
                        image_samples.entry(key).or_insert_with(|| SampleIds {
                            function: writer.id(),
                            function_type: writer.id(),
                            slot_param: writer.id(),
                            sampler_param: writer.id(),
                            image: writer.id(),
                            uint_image: (!is_compare).then(|| writer.id()),
                            sint_image: (!is_compare).then(|| writer.id()),
                            sampler: writer.id(),
                            sampled: writer.id(),
                            uint_sampled: (!is_compare).then(|| writer.id()),
                            stencil_gather_sampled: is_gather_g.then(|| writer.id()),
                            sint_sampled: (!is_compare).then(|| writer.id()),
                        });
                    }
                }
            }
        }
    }
    let cube_resinfo_helper = (!cube_resinfo_sites.is_empty()).then(|| CubeResinfoHelperIds {
        function: writer.id(),
        function_type: writer.id(),
        slot_param: writer.id(),
        cube_image: writer.id(),
        uint_cube_image: writer.id(),
        sint_cube_image: writer.id(),
        arr_image: writer.id(),
        uint_arr_image: writer.id(),
        sint_arr_image: writer.id(),
    });
    fn alloc_storage_helper_images(writer: &mut Writer, i: usize) -> Option<StorageHelperImageIds> {
        ImageShape::ALL[i]
            .is_storage_supported()
            .then(|| StorageHelperImageIds {
                float_image: writer.id(),
                r32ui_image: writer.id(),
                uint_unknown_image: writer.id(),
                sint_image: writer.id(),
            })
    }
    let noncube_resinfo_helpers: [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            uses_noncube_resinfo[i].then(|| NonCubeResinfoHelperIds {
                function: writer.id(),
                function_type: writer.id(),
                slot_param: writer.id(),
                float_image: writer.id(),
                uint_image: writer.id(),
                sint_image: writer.id(),
                storage: alloc_storage_helper_images(writer, i),
            })
        });
    let load_helpers: [Option<LoadHelperIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        uses_image_load[i].then(|| LoadHelperIds {
            function: writer.id(),
            function_type: writer.id(),
            slot_param: writer.id(),
            float_image: writer.id(),
            uint_image: writer.id(),
            sint_image: writer.id(),
            storage: alloc_storage_helper_images(writer, i),
        })
    });
    let load_mip_helpers: [Option<LoadMipHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            uses_load_mip[i].then(|| LoadMipHelperIds {
                function: writer.id(),
                function_type: writer.id(),
                slot_param: writer.id(),
                float_image: writer.id(),
                uint_image: writer.id(),
                sint_image: writer.id(),
                storage: alloc_storage_helper_images(writer, i),
            })
        });
    let images_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| (uses_load[i] || uses_sample[i]).then(|| writer.id()));
    let uint_images_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_typed_image[i].then(|| writer.id()));
    let sint_images_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_typed_image[i].then(|| writer.id()));
    let samplers = uses_sample.iter().any(|&on| on).then(|| writer.id());
    let storage_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_storage[i].then(|| writer.id()));
    let uint_unknown_storage_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_storage[i].then(|| writer.id()));
    let sint_storage_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_storage[i].then(|| writer.id()));
    let storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT] = std::array::from_fn(|i| {
        uses_storage_write[i].then(|| StorageHelperIds {
            function: writer.id(),
            slot_param: writer.id(),
            loaded_image: writer.id(),
        })
    });
    let uint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            uses_storage_write[i].then(|| StorageHelperIds {
                function: writer.id(),
                slot_param: writer.id(),
                loaded_image: writer.id(),
            })
        });
    let uint_unknown_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            uses_storage_write[i].then(|| StorageHelperIds {
                function: writer.id(),
                slot_param: writer.id(),
                loaded_image: writer.id(),
            })
        });
    let sint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT] =
        std::array::from_fn(|i| {
            uses_storage_write[i].then(|| StorageHelperIds {
                function: writer.id(),
                slot_param: writer.id(),
                loaded_image: writer.id(),
            })
        });
    let atomic_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| (uses_storage[i] || uses_atomic[i]).then(|| writer.id()));
    let atomic_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds> = atomic_ops
        .into_iter()
        .map(|((shape_idx, op), spec)| {
            (
                (shape_idx, op),
                AtomicImageFnIds {
                    function: writer.id(),
                    function_type: writer.id(),
                    slot_param: writer.id(),
                    element_id: writer.id(),
                    compare_exchange: spec.compare_exchange,
                },
            )
        })
        .collect();
    let atomic64_vars: [Option<u32>; ImageShape::COUNT] =
        std::array::from_fn(|i| uses_atomic64[i].then(|| writer.id()));
    let atomic64_fns: BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds> = atomic64_ops
        .into_iter()
        .map(|((shape_idx, op), spec)| {
            (
                (shape_idx, op),
                AtomicImageFnIds {
                    function: writer.id(),
                    function_type: writer.id(),
                    slot_param: writer.id(),
                    element_id: writer.id(),
                    compare_exchange: spec.compare_exchange,
                },
            )
        })
        .collect();

    // The legacy multiply-add (`v_mad_f32`, `v_mac_f32`) is two arithmetic
    // instructions - a rounded product and an add - and both are decorated
    // `NoContraction` so a driver cannot fuse them back into one rounding.
    // When `v_mul_legacy_f32` is present, the shared `legacy_mul` helper owns
    // a single `NoContraction` product id.
    // The ids are reserved here, before the annotation section, because that
    // section precedes the function body.
    let mut legacy_mul_product: Option<u32> = None;
    let mut legacy_mads: BTreeMap<(usize, usize), (Option<u32>, u32)> = BTreeMap::new();
    // The products of multiplies written at their site (hardware FTZ, known operands).
    let mut legacy_products: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for (block_index, block) in program.blocks.iter().enumerate() {
        for (inst_index, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if alu::uses_legacy_mul(name) {
                let known = setup.hw_ftz32.then(|| alu::known_operands(inst));
                match known.unwrap_or(alu::KnownOperands::Nothing) {
                    alu::KnownOperands::Nothing => {
                        legacy_mul_product.get_or_insert_with(|| writer.id());
                    }
                    known if known.has_product() => {
                        legacy_products.insert((block_index, inst_index), writer.id());
                    }
                    _ => {}
                }
            }
            if !matches!(
                name,
                "v_mad_f32" | "v_mac_f32" | "v_madmk_f32" | "v_madak_f32"
            ) {
                continue;
            }
            legacy_mads.insert((block_index, inst_index), (Some(writer.id()), writer.id()));
        }
    }

    let bvh_no_contraction = setup.bvh_spec.map(|spec| {
        let box_first = std::array::from_fn(|_| writer.id());
        let tri = std::array::from_fn(|_| writer.id());
        let box_unrolled = (setup.bvh_float_mode == BvhFloatMode::NativeFloatPreserve
            && bvh::box_uses_vec4_loads(spec, setup.bvh_address_mode))
        .then(|| std::array::from_fn(|_| writer.id()));
        bvh::BvhNoContractionIds {
            box_first,
            tri,
            box_unrolled,
        }
    });
    let bvh_va_hook_fn = (setup.bvh_spec.is_some()
        && setup.bvh_address_mode == BvhAddressMode::GuestVaHook)
        .then(|| writer.id());
    let bvh_sample_state_var = setup.bvh_ray_samples.map(|_| writer.id());
    let bvh_calls_var = setup.bvh_call_limit.map(|_| writer.id());
    let bvh_loop_var = setup.bvh_loop_limit.as_ref().map(|_| writer.id());
    let bvh_native_float_preserve =
        setup.bvh_spec.is_some() && setup.bvh_float_mode == BvhFloatMode::NativeFloatPreserve;

    let ids = write_header(
        writer,
        &setup.push_members,
        config,
        HeaderDeclarations {
            wave_decision: setup.wave_decision,
            int_mask_ballot: setup.int_mask.ballot,
            dpp_ballot: setup.dpp_ballot,
            uses_lane_id: setup.uses_lane_id,
            needs_helper_inv: setup.needs_helper_inv,
            uses_runtime_format: setup.uses_runtime_format,
            uses_rodata: setup.pc_rel.rodata_span().is_some(),
            // Only a DPP that emits a shuffle declares the shuffle
            // capability (a pixel quad_perm-only module emits quad ops).
            uses_dpp: setup.uses_ds_shuffle || setup.uses_dpp_shuffle || setup.uses_permlane,
            uses_lds: setup.uses_lds,
            uses_group_id: !setup.group_ids.is_empty(),
            uses_quad_wqm: setup.wqm.uses_quad_wqm
                || setup.dpp_quad
                || setup.uses_quad_any
                || setup.uses_quad_readfirstlane
                || setup.wave_reduce.needs_quad_cap(),
            uses_subgroup_vote: setup.uses_subgroup_vote,
            uses_wave_reduction: setup.uses_wave_reduction,
            uses_image_query,
            uses_min_lod,
            uses_f64: setup.uses_f64,
            uses_dot: setup.uses_dot,
            has_storage_read: uses_storage_read.iter().any(|&on| on),
            has_storage_write: uses_storage_write.iter().any(|&on| on),
            images: images_vars,
            uint_images: uint_images_vars,
            sint_images: sint_images_vars,
            samplers,
            storage: storage_vars,
            uint_unknown_storage: uint_unknown_storage_vars,
            sint_storage: sint_storage_vars,
            storage_helpers,
            uint_storage_helpers,
            uint_unknown_storage_helpers,
            sint_storage_helpers,
            atomic_vars,
            atomic_fns: &atomic_fns,
            atomic64_vars,
            atomic64_fns: &atomic64_fns,
            cube_resinfo_helper,
            cube_resinfo_slots: &cube_resinfo_sites,
            noncube_resinfo_helpers: &noncube_resinfo_helpers,
            noncube_resinfo_slots: &noncube_resinfo_slots,
            load_helpers: &load_helpers,
            image_load_slots: &image_load_slots,
            load_mip_helpers: &load_mip_helpers,
            load_mip_slots: &load_mip_slots,
            cube_samples: &cube_samples,
            image_samples: &image_samples,
            sample_texture_slots: &sample_texture_slots,
            sample_sampler_slots: &sample_sampler_slots,
            storage_slots: &storage_slots,
            legacy_mads: &legacy_mads,
            legacy_mul_product,
            legacy_products: &legacy_products,
            bvh_no_contraction: bvh_no_contraction.as_ref(),
            bvh_va_hook_fn,
            bvh_sample_state_var,
            bvh_calls_var,
            bvh_loop_var,
            bvh_native_float_preserve,
            hw_ftz32: setup.hw_ftz32,
            graphics: &setup.graphics,
            mesh: mesh.as_ref(),
        },
    );

    let mut decorated_slot_ids: BTreeSet<u32> = image_load_slots.iter().copied().collect();
    decorated_slot_ids.extend(sample_texture_slots.iter().copied());
    decorated_slot_ids.extend(cube_resinfo_sites.values().filter_map(|&slot| slot));
    decorated_slot_ids.extend(noncube_resinfo_slots.iter().copied());
    decorated_slot_ids.extend(load_mip_slots.iter().copied());
    decorated_slot_ids.extend(storage_slots.iter().copied());
    decorated_slot_ids.extend(sample_sampler_slots.iter().copied());

    ReservedHeader {
        slots,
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
        decorated_slot_ids,
        ids,
    }
}

/// Reserve one id per IR value, before any section is written.
///
/// Moves still emit a real instruction, so a value named by a phi on a back
/// edge has an id in the binary even though its definition comes later;
/// SPIR-V allows that for phi operands. The ids are reserved up front because
/// the annotations section decorates function-local image loads and the T#
/// slot they index.
fn allocate_slots(program: &Program, writer: &mut Writer) -> HashMap<Value, u32> {
    let mut slots: HashMap<Value, u32> = HashMap::new();
    fn allocate_slot(slots: &mut HashMap<Value, u32>, writer: &mut Writer, value: Value) {
        if !slots.contains_key(&value) {
            let id = writer.id();
            slots.insert(value, id);
        }
    }
    for (_, value) in &program.inputs {
        allocate_slot(&mut slots, writer, *value);
    }
    for block in &program.blocks {
        for inst in &block.insts {
            for (_, value) in &inst.writes {
                allocate_slot(&mut slots, writer, *value);
            }
        }
        for phi in &block.phis {
            allocate_slot(&mut slots, writer, phi.value);
        }
    }
    slots
}

/// The ids the header section reserves for later sections.
pub(super) struct HeaderIds {
    pub(super) main: u32,
    pub(super) push: u32,
    pub(super) local_invocation: Option<u32>,
    /// `WorkgroupId`, when `io.inputs` binds `Input::GroupId`.
    pub(super) workgroup_id: Option<u32>,
    /// `SubgroupLocalInvocationId`, when the program needs the lane index.
    pub(super) subgroup_lane: Option<u32>,
    /// `HelperInvocation` (`Volatile`), for `Stage::Fragment` data ballots.
    pub(super) helper_invocation: Option<u32>,
    /// The `Workgroup` variable, when the module declares the LDS array.
    pub(super) lds_variable: Option<u32>,
    /// The `Private` `[uvec4; 128]` runtime-format lookup table, when used.
    pub(super) format_table: Option<u32>,
    /// The `Private` trimmed `.rodata` dword table, when dynamic PC loads use it.
    pub(super) rodata_var: Option<u32>,
    pub(super) glsl: u32,
    pub(super) push_type: u32,
}

#[derive(Clone, Copy)]
pub(super) struct StorageHelperIds {
    pub(super) function: u32,
    pub(super) slot_param: u32,
    pub(super) loaded_image: u32,
}

#[derive(Clone, Copy)]
pub(super) struct AtomicImageFnIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) element_id: u32,
    pub(super) compare_exchange: bool,
}

#[derive(Clone, Copy)]
pub(super) struct AtomicStorageImageIds {
    pub(super) variable: u32,
    pub(super) image: u32,
    pub(super) array_pointer: u32,
    pub(super) element: u32,
    pub(super) texel_ptr: u32,
}

#[derive(Clone, Copy)]
pub(super) struct CubeResinfoHelperIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) cube_image: u32,
    pub(super) uint_cube_image: u32,
    pub(super) sint_cube_image: u32,
    pub(super) arr_image: u32,
    pub(super) uint_arr_image: u32,
    pub(super) sint_arr_image: u32,
}

#[derive(Clone, Copy)]
pub(super) struct StorageHelperImageIds {
    pub(super) float_image: u32,
    pub(super) r32ui_image: u32,
    pub(super) uint_unknown_image: u32,
    pub(super) sint_image: u32,
}

#[derive(Clone, Copy)]
pub(super) struct NonCubeResinfoHelperIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) float_image: u32,
    pub(super) uint_image: u32,
    pub(super) sint_image: u32,
    pub(super) storage: Option<StorageHelperImageIds>,
}

#[derive(Clone, Copy)]
pub(super) struct LoadHelperIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) float_image: u32,
    pub(super) uint_image: u32,
    pub(super) sint_image: u32,
    pub(super) storage: Option<StorageHelperImageIds>,
}

#[derive(Clone, Copy)]
pub(super) struct LoadMipHelperIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) float_image: u32,
    pub(super) uint_image: u32,
    pub(super) sint_image: u32,
    pub(super) storage: Option<StorageHelperImageIds>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CubeSampleHelperKey {
    pub(super) op: MimgOp,
    pub(super) gather_comp: i32,
}

#[derive(Clone, Copy)]
pub(super) struct CubeSampleIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) sampler_param: u32,
    pub(super) cube_image: u32,
    pub(super) uint_cube_image: Option<u32>,
    pub(super) sint_cube_image: Option<u32>,
    pub(super) cube_sampler: u32,
    pub(super) cube_sampled: u32,
    pub(super) uint_cube_sampled: Option<u32>,
    pub(super) stencil_cube_sampled: Option<u32>,
    pub(super) sint_cube_sampled: Option<u32>,
    pub(super) arr_image: u32,
    pub(super) uint_arr_image: Option<u32>,
    pub(super) sint_arr_image: Option<u32>,
    pub(super) arr_sampler: u32,
    pub(super) arr_sampled: u32,
    pub(super) uint_arr_sampled: Option<u32>,
    pub(super) stencil_arr_sampled: Option<u32>,
    pub(super) sint_arr_sampled: Option<u32>,
}

/// The pre-pass results the header's capability, interface and decoration
/// sections are written from.
struct HeaderDeclarations<'a> {
    wave_decision: bool,
    int_mask_ballot: bool,
    dpp_ballot: bool,
    uses_lane_id: bool,
    needs_helper_inv: bool,
    uses_runtime_format: bool,
    uses_rodata: bool,
    uses_dpp: bool,
    uses_lds: bool,
    uses_group_id: bool,
    uses_quad_wqm: bool,
    uses_subgroup_vote: bool,
    uses_wave_reduction: bool,
    uses_image_query: bool,
    uses_min_lod: bool,
    uses_f64: bool,
    uses_dot: bool,
    has_storage_read: bool,
    has_storage_write: bool,
    images: [Option<u32>; ImageShape::COUNT],
    uint_images: [Option<u32>; ImageShape::COUNT],
    sint_images: [Option<u32>; ImageShape::COUNT],
    samplers: Option<u32>,
    storage: [Option<u32>; ImageShape::COUNT],
    uint_unknown_storage: [Option<u32>; ImageShape::COUNT],
    sint_storage: [Option<u32>; ImageShape::COUNT],
    storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    uint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    uint_unknown_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    sint_storage_helpers: [Option<StorageHelperIds>; ImageShape::COUNT],
    atomic_vars: [Option<u32>; ImageShape::COUNT],
    atomic_fns: &'a BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    atomic64_vars: [Option<u32>; ImageShape::COUNT],
    atomic64_fns: &'a BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    cube_resinfo_helper: Option<CubeResinfoHelperIds>,
    cube_resinfo_slots: &'a BTreeMap<(usize, usize), Option<u32>>,
    noncube_resinfo_helpers: &'a [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT],
    noncube_resinfo_slots: &'a BTreeSet<u32>,
    load_helpers: &'a [Option<LoadHelperIds>; ImageShape::COUNT],
    image_load_slots: &'a BTreeSet<u32>,
    load_mip_helpers: &'a [Option<LoadMipHelperIds>; ImageShape::COUNT],
    load_mip_slots: &'a BTreeSet<u32>,
    cube_samples: &'a BTreeMap<CubeSampleHelperKey, CubeSampleIds>,
    image_samples: &'a BTreeMap<SampleHelperKey, SampleIds>,
    sample_texture_slots: &'a BTreeSet<u32>,
    sample_sampler_slots: &'a BTreeSet<u32>,
    storage_slots: &'a BTreeSet<u32>,
    legacy_mads: &'a BTreeMap<(usize, usize), (Option<u32>, u32)>,
    legacy_mul_product: Option<u32>,
    legacy_products: &'a BTreeMap<(usize, usize), u32>,
    bvh_no_contraction: Option<&'a bvh::BvhNoContractionIds>,
    bvh_va_hook_fn: Option<u32>,
    bvh_sample_state_var: Option<u32>,
    bvh_calls_var: Option<u32>,
    bvh_loop_var: Option<u32>,
    bvh_native_float_preserve: bool,
    hw_ftz32: bool,
    graphics: &'a GraphicsPlan,
    mesh: Option<&'a MeshEmit>,
}

/// Write the module header in SPIR-V's required order: capabilities, the
/// physical-storage extension, the memory model, the entry point, the local
/// size and the annotations. `Writer` appends in call order with no
/// per-section buffers, so this call order is the section order.
fn write_header(
    writer: &mut Writer,
    push_members: &[(u32, RootMember)],
    config: StageConfig,
    declarations: HeaderDeclarations<'_>,
) -> HeaderIds {
    const OP_MEMBER_DECORATE: u32 = 72;
    const CAPABILITY_INT64: u32 = 11;
    const CAPABILITY_CLIP_DISTANCE: u32 = 32;
    const CAPABILITY_CULL_DISTANCE: u32 = 33;
    const CAPABILITY_SHADER_LAYER: u32 = 69;
    const CAPABILITY_SHADER_VIEWPORT_INDEX: u32 = 70;
    const CAPABILITY_PHYSICAL_STORAGE: u32 = 5347;
    const CAPABILITY_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    const MEMORY_MODEL_PHYSICAL_STORAGE64: u32 = 5348;
    const DECORATION_BUILTIN: u32 = 11;
    const DECORATION_FLAT: u32 = 14;
    const BUILTIN_HELPER_INVOCATION: u32 = 23;
    const BUILTIN_WORKGROUP_ID: u32 = 26;
    const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
    const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
    const DECORATION_VOLATILE: u32 = 21;
    const DECORATION_BLOCK: u32 = 2;
    const DECORATION_OFFSET: u32 = 35;
    /// `NoContraction` on the two instructions of the legacy multiply-add:
    /// a driver must not fuse the rounded product back into one round.
    const DECORATION_NO_CONTRACTION: u32 = 42;
    const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;

    let stage = config.stage();
    let HeaderDeclarations {
        wave_decision,
        int_mask_ballot,
        dpp_ballot,
        uses_lane_id,
        needs_helper_inv,
        uses_runtime_format,
        uses_rodata,
        uses_dpp,
        uses_lds,
        uses_group_id,
        uses_quad_wqm,
        uses_subgroup_vote,
        uses_wave_reduction,
        uses_image_query,
        uses_min_lod,
        uses_f64,
        uses_dot,
        has_storage_read,
        has_storage_write,
        images,
        uint_images,
        sint_images,
        samplers,
        storage,
        uint_unknown_storage,
        sint_storage,
        storage_helpers,
        uint_storage_helpers,
        uint_unknown_storage_helpers,
        sint_storage_helpers,
        atomic_vars,
        atomic_fns,
        atomic64_vars,
        atomic64_fns,
        cube_resinfo_helper,
        cube_resinfo_slots,
        noncube_resinfo_helpers,
        noncube_resinfo_slots,
        load_helpers,
        image_load_slots,
        load_mip_helpers,
        load_mip_slots,
        cube_samples,
        image_samples,
        sample_texture_slots,
        sample_sampler_slots,
        storage_slots,
        legacy_mads,
        legacy_mul_product,
        legacy_products,
        bvh_no_contraction,
        bvh_va_hook_fn,
        bvh_sample_state_var,
        bvh_calls_var,
        bvh_loop_var,
        bvh_native_float_preserve,
        hw_ftz32,
        graphics,
        mesh,
    } = declarations;
    let lane_local_mesh = mesh.is_some_and(|m| !m.plan.wave_state());

    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_INT64]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_PHYSICAL_STORAGE]);
    if mesh.is_some() {
        writer.op(OP_CAPABILITY, &[mesh::CAPABILITY]);
    }
    for &(flag, cap) in &[
        (graphics.uses_sample_rate, 35),
        (graphics.uses_demote, 5379),
        (
            !graphics.bary_loads.is_empty() || graphics.uses_per_vertex,
            CAPABILITY_FRAGMENT_BARYCENTRIC_KHR,
        ),
        (
            graphics.clip_distance_len > 0 || mesh.is_some_and(|m| m.plan.clip_distance_len() > 0),
            CAPABILITY_CLIP_DISTANCE,
        ),
        (
            graphics.cull_distance_len > 0 || mesh.is_some_and(|m| m.plan.cull_distance_len() > 0),
            CAPABILITY_CULL_DISTANCE,
        ),
        (graphics.uses_layer, CAPABILITY_SHADER_LAYER),
        (
            graphics.uses_viewport_index,
            CAPABILITY_SHADER_VIEWPORT_INDEX,
        ),
        (uses_quad_wqm, 68),
        (uses_image_query, CAPABILITY_IMAGE_QUERY),
        (uses_min_lod, CAPABILITY_MIN_LOD),
        (uses_f64, CAPABILITY_FLOAT64),
        (uses_dot, CAPABILITY_DOT_PRODUCT),
        (uses_dot, CAPABILITY_DOT_PRODUCT_4X8_PACKED),
        (
            images[ImageShape::CubeArray.index()].is_some(),
            CAPABILITY_SAMPLED_CUBE_ARRAY,
        ),
    ] {
        if flag {
            writer.op(OP_CAPABILITY, &[cap]);
        }
    }
    if wave_decision || dpp_ballot || int_mask_ballot {
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM]);
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM_BALLOT]);
    } else if (uses_lane_id && !lane_local_mesh)
        || uses_quad_wqm
        || uses_subgroup_vote
        || uses_wave_reduction
    {
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM]);
    }
    if uses_subgroup_vote {
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM_VOTE]);
    }
    if uses_wave_reduction {
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC]);
    }
    if uses_dpp {
        writer.op(OP_CAPABILITY, &[CAPABILITY_GROUP_NON_UNIFORM_SHUFFLE]);
    }
    let has_images = images.iter().any(Option::is_some);
    let has_storage = storage.iter().any(Option::is_some);
    let has_atomic_storage =
        atomic_vars.iter().any(Option::is_some) || atomic64_vars.iter().any(Option::is_some);
    let has_atomic64_storage = atomic64_vars.iter().any(Option::is_some);
    let has_sampled_1d = ImageShape::ALL
        .iter()
        .any(|s| s.is_1d() && images[s.index()].is_some());
    let has_storage_1d = ImageShape::ALL.iter().any(|s| {
        s.is_1d()
            && (storage[s.index()].is_some()
                || atomic_vars[s.index()].is_some()
                || atomic64_vars[s.index()].is_some())
    });
    if has_atomic64_storage {
        writer.op(OP_CAPABILITY, &[CAPABILITY_INT64_ATOMICS]);
        writer.op(OP_CAPABILITY, &[CAPABILITY_INT64_IMAGE_EXT]);
    }
    if has_images || has_storage || has_atomic_storage {
        writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER_NON_UNIFORM]);
        writer.op(OP_CAPABILITY, &[CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    if has_images {
        writer.op(OP_CAPABILITY, &[CAPABILITY_SAMPLED_IMAGE_ARRAY_NON_UNIFORM]);
    }
    if has_sampled_1d {
        writer.op(OP_CAPABILITY, &[CAPABILITY_SAMPLED_1D]);
    }
    if has_storage_read {
        writer.op(
            OP_CAPABILITY,
            &[CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT],
        );
    }
    if has_storage_write {
        writer.op(
            OP_CAPABILITY,
            &[CAPABILITY_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT],
        );
    }
    if has_storage || has_atomic_storage {
        writer.op(OP_CAPABILITY, &[CAPABILITY_STORAGE_IMAGE_ARRAY_NON_UNIFORM]);
    }
    if has_storage_1d {
        writer.op(OP_CAPABILITY, &[CAPABILITY_IMAGE_1D]);
    }
    if bvh_native_float_preserve {
        writer.op(OP_CAPABILITY, &[CAPABILITY_SIGNED_ZERO_INF_NAN_PRESERVE]);
    }
    if hw_ftz32 {
        writer.op(OP_CAPABILITY, &[CAPABILITY_DENORM_FLUSH_TO_ZERO]);
    }
    let extension = writer.string("SPV_KHR_physical_storage_buffer");
    writer.op(10, &extension);
    if mesh.is_some() {
        let extension = writer.string(mesh::EXTENSION);
        writer.op(10, &extension);
    }
    if !graphics.bary_loads.is_empty() || graphics.uses_per_vertex {
        let extension = writer.string("SPV_KHR_fragment_shader_barycentric");
        writer.op(10, &extension);
    }
    if has_atomic64_storage {
        let extension = writer.string("SPV_EXT_shader_image_int64");
        writer.op(10, &extension);
    }
    // Extended-instruction sets are declared before the memory model.
    let glsl = writer.id();
    let mut import = vec![glsl];
    import.extend(writer.string("GLSL.std.450"));
    writer.op(OP_EXT_INST_IMPORT, &import);
    writer.op(
        OP_MEMORY_MODEL,
        &[MEMORY_MODEL_PHYSICAL_STORAGE64, ADDRESSING_GLSL450],
    );

    let main = writer.id();
    let push = writer.id();
    let local_invocation = (stage == Stage::Compute).then(|| writer.id());
    let workgroup_id = (stage == Stage::Compute && uses_group_id).then(|| writer.id());
    // S6b: `v_mbcnt` needs `SubgroupLocalInvocationId`; reserve its variable id
    // before the interface list, as for every other global.
    let subgroup_lane = uses_lane_id.then(|| writer.id());
    let helper_invocation = (stage == Stage::Fragment && needs_helper_inv).then(|| writer.id());
    // S7a: the Workgroup array is an interface global (SPIR-V 1.6).
    let lds_variable = uses_lds.then(|| writer.id());
    let format_table = uses_runtime_format.then(|| writer.id());
    let rodata_var = uses_rodata.then(|| writer.id());
    let mut entry = vec![stage.execution_model(), main];
    entry.extend(writer.string("main"));
    entry.push(push);
    if let Some(local_inv) = local_invocation {
        entry.push(local_inv);
    }
    // SPIR-V 1.6 lists every interface global the entry point uses.
    if let Some(wg_id) = workgroup_id {
        entry.push(wg_id);
    }
    for image in images
        .into_iter()
        .flatten()
        .chain(uint_images.into_iter().flatten())
        .chain(sint_images.into_iter().flatten())
    {
        entry.push(image);
    }
    if let Some(samplers) = samplers {
        entry.push(samplers);
    }
    for s in storage
        .into_iter()
        .flatten()
        .chain(uint_unknown_storage.into_iter().flatten())
        .chain(sint_storage.into_iter().flatten())
    {
        entry.push(s);
    }
    for a in atomic_vars
        .into_iter()
        .flatten()
        .chain(atomic64_vars.into_iter().flatten())
    {
        entry.push(a);
    }
    if let Some(lane) = subgroup_lane {
        entry.push(lane);
    }
    if let Some(helper_inv) = helper_invocation {
        entry.push(helper_inv);
    }
    if let Some(lds) = lds_variable {
        entry.push(lds);
    }
    if let Some(table) = format_table {
        entry.push(table);
    }
    if let Some(rodata) = rodata_var {
        entry.push(rodata);
    }
    entry.extend(bvh_sample_state_var);
    entry.extend(bvh_calls_var);
    entry.extend(bvh_loop_var);
    entry.extend(graphics.vars.values().map(|v| v.id));
    if let Some(mesh) = mesh {
        entry.extend(mesh.interface());
    }
    writer.op(OP_ENTRY_POINT, &entry);
    match config {
        StageConfig::Compute { local_size, .. } => {
            writer.op(
                OP_EXECUTION_MODE,
                &[
                    main,
                    EXECUTION_MODE_LOCAL_SIZE,
                    local_size[0],
                    local_size[1],
                    local_size[2],
                ],
            );
        }
        StageConfig::Fragment => {
            writer.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]);
            if graphics.depth_out.is_some() {
                writer.op(OP_EXECUTION_MODE, &[main, 12]);
            }
        }
        StageConfig::Vertex => {}
        StageConfig::Mesh(_) => mesh.expect("mesh ids").execution_modes(writer, main),
    }
    if bvh_native_float_preserve {
        writer.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32],
        );
    }
    if hw_ftz32 {
        writer.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_DENORM_FLUSH_TO_ZERO, 32],
        );
    }
    if let Some(va_hook_fn) = bvh_va_hook_fn {
        let mut name_ops = vec![va_hook_fn];
        name_ops.extend(writer.string(bvh::BVH_TRANSLATE_VA_NAME));
        writer.op(OP_NAME, &name_ops);
    }

    let push_type = writer.id();
    writer.op(OP_DECORATE, &[push_type, DECORATION_BLOCK]);
    graphics.decorate(writer);
    if let Some(mesh) = mesh {
        mesh.decorate(writer);
    }
    if let Some(local_inv) = local_invocation {
        writer.op(
            OP_DECORATE,
            &[local_inv, DECORATION_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID],
        );
    }
    if let Some(wg_id) = workgroup_id {
        writer.op(
            OP_DECORATE,
            &[wg_id, DECORATION_BUILTIN, BUILTIN_WORKGROUP_ID],
        );
    }
    if let Some(lane) = subgroup_lane {
        // A lane-local mesh module's lane is `LocalInvocationIndex` (RFC 0014
        // section 5.2).
        let builtin = if lane_local_mesh {
            BUILTIN_LOCAL_INVOCATION_INDEX
        } else {
            BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
        };
        writer.op(OP_DECORATE, &[lane, DECORATION_BUILTIN, builtin]);
        if stage == Stage::Fragment {
            writer.op(OP_DECORATE, &[lane, DECORATION_FLAT]);
        }
    }
    if let Some(helper_inv) = helper_invocation {
        writer.op(
            OP_DECORATE,
            &[helper_inv, DECORATION_BUILTIN, BUILTIN_HELPER_INVOCATION],
        );
        writer.op(OP_DECORATE, &[helper_inv, DECORATION_VOLATILE]);
    }
    // Annotations precede types, so every member is decorated before the
    // struct exists. The struct then lists exactly these members.
    for (member, &(byte_offset, _)) in push_members.iter().enumerate() {
        writer.op(
            OP_MEMBER_DECORATE,
            &[push_type, member as u32, DECORATION_OFFSET, byte_offset],
        );
    }
    // RFC 0005 section 4.3: the fixed set and bindings, and `NonUniform` on
    // every loaded image, sampled image, sampler and slot value, all in the
    // annotation section.
    for image in images
        .into_iter()
        .flatten()
        .chain(uint_images.into_iter().flatten())
        .chain(sint_images.into_iter().flatten())
    {
        writer.op(
            OP_DECORATE,
            &[image, DECORATION_DESCRIPTOR_SET, TextureReflection::SET],
        );
        writer.op(
            OP_DECORATE,
            &[image, DECORATION_BINDING, TextureReflection::IMAGE_BINDING],
        );
    }
    if has_images {
        for helper in load_helpers.iter().flatten() {
            for id in [
                helper.slot_param,
                helper.float_image,
                helper.uint_image,
                helper.sint_image,
            ] {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
            if let Some(s) = helper.storage {
                for id in [
                    s.float_image,
                    s.r32ui_image,
                    s.uint_unknown_image,
                    s.sint_image,
                ] {
                    writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
                }
            }
        }
        for sample in image_samples.values() {
            for id in [
                Some(sample.slot_param),
                Some(sample.sampler_param),
                Some(sample.image),
                sample.uint_image,
                sample.sint_image,
                Some(sample.sampled),
                sample.uint_sampled,
                sample.stencil_gather_sampled,
                sample.sint_sampled,
            ]
            .into_iter()
            .flatten()
            {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
        }
        if let Some(helper) = cube_resinfo_helper {
            for id in [
                helper.slot_param,
                helper.cube_image,
                helper.uint_cube_image,
                helper.sint_cube_image,
                helper.arr_image,
                helper.uint_arr_image,
                helper.sint_arr_image,
            ] {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
        }
        for helper in noncube_resinfo_helpers.iter().flatten() {
            for id in [
                helper.slot_param,
                helper.float_image,
                helper.uint_image,
                helper.sint_image,
            ] {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
            if let Some(s) = helper.storage {
                for id in [
                    s.float_image,
                    s.r32ui_image,
                    s.uint_unknown_image,
                    s.sint_image,
                ] {
                    writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
                }
            }
        }
        for helper in load_mip_helpers.iter().flatten() {
            for id in [
                helper.slot_param,
                helper.float_image,
                helper.uint_image,
                helper.sint_image,
            ] {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
            if let Some(s) = helper.storage {
                for id in [
                    s.float_image,
                    s.r32ui_image,
                    s.uint_unknown_image,
                    s.sint_image,
                ] {
                    writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
                }
            }
        }
        for site in cube_samples.values() {
            for id in [
                Some(site.slot_param),
                Some(site.sampler_param),
                Some(site.cube_image),
                site.uint_cube_image,
                site.sint_cube_image,
                Some(site.cube_sampler),
                Some(site.cube_sampled),
                site.uint_cube_sampled,
                site.stencil_cube_sampled,
                site.sint_cube_sampled,
                Some(site.arr_image),
                site.uint_arr_image,
                site.sint_arr_image,
                Some(site.arr_sampler),
                Some(site.arr_sampled),
                site.uint_arr_sampled,
                site.stencil_arr_sampled,
                site.sint_arr_sampled,
            ]
            .into_iter()
            .flatten()
            {
                writer.op(OP_DECORATE, &[id, DECORATION_NON_UNIFORM]);
            }
        }
    }
    if let Some(samplers) = samplers {
        writer.op(
            OP_DECORATE,
            &[samplers, DECORATION_DESCRIPTOR_SET, TextureReflection::SET],
        );
        writer.op(
            OP_DECORATE,
            &[
                samplers,
                DECORATION_BINDING,
                TextureReflection::SAMPLER_BINDING,
            ],
        );
        for sample in image_samples.values() {
            writer.op(OP_DECORATE, &[sample.sampler, DECORATION_NON_UNIFORM]);
        }
    }
    for var in storage
        .into_iter()
        .flatten()
        .chain(uint_unknown_storage.into_iter().flatten())
        .chain(sint_storage.into_iter().flatten())
        .chain(atomic_vars.into_iter().flatten())
        .chain(atomic64_vars.into_iter().flatten())
    {
        writer.op(
            OP_DECORATE,
            &[var, DECORATION_DESCRIPTOR_SET, TextureReflection::SET],
        );
        writer.op(
            OP_DECORATE,
            &[
                var,
                DECORATION_BINDING,
                TextureReflection::STORAGE_IMAGE_BINDING,
            ],
        );
    }
    for helper in storage_helpers
        .into_iter()
        .flatten()
        .chain(uint_storage_helpers.into_iter().flatten())
        .chain(uint_unknown_storage_helpers.into_iter().flatten())
        .chain(sint_storage_helpers.into_iter().flatten())
    {
        writer.op(OP_DECORATE, &[helper.slot_param, DECORATION_NON_UNIFORM]);
        writer.op(OP_DECORATE, &[helper.loaded_image, DECORATION_NON_UNIFORM]);
    }
    for func in atomic_fns.values().chain(atomic64_fns.values()) {
        writer.op(OP_DECORATE, &[func.slot_param, DECORATION_NON_UNIFORM]);
        writer.op(OP_DECORATE, &[func.element_id, DECORATION_NON_UNIFORM]);
    }
    // Two accesses of one T#/S# read the same slot value; decorate it once.
    // The specification only needs the consumed descriptor, but older drivers
    // relied on the index decoration too and it is redundant, not wrong.
    let mut texture_slots: BTreeSet<u32> = image_load_slots.iter().copied().collect();
    texture_slots.extend(sample_texture_slots.iter().copied());
    texture_slots.extend(cube_resinfo_slots.values().filter_map(|&slot| slot));
    texture_slots.extend(noncube_resinfo_slots.iter().copied());
    texture_slots.extend(load_mip_slots.iter().copied());
    texture_slots.extend(storage_slots.iter().copied());
    for slot in texture_slots {
        writer.op(OP_DECORATE, &[slot, DECORATION_NON_UNIFORM]);
    }
    for &slot in sample_sampler_slots {
        writer.op(OP_DECORATE, &[slot, DECORATION_NON_UNIFORM]);
    }
    // Shared legacy multiply helper's OpFMul, and every legacy multiply-add's
    // product and sum, so the two-step rounding survives a driver's
    // contraction pass.
    for &product in legacy_mul_product.iter().chain(legacy_products.values()) {
        writer.op(OP_DECORATE, &[product, DECORATION_NO_CONTRACTION]);
    }
    for &(product, sum) in legacy_mads.values() {
        if let Some(product) = product {
            writer.op(OP_DECORATE, &[product, DECORATION_NO_CONTRACTION]);
        }
        writer.op(OP_DECORATE, &[sum, DECORATION_NO_CONTRACTION]);
    }
    if let Some(nc) = bvh_no_contraction {
        for &id in nc.box_first.iter().chain(&nc.tri) {
            writer.op(OP_DECORATE, &[id, DECORATION_NO_CONTRACTION]);
        }
        if let Some(extra) = nc.box_unrolled.as_ref() {
            for &id in extra {
                writer.op(OP_DECORATE, &[id, DECORATION_NO_CONTRACTION]);
            }
        }
    }

    HeaderIds {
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
    }
}

/// RFC 0007 section 5.1's LDS array: one flat `Workgroup` array of `u32`.
#[derive(Clone, Copy)]
pub(super) struct LdsIds {
    /// The module-scope `Workgroup` variable, listed by `OpEntryPoint`.
    pub(super) variable: u32,
    /// `OpTypePointer Workgroup %array` (the variable's type).
    pub(super) array_pointer: u32,
    /// `OpTypePointer Workgroup %uint` (one element, the helper's argument).
    pub(super) element: u32,
    /// The array length `N` as a constant: every access is bounded by it.
    pub(super) bound: u32,
}

/// The fixed texture set's types and variable, when the module declares it.
#[derive(Clone, Copy)]
pub(super) struct ImageIds {
    /// The `UniformConstant` variable holding the image runtime array.
    pub(super) variable: u32,
    /// `OpTypeImage %float <2D|3D> 0 0 0 1 Unknown`.
    pub(super) image: u32,
    /// `UniformConstant` pointer to one image (the `OpAccessChain` result).
    pub(super) element: u32,
    /// `UniformConstant` pointer to the runtime array.
    pub(super) array_pointer: u32,
}

/// RFC 0005's sampler half: `OpTypeSampler` in a runtime array and the
/// `OpTypeSampledImage` an `image_sample` consumes.
#[derive(Clone, Copy)]
pub(super) struct SamplerIds {
    /// The `UniformConstant` variable holding the sampler runtime array.
    pub(super) variable: u32,
    /// `OpTypeSampler`.
    pub(super) sampler: u32,
    /// `UniformConstant` pointer to one sampler.
    pub(super) element: u32,
    /// `UniformConstant` pointer to the runtime array.
    pub(super) array_pointer: u32,
    /// `(OpTypeSampledImage, coord_type)` per `ImageShape`, when sampled.
    pub(super) sampled: [Option<(u32, u32)>; ImageShape::COUNT],
    /// Aliased `%uint` `OpTypeSampledImage` per `ImageShape`, when sampled.
    pub(super) uint_sampled: [Option<u32>; ImageShape::COUNT],
    /// Aliased `%int` `OpTypeSampledImage` per `ImageShape`, when sampled.
    pub(super) sint_sampled: [Option<u32>; ImageShape::COUNT],
}

/// RFC 0005 binding 2's storage-image store helper ids (present only when
/// `image_store` is emitted for that shape).
#[derive(Clone, Copy)]
pub(super) struct StorageStoreIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) loaded_image: u32,
}

/// RFC 0005 binding 2's storage-image types, variable and optional store helper.
#[derive(Clone, Copy)]
pub(super) struct StorageImageIds {
    pub(super) variable: u32,
    pub(super) image: u32,
    pub(super) element: u32,
    pub(super) array_pointer: u32,
    pub(super) store: Option<StorageStoreIds>,
}

/// Semantic key identifying one deduplicated non-cube sampling helper.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SampleHelperKey {
    pub(super) shape: ImageShape,
    pub(super) op: MimgOp,
    pub(super) gather4_4tap: bool,
    pub(super) gather_comp: i32,
    pub(super) unorm: bool,
    pub(super) const_off: Option<[i32; 3]>,
}

/// One deduplicated `image_sample`/`image_gather4`/`image_get_lod` helper's ids,
/// reserved before the annotations section writes their `NonUniform` decorations.
#[derive(Clone, Copy)]
pub(super) struct SampleIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) slot_param: u32,
    pub(super) sampler_param: u32,
    pub(super) image: u32,
    pub(super) uint_image: Option<u32>,
    pub(super) sint_image: Option<u32>,
    pub(super) sampler: u32,
    pub(super) sampled: u32,
    pub(super) uint_sampled: Option<u32>,
    pub(super) stencil_gather_sampled: Option<u32>,
    pub(super) sint_sampled: Option<u32>,
}
