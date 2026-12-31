//! `image_sample*`, `image_gather4*`, and `image_get_lod` dispatch and cube coordinate lowering.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn image_sample_family(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        op: MimgOp,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            unorm,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let is_cube = u32::from(*dim) == IMAGE_DIM_CUBE;
        let shape = if is_cube {
            ImageShape::Cube
        } else {
            let Some(shape) = ImageShape::from_mimg_dim(*dim) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: image_dim_refusal(*dim),
                });
            };
            shape
        };

        let is_gather = matches!(op, MimgOp::Gather4(_));
        let is_get_lod = matches!(op, MimgOp::GetLod);
        if is_gather && !is_cube && !matches!(shape, ImageShape::D2 | ImageShape::D2Array) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image_gather4 dimension",
            });
        }
        if matches!(op, MimgOp::Sample(m) if m.compare) && shape == ImageShape::D3 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image_sample_c 3d",
            });
        }
        if is_gather {
            let compare = matches!(op, MimgOp::Gather4(m) if m.compare);
            let valid_dmask = if compare {
                *dmask == 0x1
            } else {
                (*dmask & 0xF) == *dmask && dmask.count_ones() == 1
            };
            if !valid_dmask {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image dmask",
                });
            }
            check_image_common_flags(0xF, true, *r128, *d16, true, *tfe, *lwe, cache.slc, offset)?;
            let want_writes = if *d16 { 2 } else { 4 };
            if inst.writes.len() != want_writes {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image write count",
                });
            }
        } else {
            check_image_common_flags(
                *dmask,
                true,
                *r128,
                *d16,
                !is_get_lod,
                *tfe,
                *lwe,
                cache.slc,
                offset,
            )?;
            let want_writes = if *d16 {
                (dmask.count_ones() as usize).div_ceil(2)
            } else {
                dmask.count_ones() as usize
            };
            if inst.writes.len() != want_writes {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image write count",
                });
            }
        }
        if is_cube && *unorm {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image unorm",
            });
        }
        let mods = match op {
            MimgOp::Sample(m) | MimgOp::Gather4(m) => m,
            _ => SampleModifiers::default(),
        };
        let gather4_4tap = if let MimgOp::Gather4(m) = op {
            // SPIR-V OpImageGather / OpImageDrefGather in Vulkan 1.3 always operate
            // on mip level 0 and cannot carry Bias, MinLod, non-zero/dynamic Lod,
            // dynamic/out-of-range offsets, or Fragment implicit LOD.
            // Provably constant 0.0 / -0.0 `_l` with absent/in-range offset uses core
            // gather; 2D and 2DArray explicit non-zero/dynamic `_l` or dynamic/OOB `_o`
            // lower via 4-tap `OpImageSampleExplicitLod`.
            let lod_const_zero = m.lod
                && !m.bias
                && !m.clamp
                && gather4_lod_is_const_zero(inst, shape, m, *a16, self.const_u32);
            let needs_4tap = !is_cube && gather4_needs_4tap(inst, shape, m, *a16, self.const_u32);
            if m.bias || m.clamp || (m.lod && !lod_const_zero && !needs_4tap) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image_gather4 lod modifier",
                });
            }
            if self.stage == Stage::Fragment && !m.lod && !m.lod_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image_gather4 implicit lod",
                });
            }
            needs_4tap
        } else {
            false
        };
        if is_cube && mods.offset {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cube image offset",
            });
        }
        let requires_fragment = is_get_lod
            || matches!(
                op,
                MimgOp::Sample(m) if m.bias || (m.clamp && !m.grad)
            );
        if requires_fragment && self.stage != Stage::Fragment {
            return Err(ShaderError::Unsupported {
                offset,
                what: "non-fragment implicit lod",
            });
        }
        let wqm_exact = self.stage == Stage::Fragment
            && inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| self.wqm.exact.contains(&v));
        // RFC 0013 section 11.4: an explicit-LOD sample, a non-Fragment
        // `image_sample` / `_c` / `_o` / `_c_o` (which `emit_sampled_image_op`
        // lowers to `OpImageSampleExplicitLod(..., Lod, 0.0)` with zero
        // derivatives), or zero-derivative `image_gather4*` (lines 960-980
        // enforce mip 0 with no derivatives) with wave-uniform descriptors is
        // safe under a narrowed EXEC (no derivative needs the other lanes). An
        // implicit-LOD form in Fragment (`image_sample` without `_l`/`_lz`/`_d`,
        // and `image_get_lod`) is safe under a narrowed, non-exact EXEC under
        // RFC 0007 section 6.6's recorded assumption — the texture unit reads
        // every quad lane's current coordinates for the derivatives, and the
        // translator keeps them — provided the descriptors are wave-uniform
        // and every coordinate value is helper-exact (the section 6.5 rule), so
        // a helper lane's coordinate is the console's. The sample then executes
        // for every invocation and `write_image_channels`' EXEC select keeps
        // the result only where EXEC is set. Outside exact WQM and that proof
        // it stays refused by name.
        let implicit_lod_form =
            matches!(op, MimgOp::GetLod) || matches!(op, MimgOp::Sample(m) if m.is_implicit_lod());
        let use_implicit = implicit_lod_form && self.stage == Stage::Fragment;
        let explicit_lod = !use_implicit;
        // #386 closure under EFEM (#466, #469):
        // - Entry-`EXEC` (`!uses_exec` or `exec == entry_exec`, where
        //   `!memory_guard_needed`) and exact-WQM (`wqm_exact == true`) match
        //   hardware under EFEM (`entry_exec = !HelperInvocation` keeps
        //   pre-WQM helper writes as `OpUndef` matching hardware, and
        //   straight-line `!uses_exec` `v_interp` uses Vulkan's implicit quad
        //   derivatives).
        // - Narrowed/masked implicit-LOD samples (`masked_implicit`) enforce
        //   `HalfFaithful` coordinates below (`masked image sample helper lane`).
        let masked_implicit = implicit_lod_form
            && self.stage == Stage::Fragment
            && !wqm_exact
            && self.uses_exec
            && memory_guard_needed(self.program, inst);
        let approx_helper = self.helper_lane_policy == HelperLanePolicy::Approximate;
        if !approx_helper && masked_implicit && self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image sample",
            });
        }
        if !approx_helper
            && self.masked_image_refused(site, inst, explicit_lod)
            && !wqm_exact
            && !masked_implicit
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image sample",
            });
        }

        let Operand::Scalar {
            code: rsrc_code,
            dwords: 8,
        } = rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            });
        };
        let Some(
            sampler_op @ Operand::Scalar {
                code: srsrc,
                dwords: 4,
            },
        ) = sampler
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler descriptor",
            });
        };

        let mimg_coords = shape.mimg_coords();
        let mimg_grads = if mods.grad {
            shape.mimg_grad_components()
        } else {
            0
        };
        // AMD "RDNA 2" ISA Reference Guide §8.2 / Table 44 (and LLVM
        // `AMDGPUBaseInfo.cpp::getAddrSizeMIMGOp` with `HasG16` on GFX10.3):
        // `_g16` controls 16-bit derivative packing independently of `a16`,
        // which controls 16-bit coordinate and lod/clamp packing.
        let grad_dwords_per_axis = if mods.g16 {
            mimg_grads.div_ceil(2)
        } else {
            mimg_grads
        };
        let packed_count = mimg_coords + u8::from(mods.lod || mods.clamp);
        let packed_dwords = if *a16 {
            packed_count.div_ceil(2)
        } else {
            packed_count
        };
        let expected_dwords = u8::from(mods.offset)
            + u8::from(mods.bias)
            + u8::from(mods.compare)
            + 2 * grad_dwords_per_axis
            + packed_dwords;
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;

        let mut idx = 0usize;
        let offset_reg = if mods.offset {
            let r = regs[idx];
            idx += 1;
            Some(r)
        } else {
            None
        };
        let bias_id = if mods.bias {
            let r = regs[idx];
            idx += 1;
            Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
        } else {
            None
        };
        let dref_id = if mods.compare {
            let r = regs[idx];
            idx += 1;
            Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
        } else {
            None
        };
        let (ddx_regs, ddy_regs) = if mods.grad {
            let n = usize::from(grad_dwords_per_axis);
            let dx = &regs[idx..idx + n];
            let dy = &regs[idx + n..idx + 2 * n];
            idx += 2 * n;
            (Some(dx), Some(dy))
        } else {
            (None, None)
        };
        let packed_regs = &regs[idx..idx + usize::from(packed_dwords)];
        let coord_vgpr_count = usize::from(if *a16 {
            mimg_coords.div_ceil(2)
        } else {
            mimg_coords
        });
        let coord_regs = &packed_regs[..coord_vgpr_count];
        // RFC 0007 section 6.6: under the recorded assumption the inactive
        // lanes' coordinates feed the derivatives, so every coordinate
        // value must satisfy its required `HalfFaithful` bits (`LO` for packed
        // 1D / last odd dword under `a16` when no `lod`/`clamp` shares `HI`,
        // `FULL` otherwise) globally or on an enclosing faithful quad-uniform
        // mask `Q` (`EXEC == Q` or `EXEC <= Q`, including bracketed `HelperOff`).
        if masked_implicit && self.helper_lane_policy == HelperLanePolicy::Strict {
            let exec_val = inst.read(Reg::S(crate::ir::EXEC));
            let quad_scope = exec_val.and_then(|ev| {
                self.wqm
                    .enclosing_quad_uniform(ev, &self.helper_faithful.masks)
            });
            let coords_on = |q: Option<Value>| {
                coord_regs.iter().enumerate().all(|(i, &reg)| {
                    let need = coord_half_need(*a16, mimg_coords, mods.lod || mods.clamp, i);
                    inst.read(Reg::V(reg)).is_some_and(|v| {
                        self.helper_faithful.has_at(v, need, site.0)
                            || q.is_some_and(|qm| {
                                self.helper_faithful
                                    .is_faithful_on_at(v, need, qm, &self.wqm, site.0)
                            })
                    })
                })
            };
            let coords_faithful = coords_on(quad_scope)
                || exec_val.is_some_and(|ev| {
                    self.wqm.quad_uniform.iter().any(|&q| {
                        self.helper_faithful.is_mask(q)
                            && (!self.program.wave64
                                || self
                                    .wqm
                                    .pair_hi
                                    .get(&q)
                                    .is_some_and(|hi| self.helper_faithful.is_mask(*hi)))
                            && self.helper_faithful.mask_sub_of(ev, q, &self.wqm)
                            && coords_on(Some(q))
                    })
                });
            if !coords_faithful {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "masked image sample helper lane",
                });
            }
        }
        let g16_ddx = if mods.g16 {
            ddx_regs
                .map(|r| self.unpack_f16_list(writer, defined, inst, r, mimg_grads, offset))
                .transpose()?
        } else {
            None
        };
        let g16_ddy = if mods.g16 {
            ddy_regs
                .map(|r| self.unpack_f16_list(writer, defined, inst, r, mimg_grads, offset))
                .transpose()?
        } else {
            None
        };
        let (a16_coords, lod_or_clamp_id) = if *a16 {
            let mut packed =
                self.unpack_f16_list(writer, defined, inst, packed_regs, packed_count, offset)?;
            let lod_clamp = (mods.lod || mods.clamp).then(|| packed.pop().expect("lod/clamp"));
            (Some(packed), lod_clamp)
        } else {
            let lod_clamp = if mods.lod || mods.clamp {
                let r = packed_regs[usize::from(mimg_coords)];
                Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
            } else {
                None
            };
            (None, lod_clamp)
        };

        let slot = self.read_sgpr_u32(
            defined,
            inst,
            *rsrc_code,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code1 = rsrc_code.checked_add(1).ok_or(ShaderError::Unsupported {
            offset,
            what: "texture descriptor",
        })?;
        let word1 = self.read_sgpr_u32(
            defined,
            inst,
            code1,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code3 = rsrc_code.checked_add(3).ok_or(ShaderError::Unsupported {
            offset,
            what: "texture descriptor",
        })?;
        let word3 = self.read_sgpr_u32(
            defined,
            inst,
            code3,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        // #372 / #482: a static sampler's S# is loaded from the table entry,
        // not materialized in SGPRs.
        let (sampler_slot, sampler_word1) = match self
            .static_sampler_sites
            .get(&site)
            .or_else(|| self.static_sampler_groups.get(srsrc))
        {
            Some(&(member_index, index)) => {
                self.static_sampler_words(writer, member_index, index, offset)?
            }
            None => {
                let s_slot = self.read_sgpr_u32(
                    defined,
                    inst,
                    *srsrc,
                    "sampler descriptor",
                    "sampler descriptor is not defined",
                    offset,
                )?;
                let scode1 = srsrc.checked_add(1).ok_or(ShaderError::Unsupported {
                    offset,
                    what: "sampler descriptor",
                })?;
                let s_word1 = self.read_sgpr_u32(
                    defined,
                    inst,
                    scode1,
                    "sampler descriptor",
                    "sampler descriptor is not defined",
                    offset,
                )?;
                (s_slot, s_word1)
            }
        };
        let (gated_slot, gated_sampler) = self.gate_image_slots(
            writer,
            defined,
            inst,
            site,
            rsrc,
            Some(sampler_op),
            slot,
            Some(sampler_slot),
            use_implicit,
        )?;
        let gated_sampler = gated_sampler.expect("gated sampler slot");

        let sample_ret_ty = |op: MimgOp| -> u32 {
            match op {
                MimgOp::GetLod => self.v2float_type.expect("v2float for get_lod"),
                MimgOp::Sample(m) if m.compare => self.f32_type,
                MimgOp::Gather4(m) if m.compare => {
                    self.texel_type.expect("v4float for compare gather")
                }
                _ => self.uvec4_type.expect("uvec4 for sample"),
            }
        };

        if is_cube {
            let Some(cube_key) = self.cube_sample_sites.get(&site) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image set",
                });
            };
            let Some(&cube_site) = self.cube_samples.get(cube_key) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image set",
                });
            };
            let is_array = self.is_cube_array_word3(writer, word3, offset)?;
            let mut s_t_face = [0u32; 3];
            if let Some(coords) = &a16_coords {
                s_t_face.copy_from_slice(&coords[..3]);
            } else {
                for (i, &reg) in coord_regs.iter().enumerate() {
                    s_t_face[i] =
                        self.image_float_coordinate(writer, defined, inst, reg, offset)?;
                }
            }
            let ddx_st = if let Some(dx) = g16_ddx {
                Some([dx[0], dx[1]])
            } else {
                ddx_regs
                    .map(|r| {
                        Ok::<[u32; 2], ShaderError>([
                            self.image_float_coordinate(writer, defined, inst, r[0], offset)?,
                            self.image_float_coordinate(writer, defined, inst, r[1], offset)?,
                        ])
                    })
                    .transpose()?
            };
            let ddy_st = if let Some(dy) = g16_ddy {
                Some([dy[0], dy[1]])
            } else {
                ddy_regs
                    .map(|r| {
                        Ok::<[u32; 2], ShaderError>([
                            self.image_float_coordinate(writer, defined, inst, r[0], offset)?,
                            self.image_float_coordinate(writer, defined, inst, r[1], offset)?,
                        ])
                    })
                    .transpose()?
            };
            let cube = self.build_cube_coords(writer, s_t_face, ddx_st, ddy_st, offset)?;

            let ret_ty = sample_ret_ty(op);
            let mut call_args = vec![
                ret_ty,
                0,
                cube_site.function,
                gated_slot,
                word1,
                word3,
                gated_sampler,
                sampler_word1,
                cube.dir,
            ];
            if !is_get_lod {
                call_args.push(cube.slice);
            }
            call_args.push(is_array);
            match op {
                MimgOp::Sample(m) => {
                    if m.bias {
                        call_args.push(bias_id.expect("bias"));
                    }
                    if m.lod {
                        call_args.push(lod_or_clamp_id.expect("lod"));
                    }
                    if m.compare {
                        call_args.push(dref_id.expect("dref"));
                    }
                    if m.grad {
                        call_args.push(cube.ddx.expect("ddx"));
                        call_args.push(cube.ddy.expect("ddy"));
                    }
                    if m.clamp {
                        call_args.push(lod_or_clamp_id.expect("min_lod"));
                    }
                }
                MimgOp::Gather4(m) => {
                    if m.compare {
                        call_args.push(dref_id.expect("dref"));
                    }
                }
                _ => {}
            }
            let raw = writer.id();
            call_args[1] = raw;
            writer.op(OP_FUNCTION_CALL, &call_args);
            return self.write_mimg_sample_result(
                writer, defined, inst, op, raw, word1, *dmask, *d16, offset,
            );
        }

        // Non-cube image shapes: D1, D1Array, D2, D2Array, D3.
        let Some(sample_key) = self.image_sample_sites.get(&site) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let Some(sample) = self.image_samples.get(sample_key).copied() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let Some(samplers) = self.samplers else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler set",
            });
        };
        if self.texel_type.is_none() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        }
        let Some((_, coord_type)) = samplers.sampled[shape.index()] else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler set",
            });
        };

        // Resolve static constant ConstOffset (within Vulkan -8..=7) for
        // `image_sample*` and fast-path `image_gather4*`; 4-tap `image_gather4*`
        // passes the raw packed offset word so dynamic and out-of-range offsets work.
        let gather4_offset_id = if gather4_4tap {
            offset_reg
                .map(|r| self.image_coordinate(writer, defined, inst, r, offset))
                .transpose()?
        } else {
            if offset_reg.is_some() {
                let off_comps = shape.offset_components();
                if let Some(&xyz) = self.const_offsets.get(&site) {
                    if xyz[..usize::from(off_comps)]
                        .iter()
                        .any(|&c| !(-8..=7).contains(&c))
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: if is_gather {
                                "image_gather4 offset out of range"
                            } else {
                                "image_sample offset out of range"
                            },
                        });
                    }
                } else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: if is_gather {
                            "image_gather4 dynamic offset"
                        } else {
                            "dynamic sample offset"
                        },
                    });
                }
            }
            None
        };

        let coord_comps = if let Some(coords) = a16_coords {
            coords
        } else {
            let mut comps = Vec::with_capacity(coord_regs.len());
            for &reg in coord_regs {
                comps.push(self.image_float_coordinate(writer, defined, inst, reg, offset)?);
            }
            comps
        };
        let coordinates = if is_get_lod {
            let n = usize::from(shape.query_lod_components());
            let q_ty = match n {
                1 => self.f32_type,
                2 => self.v2float_type.expect("v2float for query_lod"),
                _ => self.v3float_type.expect("v3float for query_lod"),
            };
            self.construct_coord(writer, q_ty, &coord_comps[..n])
        } else {
            self.construct_coord(writer, coord_type, &coord_comps)
        };

        let (ddx_id, ddy_id) = if let (Some(dx_r), Some(dy_r)) = (ddx_regs, ddy_regs) {
            let g_ty = match shape.grad_components() {
                1 => self.f32_type,
                2 => self.v2float_type.expect("v2float grad"),
                _ => self.v3float_type.expect("v3float grad"),
            };
            let dx_c = if let Some(dx) = g16_ddx {
                dx
            } else {
                let mut c = Vec::with_capacity(dx_r.len());
                for &r in dx_r {
                    c.push(self.image_float_coordinate(writer, defined, inst, r, offset)?);
                }
                c
            };
            let dy_c = if let Some(dy) = g16_ddy {
                dy
            } else {
                let mut c = Vec::with_capacity(dy_r.len());
                for &r in dy_r {
                    c.push(self.image_float_coordinate(writer, defined, inst, r, offset)?);
                }
                c
            };
            (
                Some(self.construct_coord(writer, g_ty, &dx_c)),
                Some(self.construct_coord(writer, g_ty, &dy_c)),
            )
        } else {
            (None, None)
        };

        let ret_ty = sample_ret_ty(op);
        let mut call_args = vec![
            ret_ty,
            0,
            sample.function,
            gated_slot,
            word1,
            word3,
            gated_sampler,
            sampler_word1,
            coordinates,
        ];
        match op {
            MimgOp::Sample(m) => {
                if m.bias {
                    call_args.push(bias_id.expect("bias"));
                }
                if m.lod {
                    call_args.push(lod_or_clamp_id.expect("lod"));
                }
                if m.compare {
                    call_args.push(dref_id.expect("dref"));
                }
                if m.grad {
                    call_args.push(ddx_id.expect("ddx"));
                    call_args.push(ddy_id.expect("ddy"));
                }
                if m.clamp {
                    call_args.push(lod_or_clamp_id.expect("min_lod"));
                }
            }
            MimgOp::Gather4(m) => {
                if m.compare {
                    call_args.push(dref_id.expect("dref"));
                }
                if gather4_4tap {
                    if m.lod {
                        call_args.push(lod_or_clamp_id.expect("lod"));
                    }
                    if m.offset {
                        call_args.push(gather4_offset_id.expect("gather4 offset"));
                    }
                }
            }
            _ => {}
        }
        let raw = writer.id();
        call_args[1] = raw;
        writer.op(OP_FUNCTION_CALL, &call_args);
        self.write_mimg_sample_result(writer, defined, inst, op, raw, word1, *dmask, *d16, offset)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_mimg_sample_result(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: MimgOp,
        raw: u32,
        word1: u32,
        dmask: u8,
        d16: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        match op {
            MimgOp::Gather4(m) => {
                if d16 {
                    if m.compare {
                        let mut narrowed = Vec::with_capacity(4);
                        for ch in 0..4u32 {
                            let comp = writer.id();
                            writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, comp, raw, ch]);
                            narrowed.push(self.f32_to_f16_bits(writer, comp, false, offset)?);
                        }
                        self.pack_d16_writes(writer, defined, inst, &narrowed, offset)
                    } else {
                        self.write_d16_uvec4_channels(
                            writer, defined, inst, raw, word1, 0xF, offset,
                        )
                    }
                } else {
                    self.write_image_channels(writer, defined, inst, raw, 0xF, offset, !m.compare)
                }
            }
            MimgOp::Sample(m) if m.compare => {
                if d16 {
                    let f16_val = self.f32_to_f16_bits(writer, raw, false, offset)?;
                    let count = dmask.count_ones() as usize;
                    let narrowed: Vec<u32> = (0..count)
                        .map(|i| if i == 0 { f16_val } else { self.zero })
                        .collect();
                    self.pack_d16_writes(writer, defined, inst, &narrowed, offset)
                } else {
                    // Scalar depth comparison returns f32 in the lowest active dmask channel;
                    // any additional active channels receive 0.0.
                    let fzero = self.constant(Ty::F32, 0, offset)?;
                    for (idx, &(_, value)) in inst.writes.iter().enumerate() {
                        let src = if idx == 0 { raw } else { fzero };
                        let dst = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { dst };
                        writer.op(OP_BITCAST, &[self.u32_type, target, src]);
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                    Ok(())
                }
            }
            MimgOp::GetLod => {
                let fzero = self.constant(Ty::F32, 0, offset)?;
                let channels = (0..4u32).filter(|&ch| (dmask >> ch) & 1 != 0);
                for (channel, &(_, value)) in channels.zip(inst.writes.iter()) {
                    let src = if channel < 2 {
                        let ex = writer.id();
                        writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, ex, raw, channel]);
                        ex
                    } else {
                        fzero
                    };
                    let dst = self.slot(value, offset)?;
                    let target = if self.uses_exec { writer.id() } else { dst };
                    writer.op(OP_BITCAST, &[self.u32_type, target, src]);
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                }
                Ok(())
            }
            _ => {
                if d16 {
                    self.write_d16_uvec4_channels(writer, defined, inst, raw, word1, dmask, offset)
                } else {
                    self.write_image_channels(writer, defined, inst, raw, dmask, offset, true)
                }
            }
        }
    }

    fn build_cube_coords(
        &self,
        writer: &mut Writer,
        s_t_face: [u32; 3],
        ddx_st: Option<[u32; 2]>,
        ddy_st: Option<[u32; 2]>,
        offset: usize,
    ) -> Result<CubeCoords, ShaderError> {
        const OP_FNEGATE: u32 = 127;
        const GLSL_FLOOR: u32 = 8;
        let f = |v: f32| self.constant(Ty::F32, v.to_bits(), offset);
        let c1_5 = f(1.5)?;
        let c2 = f(2.0)?;
        let c8 = f(8.0)?;
        let cpos1 = f(1.0)?;
        let cneg1 = f(-1.0)?;
        let c0 = f(0.0)?;
        let f_faces = [f(0.0)?, f(1.0)?, f(2.0)?, f(3.0)?, f(4.0)?];

        let fsub = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FSUB, &[self.f32_type, id, a, b]);
            id
        };
        let fmul = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FMUL, &[self.f32_type, id, a, b]);
            id
        };
        let fdiv = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FDIV, &[self.f32_type, id, a, b]);
            id
        };
        let fneg = |writer: &mut Writer, a: u32| {
            let id = writer.id();
            writer.op(OP_FNEGATE, &[self.f32_type, id, a]);
            id
        };
        let sel = |writer: &mut Writer, c: u32, t: u32, fls: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.f32_type, id, c, t, fls]);
            id
        };

        let s_m = fsub(writer, s_t_face[0], c1_5);
        let t_m = fsub(writer, s_t_face[1], c1_5);
        let u = fmul(writer, c2, s_m);
        let v = fmul(writer, c2, t_m);

        let face_floor = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.f32_type,
                face_floor,
                self.glsl,
                GLSL_FLOOR,
                s_t_face[2],
            ],
        );
        // Per RDNA2 ISA, cube-array packed face_id = slice * 8 + face (slots 6..=7 unused).
        let slice_div = fdiv(writer, face_floor, c8);
        let slice = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, slice, self.glsl, GLSL_FLOOR, slice_div],
        );
        let slice_8 = fmul(writer, slice, c8);
        let face = fsub(writer, face_floor, slice_8);

        let mut is_face = [0u32; 5];
        for (i, &fc) in f_faces.iter().enumerate() {
            let cmp = writer.id();
            writer.op(OP_F_ORD_EQUAL, &[self.bool_type, cmp, face, fc]);
            is_face[i] = cmp;
        }
        let is_2_or_3 = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_2_or_3, is_face[2], is_face[3]],
        );
        let is_pos_u_x = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_pos_u_x, is_2_or_3, is_face[4]],
        );

        let v3 = self.v3float_type.expect("v3float for cube");
        let map_vec3 = |writer: &mut Writer, u: u32, v: u32, pos: u32, neg: u32| {
            let nu = fneg(writer, u);
            let nv = fneg(writer, v);
            let rx_other = sel(writer, is_pos_u_x, u, nu);
            let rx_1 = sel(writer, is_face[1], neg, rx_other);
            let rx = sel(writer, is_face[0], pos, rx_1);

            let ry_3 = sel(writer, is_face[3], neg, nv);
            let ry = sel(writer, is_face[2], pos, ry_3);

            let rz_3 = sel(writer, is_face[3], nv, neg);
            let rz_2 = sel(writer, is_face[2], v, rz_3);
            let rz_1 = sel(writer, is_face[1], u, rz_2);
            let rz_0 = sel(writer, is_face[0], nu, rz_1);
            let rz = sel(writer, is_face[4], pos, rz_0);

            self.construct_coord(writer, v3, &[rx, ry, rz])
        };

        let dir = map_vec3(writer, u, v, cpos1, cneg1);
        let ddx = ddx_st.map(|[ds, dt]| {
            let du = fmul(writer, c2, ds);
            let dv = fmul(writer, c2, dt);
            map_vec3(writer, du, dv, c0, c0)
        });
        let ddy = ddy_st.map(|[ds, dt]| {
            let du = fmul(writer, c2, ds);
            let dv = fmul(writer, c2, dt);
            map_vec3(writer, du, dv, c0, c0)
        });
        Ok(CubeCoords {
            dir,
            slice,
            ddx,
            ddy,
        })
    }
}
