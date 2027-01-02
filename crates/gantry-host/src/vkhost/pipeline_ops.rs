//! Root signatures, static samplers, graphics/compute/mesh pipeline
//! creation/destruction, and pipeline/root binding for [`VkHost`].

use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use gantry_host_api::descriptor::SamplerDescEx;
use gantry_host_api::handle::{
    CommandListId, ComputePipelineId, GraphicsPipelineId, RootSignatureId,
};
use gantry_host_api::pipeline::{
    check_depth_bias, check_depth_bounds_format, check_render_target_slots, check_stencil_format,
    ComputePipelineDesc, GraphicsPipelineDescEx, MeshPipelineDescEx, PrimitiveTopology,
    RootSignatureDesc, RootSignatureDescEx,
};
use gantry_host_api::{GpuError, GpuResult};

use super::a8;
use super::commands::{Used, WRONG_KIND};
use super::device::allocation_error;
use super::draws::Outputs;
use super::heaps::sampler_record_for;
use super::mesh;
use super::metrics::MetricStage;
use super::pipelines::{
    create_compute, create_graphics, push, FirstStage, StaticSamplers, VariantSpec, VkPipeline,
};
use super::pool_cache::{CMD_BASE_BYTES, CMD_PUSH_BYTES};
use super::rect_list::{
    extract_rect_list_gs_key_and_vs, get_or_create_gs_module, synthesize_rect_list_gs,
    RectListStage,
};
use super::roots::{
    self, check_sampler_for_device, root_layout, root_layout_ex, ActiveRoot, BoundPipeline,
    Pipeline, RootLayout, RootState, Signature,
};
use super::shaders::{
    check_compute, check_compute_subgroup_size, check_graphics_ex, check_graphics_subgroup_size,
    check_graphics_subgroup_size_arg, check_pass_shape_slots, effective_render_targets,
    graphics_state_with_ex, spirv, Module, COMPUTE_MODEL, FRAGMENT_MODEL, MESH_MODEL, VERTEX_MODEL,
};
use super::{lock_list_live, write_set, VkHost};
use crate::resources::MemoryKind;

impl VkHost {
    /// A signature of `layout` whose static samplers are `descs`, in order:
    /// the sampler slots and the S# table exist only once every row of the
    /// layout has passed (RFC 0008 section 7.3).
    fn insert_signature(
        &self,
        layout: RootLayout,
        descs: &[SamplerDescEx],
    ) -> GpuResult<RootSignatureId> {
        let samplers = match descs {
            [] => None,
            descs => Some(self.create_static_samplers(descs)?),
        };
        let sampler_table = samplers
            .as_ref()
            .map_or(0, |samplers| samplers.table.address);
        Ok(self.roots_write().signatures.insert(Signature {
            layout: Arc::new(layout),
            payload: samplers,
            sampler_table,
        }))
    }

    /// RFC 0008 section 5: a sampler slot per static sampler, shared with
    /// every equal description, and the S# table whose entry `i` is
    /// `static_samplers[i]`'s translated S#: word 0 the slot, words 1-3 zero.
    fn create_static_samplers(&self, samplers: &[SamplerDescEx]) -> GpuResult<StaticSamplers> {
        let set = self
            .texture_set
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))?;
        for sampler in samplers {
            check_sampler_for_device(
                sampler,
                self.max_lod_bias,
                self.max_sampler_anisotropy,
                self.features.sampler_mirror_once,
                self.features.sampler_reduction,
                self.features.sampler_custom_border_colors,
                self.context
                    .features
                    .portability_subset
                    .allows_mutable_comparison_samplers(),
            )?;
        }
        let device = &self.context.device;
        let completed = {
            let submission = self.submission();
            self.completed(&submission)
        };
        let mut set = write_set(set);
        let mut slots = Vec::with_capacity(samplers.len());
        for sampler in samplers {
            match set.acquire_sampler(device, sampler, completed) {
                Ok(slot) => slots.push(slot),
                Err(error) => {
                    if error == GpuError::DeviceLost {
                        drop(set);
                        self.report_device_lost("create_static_samplers");
                        if !slots.is_empty() {
                            let mut set = write_set(self.texture_set()?);
                            for slot in slots {
                                set.release_sampler(device, slot);
                            }
                        }
                        return Err(error);
                    }
                    for slot in slots {
                        set.release_sampler(device, slot);
                    }
                    return Err(error);
                }
            }
        }
        let words: Vec<u8> = slots
            .iter()
            .zip(samplers)
            .flat_map(|(&slot, desc)| {
                let words = sampler_record_for(slot, desc).words;
                [words[0], words[1], words[2], words[3]]
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        let table = self
            .allocator
            .create_buffer(
                words.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryKind::Upload,
            )
            .map_err(|error| allocation_error(&error));
        // SAFETY: an upload buffer is persistently mapped and at least
        // `words.len()` bytes long; nothing else holds it yet.
        let written = table.and_then(|table| match unsafe { table.allocation.write(&words) } {
            Some(()) => Ok(table),
            None => {
                self.allocator.destroy_buffer(table);
                Err(GpuError::Unsupported("host-visible memory"))
            }
        });
        match written {
            Ok(table) => Ok(StaticSamplers { table, slots }),
            Err(error) => {
                if error == GpuError::DeviceLost {
                    drop(set);
                    self.report_device_lost("create_static_samplers");
                    if !slots.is_empty() {
                        let mut set = write_set(self.texture_set()?);
                        for slot in slots {
                            set.release_sampler(device, slot);
                        }
                    }
                    return Err(error);
                }
                for slot in slots {
                    set.release_sampler(device, slot);
                }
                Err(error)
            }
        }
    }

    /// The pipeline layout of the texture set when a module declares it, or
    /// the refusal on a device without RFC 0005's features.
    fn set_layout(&self, declared: bool) -> GpuResult<Option<vk::DescriptorSetLayout>> {
        match (declared, self.texture_layout) {
            (false, _) => Ok(None),
            (true, Some(layout)) => Ok(Some(layout)),
            (true, None) => Err(GpuError::Unsupported("texture binding features")),
        }
    }

    /// The block of a live signature, for a pipeline created on it.
    fn signature_layout(&self, signature: RootSignatureId) -> GpuResult<Arc<roots::RootLayout>> {
        Ok(self.roots_read().signatures.get(signature)?.layout.clone())
    }

    /// Bind `pipeline` on a list of its kind: the list checks, then the
    /// pipeline and its signature, then the bind and one push of the whole
    /// shadow (RFC 0008 section 7.2).
    pub(super) fn bind_pipeline(
        &self,
        list: CommandListId,
        pipeline: BoundPipeline,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        let roots = self.roots_read();
        let (allowed, bind_point, side) = match pipeline {
            BoundPipeline::Graphics(_) => (
                entry.list.kind.allows_graphics(),
                vk::PipelineBindPoint::GRAPHICS,
                ActiveRoot::Graphics,
            ),
            BoundPipeline::Compute(_) => (
                entry.list.kind.allows_compute(),
                vk::PipelineBindPoint::COMPUTE,
                ActiveRoot::Compute,
            ),
        };
        if !allowed {
            return Err(WRONG_KIND);
        }
        let pipe_entry = roots.pipeline(pipeline)?;
        let (vk_pipeline, vk_layout) = (pipe_entry.payload.pipeline, pipe_entry.payload.layout);
        let (signature, layout) = (pipe_entry.signature, pipe_entry.layout.clone());
        let (gfx_stencil, gfx_depth_bounds, gfx_blend_constants) = (
            pipe_entry.payload.stencil,
            pipe_entry.payload.depth_bounds,
            pipe_entry.payload.blend_constants,
        );
        // A destroyed signature cannot be bound: the root bindings check
        // against it, and its S# table is gone.
        let sampler_table = roots.signatures.get(signature)?.sampler_table;
        let last_vk = match side {
            ActiveRoot::Graphics => &mut entry.last_bound_graphics_vk,
            ActiveRoot::Compute => &mut entry.last_bound_compute_vk,
        };
        if *last_vk != Some(vk_pipeline) {
            unsafe { device.cmd_bind_pipeline(vk_list.cmd, bind_point, vk_pipeline) };
            *last_vk = Some(vk_pipeline);
            let set_layout = match side {
                ActiveRoot::Graphics => &mut entry.graphics_set_layout,
                ActiveRoot::Compute => &mut entry.compute_set_layout,
            };
            if *set_layout != Some(vk_layout) {
                *set_layout = None;
            }
            if side == ActiveRoot::Graphics {
                if !gfx_stencil {
                    entry.last_stencil_ref = None;
                }
                if !gfx_depth_bounds {
                    entry.last_depth_bounds = None;
                }
                if !gfx_blend_constants {
                    entry.last_blend_constants = None;
                }
            }
        }
        let was_pushed = entry.list.pushed_root == Some(side);
        let pushed = {
            let root = entry.list.root_for_mut(side);
            let sig_changed = root
                .bound
                .as_ref()
                .is_none_or(|bound| bound.signature != signature);
            let prev_heaps = root.bound.as_ref().map(|bound| bound.heaps);
            let written = root.bind(pipeline, signature, layout, sampler_table);
            let heaps_changed = prev_heaps != Some(root.heaps);
            if sig_changed || !was_pushed || heaps_changed {
                push(
                    device,
                    vk_list.cmd,
                    vk_layout,
                    self.context.features.pipeline_stages(),
                    0,
                    &root.shadow[written],
                );
                true
            } else {
                false
            }
        };
        if pushed {
            entry.note_pushed_layout(vk_layout);
        }
        entry.list.active_root = Some(side);
        entry.list.pushed_root = Some(side);
        let used = [pipeline.into(), Used::Signature(signature)];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    /// A root binding: the list checks, then `write`'s rows and its shadow
    /// write, then one push of the dwords it wrote through the bound
    /// pipeline's layout. Nothing is recorded when a check fails.
    pub(super) fn root_binding(
        &self,
        list: CommandListId,
        write: impl FnOnce(&mut RootState) -> GpuResult<Range<usize>>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_clears() {
            return Err(WRONG_KIND);
        }
        let side = entry.list.active_root_side();
        let was_pushed = entry.list.pushed_root == Some(side);
        let root = entry.list.root_for_mut(side);
        let written = write(root)?;
        // `write` succeeds only with a pipeline bound, and a bound pipeline
        // is live while the list is recording.
        let bound = root
            .bound
            .as_ref()
            .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
        let roots = self.roots_read();
        let layout = roots.pipeline(bound.pipeline)?.payload.layout;
        if was_pushed {
            push(
                device,
                vk_list.cmd,
                layout,
                self.context.features.pipeline_stages(),
                written.start,
                &root.shadow[written],
            );
        } else {
            push(
                device,
                vk_list.cmd,
                layout,
                self.context.features.pipeline_stages(),
                0,
                &root.shadow,
            );
            entry.list.pushed_root = Some(side);
        }
        entry.note_pushed_layout(layout);
        entry.list.note_recorded_bytes(CMD_PUSH_BYTES);
        Ok(())
    }

    /// The Vulkan pipelines of a graphics or mesh pipeline whose first stage
    /// (`first`, with `first_texture_set` whether its module declares RFC
    /// 0005's set) and fragment stage have passed their own checks: the
    /// fixed-function state of each A8 path combination (RFC 0011 section
    /// 6.5), the fragment outputs against the targets, the wrapped fragment
    /// modules of the fallback variants and the pipelines themselves. `desc`
    /// is the pipeline in graphics terms; a mesh pipeline's is
    /// [`mesh::as_graphics`].
    #[allow(clippy::too_many_arguments)]
    fn graphics_payload(
        &self,
        site: &str,
        desc: &GraphicsPipelineDescEx<'_>,
        layout: &RootLayout,
        first: FirstStage<'_>,
        geometry: Option<&RectListStage>,
        first_texture_set: bool,
        fragment_module: &Module,
        fragment: &[u32],
        fragment_subgroup_size: Option<u32>,
    ) -> GpuResult<VkPipeline> {
        let base = &desc.base;
        fragment_module.check(
            FRAGMENT_MODEL,
            base.fragment.entry_point,
            layout,
            &self.subgroup_caps,
        )?;
        fragment_module.check_image_caps(
            self.cube_arrays,
            self.gather_extended,
            self.min_lod,
            self.context.features.shader_image_int64_atomics,
            self.context
                .features
                .shader_storage_image_read_without_format,
        )?;
        fragment_module.check_position_output_caps(
            FRAGMENT_MODEL,
            base.fragment.entry_point,
            &self.graphics_caps,
        )?;
        fragment_module.check_fragment_barycentric(base.topology, &self.graphics_caps)?;
        let fragment_plan = match fragment_subgroup_size {
            Some(width) => Some(check_graphics_subgroup_size(
                vk::ShaderStageFlags::FRAGMENT,
                width,
                fragment_module.subgroup_size_ops(),
                &self.subgroup_caps,
            )?),
            None => None,
        };
        let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
        let combinations = a8::bounded_variants_slots(
            &slots,
            &self.features.a8,
            self.graphics_caps.max_color_attachments,
        )?;
        self.metrics
            .record_render_targets(&slots, combinations.len());
        let states = combinations
            .iter()
            .map(|paths| {
                graphics_state_with_ex(
                    desc,
                    &self.graphics_caps,
                    |format| self.format_features(format),
                    Some(paths),
                )
            })
            .collect::<GpuResult<Vec<_>>>()?;
        fragment_module.check_outputs_slots(base.fragment.entry_point, &slots)?;
        let entry = base.fragment.entry_point;
        let wrapped = a8::fragment_modules_with_metrics(
            fragment,
            entry,
            &combinations,
            Some(&self.metrics),
            |module| {
                module.check(FRAGMENT_MODEL, entry, layout, &self.subgroup_caps)?;
                module.check_outputs_slots(entry, &slots)
            },
        )?;
        let set = self.set_layout(first_texture_set || fragment_module.texture_set)?;
        let specs: Vec<VariantSpec<'_>> = combinations
            .into_iter()
            .zip(states)
            .zip(&wrapped)
            .map(|((paths, state), words)| VariantSpec {
                paths,
                state,
                fragment: words.as_deref().unwrap_or(fragment),
                wrapped: words.is_some(),
            })
            .collect();
        let pipeline = create_graphics(
            &self.context.device,
            &self.pipelines,
            &self.pipeline_layouts,
            self.context.features.pipeline_stages(),
            &specs,
            first,
            geometry,
            base.fragment.entry_point,
            fragment_plan,
            4 * layout.push_dwords(),
            set,
            self.context.features.descriptor_buffer,
            Outputs::of_ex(desc),
            slots
                .iter()
                .map(|slot| slot.is_some_and(|target| target.blend.enabled))
                .collect(),
            Some(&self.metrics),
            &|| self.report_device_lost(site),
        )?;
        self.allocator
            .ledger()
            .record_graphics_pipelines_created(pipeline.variants.len() as u64);
        Ok(pipeline)
    }

    pub(super) fn create_root_signature_now(
        &self,
        desc: &RootSignatureDesc<'_>,
    ) -> GpuResult<RootSignatureId> {
        // Every row is checked before a sampler or the S# table exists.
        let layout = root_layout(desc, self.max_push_dwords)?;
        let descs: Vec<SamplerDescEx> = desc
            .static_samplers
            .iter()
            .map(|sampler| SamplerDescEx::from_legacy(&sampler.desc))
            .collect();
        self.insert_signature(layout, &descs)
    }

    pub(super) fn create_root_signature_ex_now(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        if !self.features.extended_samplers {
            return Err(GpuError::Unsupported("extended samplers"));
        }
        let layout = root_layout_ex(desc, self.max_push_dwords)?;
        let descs: Vec<SamplerDescEx> = desc
            .static_samplers
            .iter()
            .map(|sampler| sampler.desc)
            .collect();
        self.insert_signature(layout, &descs)
    }

    pub(super) fn destroy_root_signature_now(&self, signature: RootSignatureId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_signature(signature, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
    }

    pub(super) fn create_graphics_pipeline_ex_now(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            let base = &desc.base;
            check_graphics_ex(desc, &self.graphics_caps)?;
            check_graphics_subgroup_size_arg(desc.vertex_subgroup_size)?;
            check_graphics_subgroup_size_arg(desc.fragment_subgroup_size)?;
            let layout = self.signature_layout(base.root_signature)?;
            let (vertex, fragment) = (spirv(&base.vertex)?, spirv(&base.fragment)?);
            let vertex_module =
                self.module_cache
                    .scan_with_metrics(MetricStage::Vertex, vertex, &self.metrics)?;
            let fragment_module = self.module_cache.scan_with_metrics(
                MetricStage::Fragment,
                fragment,
                &self.metrics,
            )?;
            vertex_module.check(
                VERTEX_MODEL,
                base.vertex.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            vertex_module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            vertex_module.check_position_output_caps(
                VERTEX_MODEL,
                base.vertex.entry_point,
                &self.graphics_caps,
            )?;
            let vertex_plan = match desc.vertex_subgroup_size {
                Some(width) => Some(check_graphics_subgroup_size(
                    vk::ShaderStageFlags::VERTEX,
                    width,
                    vertex_module.subgroup_size_ops(),
                    &self.subgroup_caps,
                )?),
                None => None,
            };
            let (geometry, patched_vs) = if base.topology == PrimitiveTopology::RectList {
                if !self.features.rect_list || !self.context.features.geometry_shader {
                    return Err(GpuError::Unsupported("rect list"));
                }
                let (key, patched_vs) = extract_rect_list_gs_key_and_vs(
                    vertex,
                    base.vertex.entry_point,
                    fragment,
                    base.fragment.entry_point,
                )?;
                let geometry = if self.pipelines.inline_shaders() {
                    RectListStage::Code(synthesize_rect_list_gs(&key))
                } else {
                    self.pipelines.module_created();
                    RectListStage::Module(get_or_create_gs_module(
                        &self.context.device,
                        &self.rect_list_gs_cache,
                        &key,
                    )?)
                };
                (Some(geometry), patched_vs)
            } else {
                (None, None)
            };
            let first = FirstStage::Vertex {
                words: patched_vs.as_deref().unwrap_or(vertex),
                entry_point: base.vertex.entry_point,
                subgroup_size: vertex_plan,
            };
            let payload = self.graphics_payload(
                "create_graphics_pipeline",
                desc,
                &layout,
                first,
                geometry.as_ref(),
                vertex_module.texture_set,
                &fragment_module,
                fragment,
                desc.fragment_subgroup_size,
            )?;
            // Lock scope: `roots_write()` is taken only after `graphics_payload`
            // (and every `vkCreateGraphicsPipelines` call) has completed, solely
            // to insert the finished pipeline handle.
            Ok(self.roots_write().graphics.insert(Pipeline {
                payload,
                signature: base.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics
            .record_logical_graphics(result.is_ok(), wall_ns);
        result.map_err(|err| self.note_gpu_error("create_graphics_pipeline", err))
    }

    pub(super) fn destroy_graphics_pipeline_now(&self, pipeline: GraphicsPipelineId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_graphics(pipeline, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
    }

    pub(super) fn create_compute_pipeline_now(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            check_compute(desc)?;
            let layout = self.signature_layout(desc.root_signature)?;
            let words = spirv(&desc.shader)?;
            let module =
                self.module_cache
                    .scan_with_metrics(MetricStage::Compute, words, &self.metrics)?;
            module.check(
                COMPUTE_MODEL,
                desc.shader.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            module.check_position_output_caps(
                COMPUTE_MODEL,
                desc.shader.entry_point,
                &self.graphics_caps,
            )?;
            let subgroup_plan = match desc.subgroup_size {
                Some(width) => {
                    let local_size = module.local_size(COMPUTE_MODEL, desc.shader.entry_point);
                    Some(check_compute_subgroup_size(
                        width,
                        local_size,
                        module.subgroup_size_ops(),
                        &self.subgroup_caps,
                    )?)
                }
                None => None,
            };
            let set = self.set_layout(module.texture_set)?;
            let payload = create_compute(
                &self.context.device,
                &self.pipelines,
                &self.pipeline_layouts,
                self.context.features.pipeline_stages(),
                words,
                desc.shader.entry_point,
                4 * layout.push_dwords(),
                set,
                self.context.features.descriptor_buffer,
                subgroup_plan,
                Some(&self.metrics),
                &|| self.report_device_lost("create_compute_pipeline"),
            )?;
            self.allocator.ledger().record_compute_pipelines_created(1);
            // Lock scope: `roots_write()` is taken only after `create_compute`
            // (and `vkCreateComputePipelines`) has completed, solely to insert
            // the finished pipeline handle.
            Ok(self.roots_write().compute.insert(Pipeline {
                payload,
                signature: desc.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics.record_logical_compute(result.is_ok(), wall_ns);
        result.map_err(|err| self.note_gpu_error("create_compute_pipeline", err))
    }

    pub(super) fn destroy_compute_pipeline_now(&self, pipeline: ComputePipelineId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_compute(pipeline, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
    }

    pub(super) fn create_mesh_pipeline_ex_now(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            // Section 7.3 rows 1 to 8, device-free and in order.
            let (mesh_module, _, mesh_subgroup_plan) = mesh::check_mesh_stage_with_cache(
                desc,
                &self.context.features.mesh,
                &self.subgroup_caps,
                Some(&self.module_cache),
                Some(&self.metrics),
            )?;
            let base = &desc.base;
            // `MockHost`'s rows for a graphics pipeline's remaining description.
            if base.fragment.code.is_empty() {
                return Err(GpuError::InvalidArgument("empty shader"));
            }
            check_render_target_slots(base.render_targets, desc.render_target_slots, true)?;
            let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
            check_pass_shape_slots(base.sample_count, &slots, base.depth_format)?;
            check_stencil_format(base.depth_format, &base.depth)?;
            check_depth_bounds_format(base.depth_format, &base.depth)?;
            check_depth_bias(desc.depth_bias, self.graphics_caps.depth_bias_clamp)?;
            check_graphics_subgroup_size_arg(desc.fragment_subgroup_size)?;
            let layout = self.signature_layout(base.root_signature)?;
            let (words, fragment) = (spirv(&base.mesh)?, spirv(&base.fragment)?);
            mesh_module.check(
                MESH_MODEL,
                base.mesh.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            mesh_module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            mesh_module.check_position_output_caps(
                MESH_MODEL,
                base.mesh.entry_point,
                &self.graphics_caps,
            )?;
            let fragment_module = self.module_cache.scan_with_metrics(
                MetricStage::Fragment,
                fragment,
                &self.metrics,
            )?;
            // Row 9: the fragment stage's own checks, those of a vertex pipeline.
            let first = FirstStage::Mesh {
                words,
                entry_point: base.mesh.entry_point,
                subgroup_size: mesh_subgroup_plan,
            };
            let as_gfx = mesh::as_graphics_ex(desc);
            let payload = self.graphics_payload(
                "create_mesh_pipeline",
                &as_gfx,
                &layout,
                first,
                None,
                mesh_module.texture_set,
                &fragment_module,
                fragment,
                desc.fragment_subgroup_size,
            )?;
            // Lock scope: `roots_write()` is taken only after `graphics_payload`
            // (and every `vkCreateGraphicsPipelines` call) has completed, solely
            // to insert the finished mesh pipeline handle.
            Ok(self.roots_write().graphics.insert(Pipeline {
                payload,
                signature: base.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics.record_logical_mesh(result.is_ok(), wall_ns);
        result.map_err(|err| self.note_gpu_error("create_mesh_pipeline", err))
    }
}
