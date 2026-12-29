//! What a pipeline create info says, hashed. A stored record is used only for a
//! create info with the same hash. The driver's pipeline key is meant to promise
//! that by itself, but a layer or a driver that leaves state out of the key
//! would otherwise hand one pipeline the binaries of another.
//!
//! No handle is hashed: shader code is read from the module create info chained
//! to the stage, and the layout from what it was made of. A structure or a
//! handle this cannot read, a shader module among them, gives no hash, and the
//! pipeline is then made without the store.
//!
//! The hash is part of the name of every stored record. Changing what goes into
//! it, or in which order, makes every record unreachable: raise
//! [`CONTENT_VERSION`] with such a change.

use std::ffi::{c_void, CStr};

use ash::vk;

/// Bytes of a content hash.
pub(super) const CONTENT_BYTES: usize = 32;
/// Hashed first: the version of what follows.
const CONTENT_VERSION: u32 = 1;

/// What a pipeline layout was made of.
#[derive(Clone, Copy, Debug)]
pub(super) struct LayoutShape {
    pub(super) stages: vk::ShaderStageFlags,
    pub(super) push_bytes: u32,
    pub(super) texture_set: bool,
}

/// # Safety
/// `pointer` is null or points to `count` live values.
unsafe fn slice<'a, T>(pointer: *const T, count: usize) -> &'a [T] {
    if pointer.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the caller's promise.
        unsafe { std::slice::from_raw_parts(pointer, count) }
    }
}

struct Content(blake3::Hasher);

impl Content {
    fn new(layout: LayoutShape) -> Self {
        let mut content = Self(blake3::Hasher::new());
        content.words(&[
            CONTENT_VERSION,
            layout.stages.as_raw(),
            layout.push_bytes,
            u32::from(layout.texture_set),
        ]);
        content
    }

    fn word(&mut self, word: u32) {
        self.0.update(&word.to_le_bytes());
    }

    fn words(&mut self, words: &[u32]) {
        for &word in words {
            self.word(word);
        }
    }

    /// A length, then what it counts, so that neighbours cannot be confused.
    fn length(&mut self, length: usize) {
        self.0.update(&(length as u64).to_le_bytes());
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.length(bytes.len());
        self.0.update(bytes);
    }

    fn finish(self) -> [u8; CONTENT_BYTES] {
        *self.0.finalize().as_bytes()
    }

    /// The structures chained from `next`. What the driver only writes to is
    /// passed over.
    ///
    /// # Safety
    /// `next` is null or heads a live chain.
    unsafe fn chain(&mut self, mut next: *const c_void) -> Option<()> {
        while !next.is_null() {
            // SAFETY: every chained structure starts like this one.
            let base = unsafe { &*next.cast::<vk::BaseInStructure<'_>>() };
            if base.s_type != vk::StructureType::PIPELINE_CREATION_FEEDBACK_CREATE_INFO {
                self.word(base.s_type.as_raw() as u32);
            }
            match base.s_type {
                vk::StructureType::PIPELINE_CREATION_FEEDBACK_CREATE_INFO => {}
                vk::StructureType::SHADER_MODULE_CREATE_INFO => {
                    // SAFETY: `s_type` names the structure, and its code is live.
                    let code = unsafe {
                        let module = &*next.cast::<vk::ShaderModuleCreateInfo<'_>>();
                        self.word(module.flags.as_raw());
                        slice(module.p_code, module.code_size / 4)
                    };
                    self.length(code.len());
                    self.words(code);
                }
                vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO => {
                    // SAFETY: `s_type` names the structure.
                    let size = unsafe {
                        &*next.cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>()
                    };
                    self.word(size.required_subgroup_size);
                }
                vk::StructureType::PIPELINE_RENDERING_CREATE_INFO => {
                    // SAFETY: `s_type` names the structure, and its formats are live.
                    let (rendering, formats) = unsafe {
                        let rendering = &*next.cast::<vk::PipelineRenderingCreateInfo<'_>>();
                        let formats = slice(
                            rendering.p_color_attachment_formats,
                            rendering.color_attachment_count as usize,
                        );
                        (rendering, formats)
                    };
                    self.word(rendering.view_mask);
                    self.length(formats.len());
                    for format in formats {
                        self.word(format.as_raw() as u32);
                    }
                    self.word(rendering.depth_attachment_format.as_raw() as u32);
                    self.word(rendering.stencil_attachment_format.as_raw() as u32);
                }
                vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT => {
                    // SAFETY: `s_type` names the structure.
                    let state = unsafe {
                        &*next.cast::<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'_>>()
                    };
                    self.words(&[
                        state.flags.as_raw(),
                        state.conservative_rasterization_mode.as_raw() as u32,
                        state.extra_primitive_overestimation_size.to_bits(),
                    ]);
                }
                _ => return None,
            }
            next = base.p_next.cast();
        }
        Some(())
    }

    /// # Safety
    /// Everything `stage` points to is live.
    unsafe fn stage(&mut self, stage: &vk::PipelineShaderStageCreateInfo<'_>) -> Option<()> {
        // A module handle says nothing about its code.
        if stage.module != vk::ShaderModule::null() || stage.p_name.is_null() {
            return None;
        }
        self.words(&[stage.flags.as_raw(), stage.stage.as_raw()]);
        // SAFETY: the caller's promise; the name is null-terminated.
        unsafe {
            self.bytes(CStr::from_ptr(stage.p_name).to_bytes());
            if let Some(constants) = stage.p_specialization_info.as_ref() {
                let entries = slice(constants.p_map_entries, constants.map_entry_count as usize);
                self.length(entries.len());
                for entry in entries {
                    self.words(&[entry.constant_id, entry.offset]);
                    self.length(entry.size);
                }
                self.bytes(slice(constants.p_data.cast::<u8>(), constants.data_size));
            } else {
                self.word(u32::MAX);
            }
            self.chain(stage.p_next)
        }
    }

    /// An optional state structure: whether it is there, then what `read` takes
    /// from it and what is chained to it.
    ///
    /// # Safety
    /// `state` is null or points to a live structure whose chain is live.
    unsafe fn state<T>(
        &mut self,
        state: *const T,
        read: impl FnOnce(&mut Self, &T) -> Option<()>,
    ) -> Option<()> {
        // SAFETY: the caller's promise.
        let Some(state) = (unsafe { state.as_ref() }) else {
            self.word(0);
            return Some(());
        };
        self.word(1);
        read(self, state)?;
        // SAFETY: every structure starts like this one.
        unsafe {
            let base = &*std::ptr::from_ref(state).cast::<vk::BaseInStructure<'_>>();
            self.chain(base.p_next.cast())
        }
    }

    fn stencil(&mut self, face: &vk::StencilOpState) {
        self.words(&[
            face.fail_op.as_raw() as u32,
            face.pass_op.as_raw() as u32,
            face.depth_fail_op.as_raw() as u32,
            face.compare_op.as_raw() as u32,
            face.compare_mask,
            face.write_mask,
            face.reference,
        ]);
    }
}

/// The hash of a compute create info. `None` where it cannot be read whole.
///
/// # Safety
/// Everything `info` points to is live.
pub(super) unsafe fn compute(
    info: &vk::ComputePipelineCreateInfo<'_>,
    layout: LayoutShape,
) -> Option<[u8; CONTENT_BYTES]> {
    if info.base_pipeline_handle != vk::Pipeline::null() {
        return None;
    }
    let mut content = Content::new(layout);
    content.word(info.flags.as_raw());
    // SAFETY: the caller's promise.
    unsafe {
        content.stage(&info.stage)?;
        content.chain(info.p_next)?;
    }
    Some(content.finish())
}

/// The hash of a graphics create info. `None` where it cannot be read whole.
///
/// # Safety
/// Everything `info` points to is live.
pub(super) unsafe fn graphics(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    layout: LayoutShape,
) -> Option<[u8; CONTENT_BYTES]> {
    let unread = info.base_pipeline_handle != vk::Pipeline::null()
        || info.render_pass != vk::RenderPass::null()
        || !info.p_tessellation_state.is_null();
    if unread {
        return None;
    }
    let mut content = Content::new(layout);
    content.words(&[info.flags.as_raw(), info.subpass]);
    // SAFETY: the caller's promise, for every pointer read below.
    unsafe {
        let stages = slice(info.p_stages, info.stage_count as usize);
        content.length(stages.len());
        for stage in stages {
            content.stage(stage)?;
        }
        content.state(info.p_vertex_input_state, |content, state| {
            let bindings = slice(
                state.p_vertex_binding_descriptions,
                state.vertex_binding_description_count as usize,
            );
            content.length(bindings.len());
            for binding in bindings {
                content.words(&[
                    binding.binding,
                    binding.stride,
                    binding.input_rate.as_raw() as u32,
                ]);
            }
            let attributes = slice(
                state.p_vertex_attribute_descriptions,
                state.vertex_attribute_description_count as usize,
            );
            content.length(attributes.len());
            for attribute in attributes {
                content.words(&[
                    attribute.location,
                    attribute.binding,
                    attribute.format.as_raw() as u32,
                    attribute.offset,
                ]);
            }
            Some(())
        })?;
        content.state(info.p_input_assembly_state, |content, state| {
            content.words(&[
                state.topology.as_raw() as u32,
                state.primitive_restart_enable,
            ]);
            Some(())
        })?;
        content.state(info.p_viewport_state, |content, state| {
            // Static viewports are not read here.
            if !state.p_viewports.is_null() || !state.p_scissors.is_null() {
                return None;
            }
            content.words(&[state.viewport_count, state.scissor_count]);
            Some(())
        })?;
        content.state(info.p_rasterization_state, |content, state| {
            content.words(&[
                state.depth_clamp_enable,
                state.rasterizer_discard_enable,
                state.polygon_mode.as_raw() as u32,
                state.cull_mode.as_raw(),
                state.front_face.as_raw() as u32,
                state.depth_bias_enable,
                state.depth_bias_constant_factor.to_bits(),
                state.depth_bias_clamp.to_bits(),
                state.depth_bias_slope_factor.to_bits(),
                state.line_width.to_bits(),
            ]);
            Some(())
        })?;
        content.state(info.p_multisample_state, |content, state| {
            content.words(&[
                state.rasterization_samples.as_raw(),
                state.sample_shading_enable,
                state.min_sample_shading.to_bits(),
                state.alpha_to_coverage_enable,
                state.alpha_to_one_enable,
            ]);
            let mask = slice(
                state.p_sample_mask,
                state.rasterization_samples.as_raw().div_ceil(32) as usize,
            );
            content.length(mask.len());
            content.words(mask);
            Some(())
        })?;
        content.state(info.p_depth_stencil_state, |content, state| {
            content.words(&[
                state.depth_test_enable,
                state.depth_write_enable,
                state.depth_compare_op.as_raw() as u32,
                state.depth_bounds_test_enable,
                state.stencil_test_enable,
                state.min_depth_bounds.to_bits(),
                state.max_depth_bounds.to_bits(),
            ]);
            content.stencil(&state.front);
            content.stencil(&state.back);
            Some(())
        })?;
        content.state(info.p_color_blend_state, |content, state| {
            content.words(&[state.logic_op_enable, state.logic_op.as_raw() as u32]);
            for constant in state.blend_constants {
                content.word(constant.to_bits());
            }
            let attachments = slice(state.p_attachments, state.attachment_count as usize);
            content.length(attachments.len());
            for attachment in attachments {
                content.words(&[
                    attachment.blend_enable,
                    attachment.src_color_blend_factor.as_raw() as u32,
                    attachment.dst_color_blend_factor.as_raw() as u32,
                    attachment.color_blend_op.as_raw() as u32,
                    attachment.src_alpha_blend_factor.as_raw() as u32,
                    attachment.dst_alpha_blend_factor.as_raw() as u32,
                    attachment.alpha_blend_op.as_raw() as u32,
                    attachment.color_write_mask.as_raw(),
                ]);
            }
            Some(())
        })?;
        content.state(info.p_dynamic_state, |content, state| {
            let states = slice(state.p_dynamic_states, state.dynamic_state_count as usize);
            content.length(states.len());
            for dynamic in states {
                content.word(dynamic.as_raw() as u32);
            }
            Some(())
        })?;
        content.chain(info.p_next)?;
    }
    Some(content.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    const LAYOUT: LayoutShape = LayoutShape {
        stages: vk::ShaderStageFlags::COMPUTE,
        push_bytes: 4,
        texture_set: false,
    };

    fn hash_compute(words: &[u32], size: Option<u32>, feedback: bool) -> [u8; CONTENT_BYTES] {
        let mut code = vk::ShaderModuleCreateInfo::default().code(words);
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(size.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(c"main")
            .push_next(&mut code);
        if size.is_some() {
            stage = stage.push_next(&mut required);
        }
        let mut written = vk::PipelineCreationFeedback::default();
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut written);
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage);
        if feedback {
            info = info.push_next(&mut feedback_info);
        }
        // SAFETY: the chain is live.
        unsafe { compute(&info, LAYOUT) }.expect("a readable create info")
    }

    /// A change here makes every stored record unreachable. If it is meant,
    /// raise `CONTENT_VERSION` and take the new value.
    #[test]
    fn the_hash_of_a_create_info_stays_what_it_was() {
        let hash = hash_compute(&[1, 2, 3], Some(64), false);
        let hex: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "2a68c991db856a19e78dd7a243e9d3a3ddc38f3778f36f446b47efcb40a3a70b"
        );
    }

    #[test]
    fn code_and_subgroup_size_count_and_feedback_does_not() {
        let plain = hash_compute(&[1, 2, 3], None, false);
        assert_eq!(plain, hash_compute(&[1, 2, 3], None, true));
        assert_ne!(plain, hash_compute(&[1, 2, 4], None, false));
        assert_ne!(plain, hash_compute(&[1, 2, 3], Some(64), false));
    }

    #[test]
    fn a_module_handle_or_an_unknown_structure_gives_no_hash() {
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .name(c"main")
            .module(vk::ShaderModule::from_raw(1));
        let info = vk::ComputePipelineCreateInfo::default().stage(stage);
        // SAFETY: nothing is read through the handle.
        assert!(unsafe { compute(&info, LAYOUT) }.is_none());

        let mut unknown = vk::MemoryDedicatedAllocateInfo::default();
        let stage = vk::PipelineShaderStageCreateInfo::default().name(c"main");
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage);
        info.p_next = (&raw mut unknown).cast();
        // SAFETY: the chain is live.
        assert!(unsafe { compute(&info, LAYOUT) }.is_none());
    }

    /// The two states a validation layer's copy was seen to fold into one.
    #[test]
    fn blend_and_depth_state_count() {
        let hash = |blend: bool, depth: bool| {
            let attachment = [vk::PipelineColorBlendAttachmentState::default().blend_enable(blend)];
            let colour = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachment);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(depth);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .color_blend_state(&colour)
                .depth_stencil_state(&depth);
            // SAFETY: the states are live.
            unsafe { graphics(&info, LAYOUT) }.expect("a readable create info")
        };
        assert_eq!(hash(false, false), hash(false, false));
        assert_ne!(hash(false, false), hash(true, false));
        assert_ne!(hash(false, false), hash(false, true));
    }
}
