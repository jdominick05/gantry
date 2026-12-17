//! V2c: descriptor layouts and compute pipelines.
//!
//! This is the smallest honest descriptor model: an explicit list of bindings
//! per set, a set writer, and a compute pipeline. The D3D12 root-signature
//! translation (root constants, tables, static samplers) is layered on top of
//! this once the host side exists; nothing here assumes a root layout.
//!
//! Shaders are SPIR-V words. With the `wgsl` feature, `wgsl_to_spirv` compiles
//! the host's own test shaders; game shaders arrive from the gfx10 translator (RFC 0002 section 5.1).

use crate::context::{Context, SubgroupOps};
use anyhow::{anyhow, Result};
use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindingKind {
    StorageBuffer,
    UniformBuffer,
    /// One `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE`: the fixed texture set's image
    /// runtime array (RFC 0005).
    SampledImage,
    /// One `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`: the fixed texture set's
    /// storage-image runtime array (RFC 0005).
    StorageImage,
    /// A combined image sampler, for the host's own WGSL test shaders.
    CombinedImageSampler,
    Sampler,
}

impl BindingKind {
    pub(crate) fn descriptor_type(self) -> vk::DescriptorType {
        match self {
            BindingKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
            BindingKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
            BindingKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
            BindingKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
            BindingKind::CombinedImageSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            BindingKind::Sampler => vk::DescriptorType::SAMPLER,
        }
    }

    fn pool_size(self, count: u32) -> vk::DescriptorPoolSize {
        vk::DescriptorPoolSize::default()
            .ty(self.descriptor_type())
            .descriptor_count(count)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub binding: u32,
    pub kind: BindingKind,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
    /// `PARTIALLY_BOUND`: entries without a write read as zero. The fixed
    /// texture set needs it because a shader indexes only the slots the
    /// runtime translated.
    pub partially_bound: bool,
}

impl Binding {
    pub fn new(binding: u32, kind: BindingKind) -> Self {
        Self {
            binding,
            kind,
            count: 1,
            stages: vk::ShaderStageFlags::COMPUTE,
            partially_bound: false,
        }
    }

    pub fn count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }

    pub fn stages(mut self, stages: vk::ShaderStageFlags) -> Self {
        self.stages = stages;
        self
    }

    pub fn partially_bound(mut self) -> Self {
        self.partially_bound = true;
        self
    }
}

/// A descriptor set layout plus the bindings that define it.
pub struct DescriptorLayout {
    pub layout: vk::DescriptorSetLayout,
    bindings: Vec<Binding>,
    flags: vk::DescriptorSetLayoutCreateFlags,
}

impl DescriptorLayout {
    pub fn new(device: &ash::Device, bindings: &[Binding]) -> Result<Self> {
        Self::with_flags(
            device,
            bindings,
            vk::DescriptorSetLayoutCreateFlags::empty(),
        )
    }

    /// A layout intended for `VK_EXT_descriptor_buffer`: the driver then
    /// reports its size and binding offsets.
    pub fn new_descriptor_buffer(device: &ash::Device, bindings: &[Binding]) -> Result<Self> {
        Self::with_flags(
            device,
            bindings,
            vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT,
        )
    }

    fn with_flags(
        device: &ash::Device,
        bindings: &[Binding],
        flags: vk::DescriptorSetLayoutCreateFlags,
    ) -> Result<Self> {
        if bindings.is_empty() {
            return Err(anyhow!(
                "a descriptor set layout needs at least one binding"
            ));
        }
        for (index, binding) in bindings.iter().enumerate() {
            if binding.count == 0 {
                return Err(anyhow!(
                    "binding {} has a descriptor count of zero",
                    binding.binding
                ));
            }
            if bindings[..index]
                .iter()
                .any(|previous| previous.binding == binding.binding)
            {
                return Err(anyhow!("duplicate descriptor binding {}", binding.binding));
            }
        }
        let native: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding.binding)
                    .descriptor_type(binding.kind.descriptor_type())
                    .descriptor_count(binding.count)
                    .stage_flags(binding.stages)
            })
            .collect();
        // `PARTIALLY_BOUND` is a per-binding flag, through the
        // `VkDescriptorSetLayoutBindingFlagsCreateInfo` chain. The device must
        // have `descriptorBindingPartiallyBound` enabled; the caller checks it.
        let binding_flags: Vec<vk::DescriptorBindingFlags> = bindings
            .iter()
            .map(|binding| {
                if binding.partially_bound {
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND
                } else {
                    vk::DescriptorBindingFlags::empty()
                }
            })
            .collect();
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&native);
        if bindings.iter().any(|binding| binding.partially_bound) {
            info = info.push_next(&mut flags_info);
        }
        let layout = unsafe { device.create_descriptor_set_layout(&info, None)? };
        Ok(Self {
            layout,
            bindings: bindings.to_vec(),
            flags,
        })
    }

    pub(crate) fn uses_descriptor_buffer(&self) -> bool {
        self.flags
            .contains(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
    }

    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe { device.destroy_descriptor_set_layout(self.layout, None) };
    }
}

/// A pool and the sets allocated from it, one per frame slot in practice.
pub struct DescriptorPool {
    pool: vk::DescriptorPool,
}

impl DescriptorPool {
    /// `max_sets` is how many sets of `layout` the pool must be able to hand
    /// out, and it sizes every descriptor count accordingly.
    pub fn new(device: &ash::Device, layout: &DescriptorLayout, max_sets: u32) -> Result<Self> {
        anyhow::ensure!(max_sets > 0, "a descriptor pool needs at least one set");
        anyhow::ensure!(
            !layout.uses_descriptor_buffer(),
            "descriptor-buffer layouts cannot be used with a descriptor pool"
        );
        let sizes: Vec<vk::DescriptorPoolSize> = layout
            .bindings
            .iter()
            .map(|binding| {
                let count = binding.count.checked_mul(max_sets).ok_or_else(|| {
                    anyhow!(
                        "descriptor pool count overflow at binding {}",
                        binding.binding
                    )
                })?;
                Ok(binding.kind.pool_size(count))
            })
            .collect::<Result<_>>()?;
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(max_sets)
                    .pool_sizes(&sizes),
                None,
            )?
        };
        Ok(Self { pool })
    }

    pub fn allocate(
        &self,
        device: &ash::Device,
        layout: &DescriptorLayout,
    ) -> Result<DescriptorSet> {
        anyhow::ensure!(
            !layout.uses_descriptor_buffer(),
            "descriptor-buffer layouts cannot be used with a descriptor pool"
        );
        let layouts = [layout.layout];
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )?
        };
        let set = sets
            .first()
            .copied()
            .ok_or_else(|| anyhow!("descriptor pool returned no set"))?;
        Ok(DescriptorSet::new(set, layout.bindings()))
    }

    pub fn reset(&self, device: &ash::Device) -> Result<()> {
        unsafe {
            device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())?;
        }
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe { device.destroy_descriptor_pool(self.pool, None) };
    }
}

/// A set allocated from a [`DescriptorPool`], plus which of its layout's
/// bindings have been written.
///
/// A statically used descriptor that was never written is invalid usage
/// (`VUID-vkCmdDispatch-None-08114`), and the wrapper cannot know which
/// bindings a shader uses, so it requires every binding before binding the
/// set. [`DescriptorPool::reset`] invalidates every set the pool handed out;
/// allocate again after a reset.
pub struct DescriptorSet {
    set: vk::DescriptorSet,
    bindings: Vec<u32>,
    written: Vec<bool>,
}

impl DescriptorSet {
    fn new(set: vk::DescriptorSet, bindings: &[Binding]) -> Self {
        Self {
            set,
            bindings: bindings.iter().map(|binding| binding.binding).collect(),
            written: vec![false; bindings.len()],
        }
    }

    pub fn handle(&self) -> vk::DescriptorSet {
        self.set
    }

    /// The first layout binding with no write, if any.
    pub fn unwritten(&self) -> Option<u32> {
        self.bindings
            .iter()
            .zip(&self.written)
            .find_map(|(&binding, &written)| (!written).then_some(binding))
    }

    fn mark_written(&mut self, binding: u32) -> Result<()> {
        let index = self
            .bindings
            .iter()
            .position(|candidate| *candidate == binding)
            .ok_or_else(|| anyhow!("descriptor set has no binding {binding}"))?;
        self.written[index] = true;
        Ok(())
    }
}

/// Writes one descriptor set. Binding types come from the layout, so a write
/// cannot disagree with the set it targets.
pub struct SetWriter<'a> {
    device: &'a ash::Device,
    set: &'a mut DescriptorSet,
    layout: &'a DescriptorLayout,
}

impl<'a> SetWriter<'a> {
    pub fn new(
        device: &'a ash::Device,
        set: &'a mut DescriptorSet,
        layout: &'a DescriptorLayout,
    ) -> Self {
        Self {
            device,
            set,
            layout,
        }
    }

    fn kind(&self, binding: u32) -> Result<BindingKind> {
        self.layout
            .bindings()
            .iter()
            .find(|candidate| candidate.binding == binding)
            .map(|candidate| candidate.kind)
            .ok_or_else(|| anyhow!("descriptor set has no binding {binding}"))
    }

    pub fn buffer(
        &mut self,
        binding: u32,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let ty = match self.kind(binding)? {
            BindingKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
            BindingKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
            other => {
                return Err(anyhow!("binding {binding} is {other:?}, not a buffer"));
            }
        };
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(size)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set.set)
            .dst_binding(binding)
            .descriptor_type(ty)
            .buffer_info(&info);
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        self.set.mark_written(binding)
    }

    pub fn image(
        &mut self,
        binding: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) -> Result<()> {
        if self.kind(binding)? != BindingKind::CombinedImageSampler {
            return Err(anyhow!("binding {binding} is not a combined image sampler"));
        }
        let info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout)
            .sampler(sampler)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set.set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info);
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        self.set.mark_written(binding)
    }
}

/// A compute pipeline and the layout it was built against.
pub struct ComputePipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    push_bytes: u32,
}

impl ComputePipeline {
    /// `required_subgroup_size` is the module's
    /// [`gfx10_spv::spirv::SpirvModule::required_subgroup_size`]: `None` for a
    /// lane-local shader, or the exact wave width a wave-state shader needs.
    /// The pipeline is refused when the device cannot provide it (RFC 0006
    /// section 4.6), never created with a silently different width. When the
    /// device's explicit stage size control is unavailable but its reported
    /// default subgroup width equals the requested width, the pipeline is
    /// created without the required-size structure (RFC 0024
    /// `DefaultWidthFallback`); explicit stage control keeps chaining
    /// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` unchanged.
    /// `lds_array_bytes` is
    /// [`gfx10_spv::spirv::SpirvModule::lds_array_bytes`]: the Workgroup array
    /// the module declares, refused when it exceeds the device's compute
    /// shared memory (RFC 0007 section 5.2).
    /// `push_constant_bytes` must match the shader's push block exactly; 0 for
    /// shaders that use none.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        context: &Context,
        set_layout: Option<vk::DescriptorSetLayout>,
        spirv: &[u32],
        push_constant_bytes: u32,
        max_push_constants: u32,
        required_subgroup_size: Option<u32>,
        lds_array_bytes: u32,
        descriptor_buffer: bool,
    ) -> Result<Self> {
        Self::new_with_subgroup_ops(
            context,
            set_layout,
            spirv,
            push_constant_bytes,
            max_push_constants,
            required_subgroup_size,
            lds_array_bytes,
            descriptor_buffer,
            SubgroupOps::WAVE,
        )
    }

    /// [`Self::new`] with the module's own subgroup operations. S7c's DPP
    /// needs SHUFFLE instead of the S6b broadcast id, so it passes the
    /// reflection's `uses_subgroup_shuffle`/`uses_subgroup_ballot` here
    /// (RFC 0007 section 7.4).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_subgroup_ops(
        context: &Context,
        set_layout: Option<vk::DescriptorSetLayout>,
        spirv: &[u32],
        push_constant_bytes: u32,
        max_push_constants: u32,
        required_subgroup_size: Option<u32>,
        lds_array_bytes: u32,
        descriptor_buffer: bool,
        subgroup_ops: SubgroupOps,
    ) -> Result<Self> {
        let device = &context.device;
        context.require_compute_shared_memory(lds_array_bytes)?;
        let subgroup_plan = required_subgroup_size
            .map(|size| context.compute_subgroup_size_plan_ops(size, subgroup_ops))
            .transpose()?;
        if push_constant_bytes % 4 != 0 {
            return Err(anyhow!(
                "push constant block must be a multiple of 4 bytes, got {push_constant_bytes}"
            ));
        }
        if push_constant_bytes > max_push_constants {
            return Err(anyhow!(
                "push constant block of {push_constant_bytes} bytes exceeds the device limit of {max_push_constants}"
            ));
        }
        let module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)?
        };
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let ranges = if push_constant_bytes > 0 {
            &ranges[..]
        } else {
            &[][..]
        };
        let set_layouts: Vec<vk::DescriptorSetLayout> = set_layout.into_iter().collect();
        let layout = match unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(ranges),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(error) => {
                unsafe { device.destroy_shader_module(module, None) };
                return Err(error.into());
            }
        };
        // Explicit stage size control chains the required-size structure;
        // default-width fallback omits it (RFC 0024). Never set
        // ALLOW_VARYING_SUBGROUP_SIZE_BIT.
        let mut required_size = subgroup_plan
            .and_then(crate::context::SubgroupSizePlan::required_size_width)
            .map(|size| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(size)
            });
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if let Some(required_size) = required_size.as_mut() {
            stage = stage.push_next(required_size);
        }
        let pipelines = unsafe {
            device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .flags(if descriptor_buffer {
                        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
                    } else {
                        vk::PipelineCreateFlags::empty()
                    })
                    .stage(stage)
                    .layout(layout)],
                None,
            )
        };
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = match pipelines {
            Ok(pipelines) => pipelines[0],
            Err((_, error)) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                return Err(error.into());
            }
        };
        Ok(Self {
            pipeline,
            layout,
            push_bytes: push_constant_bytes,
        })
    }

    /// Bind the pipeline and one descriptor set, then push `data` as the
    /// compute shader's push block.
    pub fn bind(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        set: &DescriptorSet,
        data: &[u8],
    ) -> Result<()> {
        if data.len() != self.push_bytes as usize {
            return Err(anyhow!(
                "pushed {} bytes, but the pipeline layout declares {}",
                data.len(),
                self.push_bytes
            ));
        }
        if let Some(binding) = set.unwritten() {
            return Err(anyhow!("descriptor set binding {binding} was not written"));
        }
        let handle = set.handle();
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[handle],
                &[],
            );
            if !data.is_empty() {
                device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, data);
            }
        }
        Ok(())
    }

    /// Bind without a descriptor set, for pipelines that use none.
    pub fn bind_only(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        data: &[u8],
    ) -> Result<()> {
        if data.len() != self.push_bytes as usize {
            return Err(anyhow!(
                "pushed {} bytes, but the pipeline layout declares {}",
                data.len(),
                self.push_bytes
            ));
        }
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            if !data.is_empty() {
                device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, data);
            }
        }
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Compile WGSL to SPIR-V words with naga.
///
/// Only for the host's own test shaders; game shaders come from the gfx10
/// translator, so this is not a shipping path. It exists only with the `wgsl`
/// feature, which is off by default.
#[cfg(feature = "wgsl")]
pub fn wgsl_to_spirv(source: &str) -> Result<Vec<u32>> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| anyhow!("wgsl parse: {error}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .map_err(|error| anyhow!("wgsl validate: {error}"))?;
    let options = naga::back::spv::Options::default();
    let mut writer =
        naga::back::spv::Writer::new(&options).map_err(|error| anyhow!("spv writer: {error}"))?;
    let mut words = Vec::new();
    writer
        .write(&module, &info, None, &None, &mut words)
        .map_err(|error| anyhow!("spv emit: {error}"))?;
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_sets_track_every_written_binding() {
        let bindings = [
            Binding::new(0, BindingKind::StorageBuffer),
            Binding::new(2, BindingKind::UniformBuffer),
        ];
        let mut set = DescriptorSet::new(vk::DescriptorSet::null(), &bindings);
        assert_eq!(set.unwritten(), Some(0));
        set.mark_written(0).unwrap();
        // Binding 1 is not in the layout; 2 is still unwritten.
        assert!(set.mark_written(1).is_err());
        assert_eq!(set.unwritten(), Some(2));
        set.mark_written(2).unwrap();
        assert_eq!(set.unwritten(), None);
    }
}
