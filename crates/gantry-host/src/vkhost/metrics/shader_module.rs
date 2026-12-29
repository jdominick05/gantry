//! A `VkShaderModule` that lives for one pipeline creation.

use ash::vk;
use gantry_host_api::GpuResult;

use super::super::vk_error;
use super::pipeline::{MetricStage, PipelineMetrics};

/// Owns one `VkShaderModule` and destroys it on drop.
///
/// A module is only needed while `vkCreate*Pipelines` reads it: the pipeline
/// made from it stays valid afterwards, and the pipeline cache is keyed on the
/// module's contents, not its handle. The host therefore keeps no module
/// between creations, so the driver keeps no copy of the SPIR-V for one. A
/// later pipeline over the same words (another variant, a retry) makes its own
/// module, and concurrent creations share none.
pub(crate) struct ScopedShaderModule<'a> {
    device: &'a ash::Device,
    module: vk::ShaderModule,
}

impl<'a> ScopedShaderModule<'a> {
    pub(crate) fn create(
        device: &'a ash::Device,
        words: &[u32],
        metric_stage: MetricStage,
        metrics: Option<&PipelineMetrics>,
    ) -> GpuResult<Self> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        let started = metrics.map(PipelineMetrics::start_timer);
        let module = unsafe { device.create_shader_module(&info, None) }.map_err(vk_error)?;
        if let (Some(metrics), Some(started)) = (metrics, started) {
            let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            metrics.record_shader_module_create(metric_stage, elapsed_ns);
        }
        Ok(Self { device, module })
    }

    pub(crate) fn handle(&self) -> vk::ShaderModule {
        self.module
    }
}

impl Drop for ScopedShaderModule<'_> {
    fn drop(&mut self) {
        // SAFETY: the module was created by `device` in `create`, no other
        // owner of the handle exists, and a pipeline does not need its modules
        // after creation.
        unsafe { self.device.destroy_shader_module(self.module, None) };
    }
}
