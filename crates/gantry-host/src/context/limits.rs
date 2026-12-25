use ash::vk;

/// What a device reports for `VK_EXT_mesh_shader` (RFC 0014 section 7.2): the
/// extension, the `meshShader` feature and the limits the host checks a mesh
/// pipeline against. One value serves `Context`, `VkHost::mesh_limits()` and
/// `probe`, so the two programs print and decide from the same numbers.
///
/// Every field is zero or false where the extension is not offered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshLimits {
    /// `VK_EXT_mesh_shader` is among the device's extensions.
    pub extension: bool,
    /// `VkPhysicalDeviceMeshShaderFeaturesEXT::meshShader` as the device
    /// reports it.
    pub mesh_shader: bool,
    /// `maxMeshWorkGroupInvocations`.
    pub max_work_group_invocations: u32,
    /// `maxMeshWorkGroupSize`.
    pub max_work_group_size: [u32; 3],
    /// `maxMeshWorkGroupCount`.
    pub max_work_group_count: [u32; 3],
    /// `maxMeshWorkGroupTotalCount`.
    pub max_work_group_total_count: u32,
    /// `maxMeshOutputVertices`.
    pub max_output_vertices: u32,
    /// `maxMeshOutputPrimitives`.
    pub max_output_primitives: u32,
    /// `maxMeshOutputMemorySize`, in bytes.
    pub max_output_memory_size: u32,
    /// `maxMeshSharedMemorySize`, in bytes: the `Workgroup` storage of a mesh
    /// module (RFC 0014 section 5.9).
    pub max_shared_memory_size: u32,
    /// `maxMeshPayloadAndSharedMemorySize`, in bytes. A pipeline without a task
    /// stage has no payload, so it is a second bound on the shared memory.
    pub max_payload_and_shared_memory_size: u32,
    /// `meshOutputPerVertexGranularity`.
    pub output_per_vertex_granularity: u32,
    /// `meshOutputPerPrimitiveGranularity`.
    pub output_per_primitive_granularity: u32,
    /// `maxPreferredMeshWorkGroupInvocations`: a performance hint, never a
    /// limit (RFC 0014 section 7.2 and risk R6).
    pub max_preferred_work_group_invocations: u32,
}

impl MeshLimits {
    /// The group size, output vertex count and output primitive count the
    /// evidence needs (RFC 0014 D1): 128 invocations, 128 vertices, 128
    /// primitives. Vulkan's own floors are 128 invocations and 256 vertices
    /// and primitives, so the check can only fail on a non-conformant report.
    pub const FLOOR: u32 = 128;

    /// The limits from the two structures the driver filled in. `extension`
    /// says whether the device offers `VK_EXT_mesh_shader` at all; without it
    /// the structures are not read and every limit is zero.
    pub fn from_vulkan(
        extension: bool,
        features: &vk::PhysicalDeviceMeshShaderFeaturesEXT<'_>,
        properties: &vk::PhysicalDeviceMeshShaderPropertiesEXT<'_>,
    ) -> Self {
        if !extension {
            return Self::default();
        }
        Self {
            extension,
            mesh_shader: features.mesh_shader == vk::TRUE,
            max_work_group_invocations: properties.max_mesh_work_group_invocations,
            max_work_group_size: properties.max_mesh_work_group_size,
            max_work_group_count: properties.max_mesh_work_group_count,
            max_work_group_total_count: properties.max_mesh_work_group_total_count,
            max_output_vertices: properties.max_mesh_output_vertices,
            max_output_primitives: properties.max_mesh_output_primitives,
            max_output_memory_size: properties.max_mesh_output_memory_size,
            max_shared_memory_size: properties.max_mesh_shared_memory_size,
            max_payload_and_shared_memory_size: properties.max_mesh_payload_and_shared_memory_size,
            output_per_vertex_granularity: properties.mesh_output_per_vertex_granularity,
            output_per_primitive_granularity: properties.mesh_output_per_primitive_granularity,
            max_preferred_work_group_invocations: properties
                .max_preferred_mesh_work_group_invocations,
        }
    }

    /// Ask `pd` (RFC 0014 section 7.2): the extension from `extensions`, then
    /// `meshShader` and the limits through the physical-device queries, which
    /// are asked only where the extension is offered.
    pub fn query(instance: &ash::Instance, pd: vk::PhysicalDevice, extensions: &[String]) -> Self {
        let extension = extensions
            .iter()
            .any(|name| name.as_str() == "VK_EXT_mesh_shader");
        if !extension {
            return Self::default();
        }
        let mut features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
        unsafe { instance.get_physical_device_features2(pd, &mut supported) };
        let mut properties = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        Self::from_vulkan(extension, &features, &properties)
    }

    /// RFC 0014 D10: the device can run the mesh pipelines this host builds
    /// when the extension is offered, `meshShader` is reported and the floor
    /// of [`Self::FLOOR`] invocations, group width, vertices and primitives
    /// holds. This is the condition `Features::mesh_shaders` takes in H3, and
    /// the one `Context` enables the extension on.
    pub fn meets_floor(&self) -> bool {
        self.extension
            && self.mesh_shader
            && self.max_work_group_invocations >= Self::FLOOR
            && self.max_work_group_size[0] >= Self::FLOOR
            && self.max_output_vertices >= Self::FLOOR
            && self.max_output_primitives >= Self::FLOOR
    }

    /// The line `probe` prints for a device, in the form RFC 0014 section
    /// 12.1 gives for slice H2. A device without the extension prints
    /// `mesh_extension=false` and zeros.
    pub fn summary(&self) -> String {
        format!(
            "mesh_extension={} maxMeshWorkGroupInvocations={} maxMeshOutputVertices={} maxMeshOutputPrimitives={} maxPreferredMeshWorkGroupInvocations={}",
            self.extension,
            self.max_work_group_invocations,
            self.max_output_vertices,
            self.max_output_primitives,
            self.max_preferred_work_group_invocations,
        )
    }
}

/// What a device reports for `VK_EXT_conservative_rasterization`: the
/// extension and its properties, whether or not the device was created with
/// it. One value serves `Context` and `probe`, so the two agree by
/// construction. Every field is zero or false where the extension is not
/// offered. The extension carries no feature struct: it is enabled by being
/// listed, and the properties below are all a pipeline can ask about.
///
/// The base overestimation size is the growth a conservative primitive may
/// take at each edge beyond the exact coverage rule, in pixels; even at
/// 0.0 the overestimate rule itself (a fragment wherever any part of the
/// pixel rectangle is covered) still applies, so a size of 0 does not mean
/// conservative rasterization does nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservativeRasterLimits {
    /// `VK_EXT_conservative_rasterization` is among the device's extensions.
    pub extension: bool,
    /// `primitiveOverestimationSize`, in pixels: the base growth at each
    /// edge in overestimate mode.
    pub primitive_overestimation_size: f32,
    /// `maxExtraPrimitiveOverestimationSize`, in pixels: the most extra
    /// growth a pipeline may ask for past the base size. This host never
    /// asks for extra.
    pub max_extra_primitive_overestimation_size: f32,
    /// `extraPrimitiveOverestimationSizeGranularity`, in pixels.
    pub extra_primitive_overestimation_size_granularity: f32,
    /// `primitiveUnderestimation`: the underestimate mode is supported in
    /// addition to overestimate. This host never asks for it.
    pub primitive_underestimation: bool,
    /// `conservativePointAndLineRasterization`: conservative rasterization
    /// may be applied to point and line primitives, not only triangles.
    /// Without it a conservative point or line pipeline is refused.
    pub conservative_point_and_line_rasterization: bool,
    /// `degenerateTrianglesRasterized`: zero-area triangles are rasterized
    /// in conservative mode.
    pub degenerate_triangles_rasterized: bool,
}

impl ConservativeRasterLimits {
    /// The limits from the structure the driver filled in. `extension`
    /// says whether the device offers `VK_EXT_conservative_rasterization`
    /// at all; without it the structure is not read and every field is
    /// zero or false.
    pub fn from_vulkan(
        extension: bool,
        properties: &vk::PhysicalDeviceConservativeRasterizationPropertiesEXT<'_>,
    ) -> Self {
        if !extension {
            return Self::default();
        }
        Self {
            extension,
            primitive_overestimation_size: properties.primitive_overestimation_size,
            max_extra_primitive_overestimation_size: properties
                .max_extra_primitive_overestimation_size,
            extra_primitive_overestimation_size_granularity: properties
                .extra_primitive_overestimation_size_granularity,
            primitive_underestimation: properties.primitive_underestimation == vk::TRUE,
            conservative_point_and_line_rasterization: properties
                .conservative_point_and_line_rasterization
                == vk::TRUE,
            degenerate_triangles_rasterized: properties.degenerate_triangles_rasterized == vk::TRUE,
        }
    }

    /// Ask `pd`: the extension from `extensions`, then the properties
    /// through the physical-device query, asked only where the extension
    /// is offered.
    pub fn query(instance: &ash::Instance, pd: vk::PhysicalDevice, extensions: &[String]) -> Self {
        let extension = extensions
            .iter()
            .any(|name| name.as_str() == "VK_EXT_conservative_rasterization");
        if !extension {
            return Self::default();
        }
        let mut properties = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        Self::from_vulkan(extension, &properties)
    }

    /// The line `probe` prints for a device. A device without the extension
    /// prints `extension=false` and zeros.
    pub fn summary(&self) -> String {
        format!(
            "conservative_extension={} primitiveOverestimationSize={} maxExtraPrimitiveOverestimationSize={} conservativePointAndLineRasterization={}",
            self.extension,
            self.primitive_overestimation_size,
            self.max_extra_primitive_overestimation_size,
            self.conservative_point_and_line_rasterization,
        )
    }
}
