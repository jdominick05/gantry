#[cfg(doc)]
use super::Context;
use super::Features;
use ash::vk;

/// The subgroup operations a module actually emits. RFC 0006's wave decisions
/// need the ballot, S6b's broadcasts need `subgroupBroadcastDynamicId`, and S7c's
/// DPP needs SHUFFLE (plus the ballot for a `fi = 0` DPP).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubgroupOps {
    pub ballot: bool,
    pub shuffle: bool,
    pub arithmetic: bool,
    pub vote: bool,
    pub broadcast_dynamic_id: bool,
}

impl SubgroupOps {
    /// An S6 wave-state module: the lane ballot, subgroup vote, and
    /// mask-relative broadcasts.
    pub const WAVE: Self = Self {
        ballot: true,
        shuffle: false,
        arithmetic: false,
        vote: true,
        broadcast_dynamic_id: true,
    };

    /// An S7c DPP module: the shuffle and, for `fi = 0`, the EXEC ballot.
    pub const DPP: Self = Self {
        ballot: true,
        shuffle: true,
        arithmetic: false,
        vote: false,
        broadcast_dynamic_id: false,
    };
}

/// How an exact subgroup-width request is provided to a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeMode {
    /// Chain `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` carrying
    /// the requested width.
    Explicit,
    /// Omit the required-size structure. The device's reported default
    /// subgroup width equals the requested width.
    DefaultWidthFallback,
}

/// The subgroup-size strategy selected for a requested width.
///
/// `width` is always the requested width. Callers chain the required-size
/// structure only when [`Self::required_size_width`] returns `Some`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupSizePlan {
    pub width: u32,
    pub mode: SubgroupSizeMode,
}

impl SubgroupSizePlan {
    /// The width to chain in `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`,
    /// or `None` when the pipeline is created without that structure.
    ///
    /// `Explicit` chains the requested width; `DefaultWidthFallback` omits the
    /// structure so the implementation uses its default width. Gantry never
    /// sets `ALLOW_VARYING_SUBGROUP_SIZE_BIT`.
    pub fn required_size_width(self) -> Option<u32> {
        match self.mode {
            SubgroupSizeMode::Explicit => Some(self.width),
            SubgroupSizeMode::DefaultWidthFallback => None,
        }
    }
}

/// Why a requested exact subgroup width cannot be provided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeRefusal {
    /// The width is zero or not a power of two.
    InvalidWidth,
    /// Explicit stage size control is available, but the width is outside
    /// `minSubgroupSize..=maxSubgroupSize`.
    UnsupportedWidth,
    /// `subgroupSizeControl` is unavailable and the width is not the device's
    /// reported default subgroup width.
    MissingSizeControl,
    /// The stage is not in the device's `supportedStages`.
    MissingStage,
    /// `subgroupSizeControl` is enabled, but the stage is absent from
    /// `requiredSubgroupSizeStages` and the width is not the device's reported
    /// default subgroup width.
    MissingStageControl,
    /// A required subgroup operation or `subgroupBroadcastDynamicId` is
    /// unsupported.
    MissingOperations,
    /// `REQUIRE_FULL_SUBGROUPS_BIT` needs `computeFullSubgroups`.
    MissingFullSubgroups,
    /// The workgroup size violates the subgroup-size workgroup constraints
    /// (`VUID-VkPipelineShaderStageCreateInfo-pNext-02756`,
    /// `-pNext-02757`, or `-flags-02759`), or the workgroup size is unknown.
    WorkgroupSize,
}

impl SubgroupSizeRefusal {
    /// A short stable description of the refusal reason.
    pub fn reason(self) -> &'static str {
        match self {
            Self::InvalidWidth => "subgroup width is zero or not a power of two",
            Self::UnsupportedWidth => {
                "subgroup width is outside the device's minSubgroupSize..=maxSubgroupSize range"
            }
            Self::MissingSizeControl => {
                "device lacks subgroupSizeControl and the width is not its default subgroup size"
            }
            Self::MissingStage => "shader stage lacks subgroup operations support",
            Self::MissingStageControl => {
                "stage lacks requiredSubgroupSizeStages support and the width is not the device's default subgroup size"
            }
            Self::MissingOperations => "required subgroup operations are not supported",
            Self::MissingFullSubgroups => "computeFullSubgroups is not supported",
            Self::WorkgroupSize => "workgroup size violates the subgroup-size constraints",
        }
    }
}

impl std::fmt::Display for SubgroupSizeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for SubgroupSizeRefusal {}

/// The capability snapshot the pure subgroup-size decision reads.
///
/// Copied from [`Features`] for [`Context`] callers, or from
/// `vkhost::shaders::SubgroupCaps` for `VkHost` callers, so both share one
/// predicate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupSizeCapabilities {
    pub(crate) subgroup_size_control: bool,
    pub(crate) compute_full_subgroups: bool,
    pub(crate) min_subgroup_size: u32,
    pub(crate) max_subgroup_size: u32,
    pub(crate) max_compute_workgroup_subgroups: u32,
    pub(crate) required_subgroup_size_stages: vk::ShaderStageFlags,
    pub(crate) default_subgroup_size: u32,
    pub(crate) supported_stages: vk::ShaderStageFlags,
    pub(crate) supported_operations: vk::SubgroupFeatureFlags,
    pub(crate) subgroup_broadcast_dynamic_id: bool,
}

impl SubgroupSizeCapabilities {
    pub(crate) fn from_features(features: &Features) -> Self {
        Self {
            subgroup_size_control: features.subgroup_size_control,
            compute_full_subgroups: features.compute_full_subgroups,
            min_subgroup_size: features.min_subgroup_size,
            max_subgroup_size: features.max_subgroup_size,
            max_compute_workgroup_subgroups: features.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: features.required_subgroup_size_stages,
            default_subgroup_size: features.subgroup_size,
            supported_stages: features.subgroup_supported_stages,
            supported_operations: features.subgroup_supported_operations,
            subgroup_broadcast_dynamic_id: features.subgroup_broadcast_dynamic_id,
        }
    }
}

/// The subgroup operations one request requires: exact feature flags plus
/// whether a mask-relative broadcast needs `subgroupBroadcastDynamicId`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupSizeOps {
    pub(crate) operations: vk::SubgroupFeatureFlags,
    pub(crate) broadcast_dynamic_id: bool,
}

impl SubgroupOps {
    /// The capability requirement this operation set asks of the device.
    /// `BASIC` is always required, matching `Context`'s compute wave-state
    /// contract. `VkHost` instead passes the exact flags its SPIR-V scan
    /// found, which may be empty when a pinned module performs no subgroup
    /// operations.
    pub(crate) fn requirements(self) -> SubgroupSizeOps {
        let mut operations = vk::SubgroupFeatureFlags::BASIC;
        if self.ballot {
            operations |= vk::SubgroupFeatureFlags::BALLOT;
        }
        if self.shuffle {
            operations |= vk::SubgroupFeatureFlags::SHUFFLE;
        }
        if self.arithmetic {
            operations |= vk::SubgroupFeatureFlags::ARITHMETIC;
        }
        if self.vote {
            operations |= vk::SubgroupFeatureFlags::VOTE;
        }
        SubgroupSizeOps {
            operations,
            broadcast_dynamic_id: self.broadcast_dynamic_id,
        }
    }
}

impl Features {
    /// Decide how an exact subgroup width `width` for `stage` is satisfied.
    ///
    /// This is the shared pure capability decision behind
    /// [`Context::compute_subgroup_size_plan_ops`] and `VkHost`. It never
    /// silently accepts a different width:
    ///
    /// 1. **Explicit**: when `subgroupSizeControl` is enabled and `stage` is in
    ///    `requiredSubgroupSizeStages`, the width must be a power of two inside
    ///    `minSubgroupSize..=maxSubgroupSize`, the stage and `operations` must
    ///    be supported, `require_full_subgroups` needs `computeFullSubgroups`,
    ///    and the workgroup must satisfy the explicit-chain VUIDs
    ///    (`02756`/`02757`). The returned plan chains
    ///    `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
    /// 2. **Exact default-width fallback**: otherwise the request is accepted
    ///    only when `width` is a power of two equal to the reported default
    ///    `subgroupSize`, `stage`, `operations` and `subgroupBroadcastDynamicId`
    ///    are supported, and for `require_full_subgroups` `computeFullSubgroups`
    ///    is supported and the mesh X size is a multiple of `width` (`02759`).
    ///    The plan omits the required-size structure and never sets
    ///    `ALLOW_VARYING_SUBGROUP_SIZE_BIT`.
    /// 3. Otherwise a specific [`SubgroupSizeRefusal`] names the missing
    ///    capability or constraint.
    ///
    /// Workgroup constraints are checked only when `local_size` is `Some`;
    /// `None` skips them, matching [`Context::compute_subgroup_size_plan_ops`]
    /// (which has no module `LocalSize`). `VkHost` and the mesh checks always
    /// enforce them with a resolved `LocalSize`.
    ///
    /// **Spec caveat:** Gantry emits SPIR-V 1.6, so a stage created without
    /// the required-size structure still permits varying subgroup sizes in
    /// `[minSubgroupSize, maxSubgroupSize]` (Shaders "Varying Subgroup Size").
    /// The fallback is guaranteed exact when the range is a singleton; on a
    /// wider range such as MoltenVK's `4..=32` with default `32`, it relies on
    /// the implementation honoring its advertised default width. Hardware
    /// validation on Apple Silicon is the evidence; this is not general
    /// Vulkan subgroup-size pinning.
    pub fn subgroup_size_plan(
        &self,
        width: u32,
        stage: vk::ShaderStageFlags,
        operations: SubgroupOps,
        require_full_subgroups: bool,
        local_size: Option<[u32; 3]>,
    ) -> std::result::Result<SubgroupSizePlan, SubgroupSizeRefusal> {
        plan_subgroup_size(
            &SubgroupSizeCapabilities::from_features(self),
            width,
            stage,
            operations.requirements(),
            require_full_subgroups,
            local_size,
            local_size.is_some(),
        )
    }
}

/// The shared pure subgroup-size decision.
///
/// `check_workgroup` is false only when the caller has no module `LocalSize`
/// ([`Context`]'s compute-side capability check and
/// [`Features::subgroup_size_plan`] with `local_size: None`); `VkHost` and the
/// mesh checks always enforce the workgroup constraints.
pub(crate) fn plan_subgroup_size(
    caps: &SubgroupSizeCapabilities,
    requested: u32,
    stage: vk::ShaderStageFlags,
    ops: SubgroupSizeOps,
    require_full_subgroups: bool,
    local_size: Option<[u32; 3]>,
    check_workgroup: bool,
) -> std::result::Result<SubgroupSizePlan, SubgroupSizeRefusal> {
    if requested == 0 || !requested.is_power_of_two() {
        return Err(SubgroupSizeRefusal::InvalidWidth);
    }
    let operations_supported = caps.supported_operations.contains(ops.operations)
        && (!ops.broadcast_dynamic_id || caps.subgroup_broadcast_dynamic_id);
    let ops_used = !ops.operations.is_empty() || ops.broadcast_dynamic_id;
    let explicit_stage_control =
        caps.subgroup_size_control && caps.required_subgroup_size_stages.contains(stage);
    if explicit_stage_control {
        if requested < caps.min_subgroup_size || requested > caps.max_subgroup_size {
            return Err(SubgroupSizeRefusal::UnsupportedWidth);
        }
        // Preserve VkHost's existing explicit behavior: a module that
        // declares no subgroup operations does not gain a subgroup-stage gate
        // (Module::check only gates stage/ops when the module uses them).
        if ops_used && !caps.supported_stages.contains(stage) {
            return Err(SubgroupSizeRefusal::MissingStage);
        }
        if !operations_supported {
            return Err(SubgroupSizeRefusal::MissingOperations);
        }
        if require_full_subgroups && !caps.compute_full_subgroups {
            return Err(SubgroupSizeRefusal::MissingFullSubgroups);
        }
        if check_workgroup {
            check_explicit_subgroup_workgroup(caps, requested, stage, local_size)?;
        }
        return Ok(SubgroupSizePlan {
            width: requested,
            mode: SubgroupSizeMode::Explicit,
        });
    }
    // Explicit stage size control is unavailable. Accept only the exact
    // device-reported default width; never a different width.
    if requested != caps.default_subgroup_size {
        return Err(if caps.subgroup_size_control {
            SubgroupSizeRefusal::MissingStageControl
        } else {
            SubgroupSizeRefusal::MissingSizeControl
        });
    }
    if !caps.supported_stages.contains(stage) {
        return Err(SubgroupSizeRefusal::MissingStage);
    }
    if !operations_supported {
        return Err(SubgroupSizeRefusal::MissingOperations);
    }
    if require_full_subgroups {
        if !caps.compute_full_subgroups {
            return Err(SubgroupSizeRefusal::MissingFullSubgroups);
        }
        if check_workgroup {
            let Some([lx, _, _]) = local_size else {
                return Err(SubgroupSizeRefusal::WorkgroupSize);
            };
            // Without the required-size structure, REQUIRE_FULL_SUBGROUPS
            // requires X to be a multiple of the default subgroup size
            // (VUID-VkPipelineShaderStageCreateInfo-flags-02759). The
            // explicit-only 02756 product bound does not apply.
            if lx % requested != 0 {
                return Err(SubgroupSizeRefusal::WorkgroupSize);
            }
        }
    }
    Ok(SubgroupSizePlan {
        width: requested,
        mode: SubgroupSizeMode::DefaultWidthFallback,
    })
}

fn check_explicit_subgroup_workgroup(
    caps: &SubgroupSizeCapabilities,
    width: u32,
    stage: vk::ShaderStageFlags,
    local_size: Option<[u32; 3]>,
) -> std::result::Result<(), SubgroupSizeRefusal> {
    if stage == vk::ShaderStageFlags::COMPUTE {
        let Some([lx, ly, lz]) = local_size else {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        };
        let threads = u128::from(lx) * u128::from(ly) * u128::from(lz);
        let max_threads = u128::from(width) * u128::from(caps.max_compute_workgroup_subgroups);
        if threads > max_threads {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
    } else if stage == vk::ShaderStageFlags::MESH_EXT {
        let Some([lx, ly, lz]) = local_size else {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        };
        if lx % width != 0 {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
        let invocations = u128::from(lx) * u128::from(ly) * u128::from(lz);
        let max_invocations = u128::from(width) * u128::from(caps.max_compute_workgroup_subgroups);
        if invocations > max_invocations {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
    }
    Ok(())
}
