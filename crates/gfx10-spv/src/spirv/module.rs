//! Pipeline [`Stage`], finished [`SpirvModule`], [`TextureReflection`], and
//! MIMG [`ImageShape`] metadata.

use super::{IMAGE_DIM_1D, IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_3D};

/// Which pipeline stage the program is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    Mesh,
}

impl Stage {
    pub(super) fn execution_model(self) -> u32 {
        match self {
            // SPIR-V ExecutionModel: Vertex = 0, Fragment = 4, GLCompute = 5.
            Stage::Vertex => 0,
            Stage::Fragment => 4,
            Stage::Compute => 5,
            Stage::Mesh => 5365,
        }
    }
}

/// A finished SPIR-V module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    /// The fixed texture ABI the module declares, if any (RFC 0005).
    pub texture: Option<TextureReflection>,
    /// RFC 0006 section 4.6: the exact subgroup width a wave-state module
    /// needs (64 for wave64, 32 otherwise). `None` means lane-local, which
    /// runs at the device default and may split into wave32 halves.
    pub required_subgroup_size: Option<u32>,
    /// RFC 0007 section 5.2: the byte size of the module's `Workgroup` array,
    /// rounded up to a whole dword; 0 when the module declares no LDS.
    pub lds_array_bytes: u32,
    /// RFC 0007 section 6.1: whether the module emits
    /// `OpGroupNonUniformShuffle` for a DPP cross-lane move.
    pub uses_subgroup_shuffle: bool,
    /// Whether the module emits `OpGroupNonUniformBallot` for an EXEC mask
    /// (an S6a/S6b wave decision or a `fi = 0` DPP).
    pub uses_subgroup_ballot: bool,
    /// Whether the module emits `OpGroupNonUniformAny` for a wave zero/nonzero
    /// test (`GroupNonUniformVote`).
    pub uses_subgroup_vote: bool,
    /// Whether the module emits `OpGroupNonUniform*` arithmetic reductions
    /// (`SMin`/`UMin`/`SMax`/`UMax`/`BitwiseAnd`/`BitwiseOr`).
    pub uses_subgroup_arithmetic: bool,
    /// What the traversal loop bound did here
    /// ([`EmitOptions::with_bvh_loop_limit`](super::EmitOptions)).
    pub bvh_loop_bound: BvhLoopBound,
    /// What the general compute loop bound did here
    /// ([`EmitOptions::with_loop_limit`](super::EmitOptions)).
    pub loop_bound: LoopBound,
}

/// What [`EmitOptions::with_bvh_loop_limit`](super::EmitOptions) did to a
/// module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BvhLoopBound {
    /// No bound was asked for, or the module has no software node test.
    #[default]
    Off,
    /// This many loops count their iterations.
    Loops(u32),
    /// Not applied, for the named reason. Only the node-test limit holds.
    Refused(&'static str),
}

/// What [`EmitOptions::with_loop_limit`](super::EmitOptions) did to a module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopBound {
    /// No general loop bound was asked for.
    #[default]
    Off,
    /// This many structured loops count their iterations per entry.
    Loops(u32),
    /// Not applied, for the named reason.
    Refused(&'static str),
}

/// RFC 0005's fixed texture ABI, as one translated module declares it.
///
/// This is a fixed record, not a list of the shader's descriptors: the T# and
/// S# values are runtime data, so the module declares the same set and
/// bindings for every shader that uses image or sampler instructions. The
/// host uses it to pick the layout and the descriptor-buffer pipeline flag.
/// The types are fixed by the RFC and aliased across image dimensions: binding
/// 0 is a `UniformConstant` runtime array of `OpTypeImage %float <dim> ... 1
/// Unknown` (covering `1D`, `1DArray`, `2D`, `2DArray`, `3D`, `Cube`,
/// `CubeArray`), binding 1 is a `UniformConstant` runtime array of
/// `OpTypeSampler`, and binding 2 is a `UniformConstant` runtime array of
/// `OpTypeImage %float/%uint <dim> ... 2 Unknown/R32ui` storage images (`1D`,
/// `1DArray`, `2D`, `2DArray`, `3D`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TextureReflection {
    /// The runtime-owned descriptor set (`DescriptorSet` decoration).
    pub set: u32,
    /// The `SAMPLED_IMAGE` runtime array (the image slots).
    pub image_binding: u32,
    /// The `SAMPLER` runtime array (the sampler slots).
    pub sampler_binding: u32,
    /// The `STORAGE_IMAGE` runtime array (the storage image slots).
    pub storage_image_binding: u32,
    /// Whether the module loads images (`image_load`/`image_sample`).
    pub uses_images: bool,
    /// Whether the module consumes samplers (`image_sample`, S5e2).
    pub uses_samplers: bool,
    /// Whether the module accesses storage images (binding 2).
    pub uses_storage_images: bool,
}

impl TextureReflection {
    /// SPIR-V `DescriptorSet` for the fixed texture set.
    pub const SET: u32 = 0;
    /// SPIR-V `Binding` of the sampled-image runtime array.
    pub const IMAGE_BINDING: u32 = 0;
    /// SPIR-V `Binding` of the sampler runtime array.
    pub const SAMPLER_BINDING: u32 = 1;
    /// SPIR-V `Binding` of the storage-image runtime array.
    pub const STORAGE_IMAGE_BINDING: u32 = 2;
    /// Maximum number of sampled-image slots in binding 0 (slot 0 is the null
    /// sentinel; valid non-null slots are `1..IMAGE_SLOTS`).
    pub const IMAGE_SLOTS: u32 = 65_536;
    /// Maximum number of sampler slots in binding 1 (slot 0 is the null
    /// point/clamp sentinel plus D3D12's 2,048-sampler heap; valid slots are
    /// `0..SAMPLER_SLOTS`).
    pub const SAMPLER_SLOTS: u32 = 2_049;
    /// Maximum number of storage-image slots in binding 2 (slot 0 is the null
    /// sentinel; valid non-null slots are `1..STORAGE_IMAGE_SLOTS`).
    pub const STORAGE_IMAGE_SLOTS: u32 = 32_768;

    /// S5e1's reflection: the image array only, no samplers.
    pub const fn image_only() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: true,
            uses_samplers: false,
            uses_storage_images: false,
        }
    }

    /// S5e2's reflection: `image_sample` consumes both arrays.
    pub const fn image_and_sampler() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: true,
            uses_samplers: true,
            uses_storage_images: false,
        }
    }

    /// Storage-only reflection: `image_store` consumes binding 2 only.
    pub const fn storage_only() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: false,
            uses_samplers: false,
            uses_storage_images: true,
        }
    }
}

/// Supported MIMG image dimensions mapped onto SPIR-V `OpTypeImage` `(Dim, Arrayed)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum ImageShape {
    D1 = 0,
    D1Array = 1,
    D2 = 2,
    D2Array = 3,
    D3 = 4,
    Cube = 5,
    CubeArray = 6,
}

impl ImageShape {
    pub(super) const COUNT: usize = 7;
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::D1,
        Self::D1Array,
        Self::D2,
        Self::D2Array,
        Self::D3,
        Self::Cube,
        Self::CubeArray,
    ];

    pub(super) fn from_mimg_dim(dim: u8) -> Option<Self> {
        match u32::from(dim) {
            IMAGE_DIM_1D => Some(Self::D1),
            IMAGE_DIM_2D => Some(Self::D2),
            IMAGE_DIM_3D => Some(Self::D3),
            IMAGE_DIM_1D_ARRAY => Some(Self::D1Array),
            IMAGE_DIM_2D_ARRAY => Some(Self::D2Array),
            _ => None,
        }
    }

    pub(super) const fn index(self) -> usize {
        self as usize
    }

    /// SPIR-V `(Dim, Arrayed)` operands for `OpTypeImage`.
    pub(super) const fn spirv_dim_arrayed(self) -> (u32, u32) {
        match self {
            Self::D1 => (0, 0),
            Self::D1Array => (0, 1),
            Self::D2 => (1, 0),
            Self::D2Array => (1, 1),
            Self::D3 => (2, 0),
            Self::Cube => (3, 0),
            Self::CubeArray => (3, 1),
        }
    }

    /// Coordinate component count passed to SPIR-V `OpImage*` instructions.
    pub(super) const fn components(self) -> u8 {
        match self {
            Self::D1 => 1,
            Self::D1Array | Self::D2 => 2,
            Self::D2Array | Self::D3 | Self::Cube => 3,
            Self::CubeArray => 4,
        }
    }

    /// Spatial axis count (excluding array layers/cubes) for mip extent scaling.
    pub(super) const fn spatial_components(self) -> usize {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray => 2,
            Self::D3 => 3,
        }
    }

    /// GFX10 MIMG address coordinate count (3 for Cube/CubeArray: `(s, t, face_id)`).
    pub(super) const fn mimg_coords(self) -> u8 {
        match self {
            Self::D1 => 1,
            Self::D1Array | Self::D2 => 2,
            Self::D2Array | Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    /// Derivative vector component count for `_d` / `OpImageSampleExplicitLod Grad`.
    pub(super) const fn grad_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    /// GFX10 MIMG derivative component count in VADDR (Cube uses 2D `(ds, dt)`).
    pub(super) const fn mimg_grad_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray => 2,
            Self::D3 => 3,
        }
    }

    /// Offset scalar/vector component count for `ConstOffset`.
    pub(super) const fn offset_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 => 3,
            Self::Cube | Self::CubeArray => 0,
        }
    }

    /// Non-arrayed spatial coordinate count for `OpImageQueryLod`.
    pub(super) const fn query_lod_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    pub(super) const fn is_1d(self) -> bool {
        matches!(self, Self::D1 | Self::D1Array)
    }

    pub(super) const fn is_cube(self) -> bool {
        matches!(self, Self::Cube | Self::CubeArray)
    }

    pub(super) const fn is_storage_supported(self) -> bool {
        !matches!(self, Self::Cube | Self::CubeArray)
    }
}
