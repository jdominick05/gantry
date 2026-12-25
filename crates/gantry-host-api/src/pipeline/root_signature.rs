use crate::descriptor::{DescriptorKind, SamplerDesc, SamplerDescEx};
use crate::error::{GpuError, GpuResult};

/// One root signature parameter.
///
/// The first five forms are the D3D12-family taxonomy every host can express:
/// inline constants, a single-buffer CBV/SRV/UAV descriptor, and a table over a
/// descriptor heap. A table may name several ranges, which is what a shader's
/// `t0`/`t1` register window needs when its heaps differ. The two heap roots
/// (RFC 0013) are optional: a host reports them through
/// [`Features::descriptor_heap_roots`](crate::device::Features::descriptor_heap_roots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RootParameter<'a> {
    /// A block of 32-bit constants bound inline.
    Constants {
        /// The first shader register the block occupies.
        shader_register: u32,
        /// The register space (namespace) the register lives in.
        register_space: u32,
        /// The block's length in 32-bit words.
        dword_count: u32,
    },
    /// A single constant-buffer view, addressed as a GPU address.
    Cbv {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A single shader-resource view, addressed as a GPU address.
    Srv {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A single unordered-access view, addressed as a GPU address.
    Uav {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A descriptor table over one or more heap ranges.
    Table {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
        /// The heap ranges the table spans, in register order.
        ranges: &'a [TableRange],
    },
    /// The whole shader-visible CBV/SRV/UAV heap, indexed directly by the
    /// shader (RFC 0013; D3D12's `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` root
    /// signature flag, SM 6.6 `ResourceDescriptorHeap[i]`).
    ///
    /// It has no register and no register space: D3D12 reaches the heap
    /// "without requiring resource binding locations". It still takes a root
    /// parameter index like any other parameter, so the numbering a caller's
    /// `set_root_*` calls use is the one the layout gave it. The heap itself
    /// comes from [`HostGpu::set_descriptor_heaps`](crate::HostGpu::set_descriptor_heaps);
    /// there is no `set_root_heap`, and a `set_root_*` call that names this
    /// parameter is `InvalidArgument("root parameter kind mismatch")`. At most
    /// one per signature ([`RootParameter::check_heap_roots`]). Requires
    /// [`Features::descriptor_heap_roots`](crate::device::Features::descriptor_heap_roots);
    /// a host without it answers `Unsupported("descriptor heap roots")` from
    /// signature creation.
    ResourceHeap,
    /// The whole shader-visible sampler heap, indexed directly by the shader
    /// (RFC 0013; D3D12's `SAMPLER_HEAP_DIRECTLY_INDEXED` flag,
    /// `SamplerDescriptorHeap[i]`). Same rules as
    /// [`RootParameter::ResourceHeap`].
    SamplerHeap,
}

impl RootParameter<'_> {
    /// Whether this is a [`ResourceHeap`](Self::ResourceHeap) or a
    /// [`SamplerHeap`](Self::SamplerHeap) root.
    pub const fn is_heap_root(&self) -> bool {
        matches!(self, Self::ResourceHeap | Self::SamplerHeap)
    }

    /// The shared heap-root row of a signature (RFC 0013 sections 9.1 and 14):
    /// a second `ResourceHeap`, or a second `SamplerHeap`, is
    /// `InvalidArgument("duplicate heap root")`.
    ///
    /// It looks at the parameter kinds alone and calls no device, so a host
    /// that accepts heap roots runs it once, over the whole slice, before its
    /// budget rows, and a host that refuses them
    /// (`Unsupported("descriptor heap roots")`) never reaches it.
    pub fn check_heap_roots(parameters: &[RootParameter<'_>]) -> GpuResult<()> {
        let count = |wanted: fn(&RootParameter<'_>) -> bool| {
            parameters
                .iter()
                .filter(|parameter| wanted(parameter))
                .count()
        };
        if count(|p| matches!(p, RootParameter::ResourceHeap)) > 1
            || count(|p| matches!(p, RootParameter::SamplerHeap)) > 1
        {
            return Err(GpuError::InvalidArgument("duplicate heap root"));
        }
        Ok(())
    }
}

/// One contiguous register range of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableRange {
    /// The kind of descriptor the range holds.
    pub kind: DescriptorKind,
    /// The number of consecutive descriptors, starting at the table's first
    /// register.
    pub count: u32,
}

impl TableRange {
    /// A range of `count` descriptors of `kind`.
    pub const fn new(kind: DescriptorKind, count: u32) -> Self {
        Self { kind, count }
    }
}

/// A sampler baked into the root signature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticSampler {
    /// The shader register the sampler answers at.
    pub shader_register: u32,
    /// The register space.
    pub register_space: u32,
    /// The sampler state.
    pub desc: SamplerDesc,
}

/// An extended sampler baked into the root signature (RFC 0012 section 13):
/// [`StaticSampler`]'s fields with a [`SamplerDescEx`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticSamplerEx {
    /// The shader register the sampler answers at.
    pub shader_register: u32,
    /// The register space.
    pub register_space: u32,
    /// The sampler state.
    pub desc: SamplerDescEx,
}

/// A root signature to create.
///
/// `parameters` and every `Table`'s ranges are borrowed for the duration of the
/// call only; a host copies what it needs, so the description never has to
/// outlive [`HostGpu::create_root_signature`](crate::HostGpu::create_root_signature).
#[derive(Clone, Copy, Debug)]
pub struct RootSignatureDesc<'a> {
    /// Parameters in root-parameter order.
    pub parameters: &'a [RootParameter<'a>],
    /// Samplers the signature provides without a sampler heap.
    pub static_samplers: &'a [StaticSampler],
}

impl<'a> RootSignatureDesc<'a> {
    /// A signature from the given parameters and no static samplers.
    pub const fn new(parameters: &'a [RootParameter<'a>]) -> Self {
        Self {
            parameters,
            static_samplers: &[],
        }
    }

    /// The same signature plus static samplers.
    pub const fn with_static_samplers(mut self, samplers: &'a [StaticSampler]) -> Self {
        self.static_samplers = samplers;
        self
    }
}

/// A root signature to create with extended static samplers, for
/// [`HostGpu::create_root_signature_ex`](crate::HostGpu::create_root_signature_ex).
///
/// The same fields as [`RootSignatureDesc`], with [`StaticSamplerEx`]es; the
/// two share one register space, so a register is one sampler whichever
/// description names it.
#[derive(Clone, Copy, Debug)]
pub struct RootSignatureDescEx<'a> {
    /// Parameters in root-parameter order.
    pub parameters: &'a [RootParameter<'a>],
    /// Samplers the signature provides without a sampler heap.
    pub static_samplers: &'a [StaticSamplerEx],
}

impl<'a> RootSignatureDescEx<'a> {
    /// A signature from the given parameters and no static samplers.
    pub const fn new(parameters: &'a [RootParameter<'a>]) -> Self {
        Self {
            parameters,
            static_samplers: &[],
        }
    }

    /// The same signature plus extended static samplers.
    pub const fn with_static_samplers(mut self, samplers: &'a [StaticSamplerEx]) -> Self {
        self.static_samplers = samplers;
        self
    }
}
