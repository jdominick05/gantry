//! V4: the portable conformance profile against hosts that are not the mock.
//!
//! `Probe` is a test-only host type. It owns a `MockHost` and forwards every
//! `HostGpu` call to it, except that:
//!
//! - it reports the identity it was given;
//! - it refuses, with a named `GpuError::Unsupported`, the shader formats and
//!   the presentation it was told not to support;
//! - it can allocate fresh slots: a freed buffer or view slot is not the next
//!   one handed out, and each host a factory makes starts at a different
//!   buffer id;
//! - it applies RFC 0008's shared root-signature register rows, and
//!   optionally refuses mixed sampler/view tables, structured or typed buffer
//!   views, and root bindings with no pipeline bound, as a Vulkan host must;
//! - it can report `Features::minimal()` (one mip, one array layer) and
//!   refuse textures past those limits;
//! - it can reword every `InvalidArgument`/`Unsupported` reason the mock
//!   returns, keeping the category, and report acquired back buffers in
//!   reverse order instead of the mock's round robin;
//! - it can report two refusals whose category the documentation does not
//!   name in another category;
//! - it can opt in to the mesh-shader group (RFC 0014), reporting the flag and
//!   answering the four mesh entry points by the rules the trait and the RFC
//!   document, so the conformance case's behaviour half runs on a host;
//! - it can check modules and windows like a real GPU host: a stage that is
//!   not a real module (the suite's placeholders included) and a swapchain
//!   on handles other than its window are refused with `InvalidArgument`,
//!   which the portable profile does not skip.
//!
//! The module-checking probes stand in for a real host's own test: they run
//! the unchanged suite through `conformance_with_fixtures`, with the built-in
//! `MinimalSpirv` modules or the host's own DXIL and a caller window, and pass
//! only because the fixtures replace the placeholders (#143).
//!
//! The portable profile runs only the contract cases; the MockHost-policy
//! cases are skipped, and `tests/mock_host.rs` runs all 25 exactly.
//!
//! It keeps no `Counters`, so it can only run the portable entry point,
//! `conformance`; the counter assertions and the exact profile stay with
//! `tests/mock_host.rs`.
//!
//! The runs below prove the portable paths the exact oracle cannot: a D3D12
//! identity, the host's native shader format (never both), a named refusal
//! that skips only what depends on the refused object, and no dependence on
//! the mock's allocation order. Each probe records what the suite asked it
//! for, so the tests check the format choice instead of inferring it from a
//! pass, and one test checks that the fresh-slot policy really differs from
//! the mock's.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::conformance::fixture::{
    SPIRV_COMPUTE, SPIRV_ENTRY_POINT, SPIRV_FRAGMENT, SPIRV_MESH, SPIRV_VERTEX,
};
use gantry_host_api::conformance::{
    FixtureShader, Fixtures, MinimalSpirv, ShaderProvider, ShaderRequest,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerDesc, TextureViewSlots,
};
use gantry_host_api::device::{
    AdapterInfo, Api, DeviceInfo, Features, HostImportBudget, HostMemoryStats, MemoryBudgetUsage,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx,
    MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderFormat, ShaderStage,
    StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SurfaceTarget, SwapchainDesc};
use gantry_host_api::trace::RecordingHost;
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress, GpuError,
    GpuResult, GraphicsPipelineId, HostGpu, MappedRange, RootSignatureId, SwapchainId,
    SwapchainInfo, TextureId, TextureViewId, conformance, conformance_with_fixtures,
};

/// What a probe reports and what it consumes.
#[derive(Clone, Copy)]
struct Shape {
    /// The identity `adapter_info` reports.
    api: Api,
    /// Whether pipelines with DXIL stages are created.
    dxil: bool,
    /// Whether pipelines with SPIR-V stages are created.
    spirv: bool,
    /// Whether swapchains are created.
    presents: bool,
    /// Whether the probe avoids the mock's allocation order: a freed buffer or
    /// view slot is not the next one handed out, and each host a factory
    /// makes starts its buffer ids at a different slot.
    fresh_slots: bool,
    /// Whether a descriptor table that mixes samplers with views is refused
    /// with RFC 0008's named `Unsupported`. Register overlaps are always
    /// refused.
    refuses_mixed_tables: bool,
    /// Whether RFC 0008's VkHost binding rows apply: a structured or typed
    /// buffer view is refused with a named `Unsupported`, and a root binding
    /// on a graphics or compute list with no pipeline bound is refused with
    /// `InvalidArgument("root binding without a pipeline")`.
    rfc0008_bindings: bool,
    /// Whether the probe reports `Features::minimal()` (one mip, one array
    /// layer) and refuses, with `OutOfRange` after the mock's own checks, a
    /// texture those limits do not admit.
    minimal_limits: bool,
    /// Whether every `InvalidArgument` and `Unsupported` the mock returns is
    /// reworded, keeping its category, the way another host would phrase the
    /// same refusal.
    rewords_errors: bool,
    /// Whether acquired back buffers are reported in reverse order (index
    /// `i` as `image_count - 1 - i`) instead of the mock's round robin.
    reverses_images: bool,
    /// Whether two refusals whose category the documentation does not name
    /// are reported in another category: an indexed draw past the bound
    /// indices as `InvalidArgument` instead of `OutOfRange`, and a texture the
    /// mock refuses with `InvalidArgument` (an inexpressible sample count) as
    /// `Unsupported`.
    recategorizes: bool,
    /// Whether every stage must be a real module, the way a real host's
    /// shader consumer fails on bytes that are not one: a SPIR-V stage must
    /// be a well-formed module whose one entry point has the stage's
    /// execution model and the requested name and that declares no
    /// descriptor set or binding, and a DXIL stage must be `PROBE_DXIL`, the
    /// container this host supplies itself. Anything else is refused with
    /// `InvalidArgument`, which the portable profile does not skip.
    checks_modules: bool,
    /// The one window the probe presents to, when set: any other target is
    /// refused with `InvalidArgument`, the way a real host fails on handles
    /// that name no window.
    window: Option<SurfaceTarget>,
}

/// What the suite asked for, summed over every probe one factory made.
#[derive(Default)]
struct Requests {
    /// Shader stages handed to a pipeline in DXIL.
    dxil_stages: AtomicUsize,
    /// Shader stages handed to a pipeline in SPIR-V.
    spirv_stages: AtomicUsize,
    /// Pipelines refused because a stage's format is not consumed.
    refused_pipelines: AtomicUsize,
    /// Swapchains requested.
    swapchains: AtomicUsize,
    /// Swapchains refused because the probe does not present.
    refused_swapchains: AtomicUsize,
    /// Probes made so far; a fresh-slot probe skews its first buffer id by it.
    hosts: AtomicUsize,
    /// Root signatures requested.
    signatures: AtomicUsize,
    /// Root signatures refused by the RFC 0008 rules.
    refused_signatures: AtomicUsize,
    /// Root bindings forwarded with a pipeline bound.
    bound_root_bindings: AtomicUsize,
    /// Root bindings refused because no pipeline was bound.
    refused_root_bindings: AtomicUsize,
    /// Descriptor writes refused for a structured or typed buffer view.
    refused_buffer_views: AtomicUsize,
    /// Textures the mock accepted but the reported minimal limits do not.
    refused_textures: AtomicUsize,
    /// Pipelines refused because a stage is not a real module.
    refused_modules: AtomicUsize,
    /// Swapchains refused because the target is not the probe's window.
    refused_windows: AtomicUsize,
    /// Mesh pipelines the mesh-opted-in probe created.
    mesh_pipelines: AtomicUsize,
    /// Mesh draws (direct and indirect) the mesh-opted-in probe recorded.
    mesh_draws: AtomicUsize,
}

/// A register class from RFC 0008 section 3.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    B,
    T,
    U,
    S,
}

fn class_of(kind: DescriptorKind) -> Class {
    match kind {
        DescriptorKind::ConstantBufferView => Class::B,
        DescriptorKind::ShaderResourceView => Class::T,
        DescriptorKind::UnorderedAccessView => Class::U,
        DescriptorKind::Sampler => Class::S,
        #[allow(unreachable_patterns)]
        other => panic!("the probe does not know descriptor kind {other:?}"),
    }
}

/// RFC 0008 section 7.3's shared `create_root_signature` rows for registers,
/// in its order. Per parameter, a table that mixes samplers with views is
/// refused with a named `Unsupported` when `refuse_mixed`. Across the
/// signature, two register ranges of one class in one space must not overlap
/// (section 3), which is an `InvalidArgument` every host returns.
fn shared_register_rows(desc: &RootSignatureDesc<'_>, refuse_mixed: bool) -> GpuResult<()> {
    // (class, space, first register, one past the last register)
    let mut ranges: Vec<(Class, u32, u64, u64)> = Vec::new();
    let mut occupy = |class: Class, space: u32, first: u32, count: u32| {
        let first = u64::from(first);
        ranges.push((class, space, first, first + u64::from(count)));
    };
    for parameter in desc.parameters {
        match *parameter {
            RootParameter::Constants {
                shader_register,
                register_space,
                ..
            }
            | RootParameter::Cbv {
                shader_register,
                register_space,
            } => occupy(Class::B, register_space, shader_register, 1),
            RootParameter::Srv {
                shader_register,
                register_space,
            } => occupy(Class::T, register_space, shader_register, 1),
            RootParameter::Uav {
                shader_register,
                register_space,
            } => occupy(Class::U, register_space, shader_register, 1),
            RootParameter::Table {
                shader_register,
                register_space,
                ranges: table,
            } => {
                let samplers = table.iter().any(|range| class_of(range.kind) == Class::S);
                let views = table.iter().any(|range| class_of(range.kind) != Class::S);
                if refuse_mixed && samplers && views {
                    return Err(GpuError::Unsupported(
                        "descriptor table mixes samplers and views",
                    ));
                }
                // Ranges of one class run on from the table's register.
                let mut next = [0u32; 4];
                for range in table {
                    let class = class_of(range.kind);
                    let offset = &mut next[class as usize];
                    occupy(
                        class,
                        register_space,
                        shader_register + *offset,
                        range.count,
                    );
                    *offset += range.count;
                }
            }
            #[allow(unreachable_patterns)]
            other => panic!("the probe does not know root parameter {other:?}"),
        }
    }
    for sampler in desc.static_samplers {
        occupy(Class::S, sampler.register_space, sampler.shader_register, 1);
    }
    for (index, a) in ranges.iter().enumerate() {
        for b in &ranges[..index] {
            if a.0 == b.0 && a.1 == b.1 && a.2 < b.3 && b.2 < a.3 {
                return Err(GpuError::InvalidArgument("root register overlap"));
            }
        }
    }
    Ok(())
}

impl Requests {
    fn get(counter: &AtomicUsize) -> usize {
        counter.load(Ordering::Relaxed)
    }
}

/// The buffer a fresh-slot probe creates to occupy a slot.
fn hidden_buffer() -> BufferDesc {
    BufferDesc::new(4, BufferUsage::STAGING)
}

/// The DXIL a module-checking probe accepts: a stand-in for the container a
/// D3D12 host's own toolchain compiles, which this crate cannot write out by
/// hand. The probe supplies it through its own `ShaderProvider`.
const PROBE_DXIL: &[u8] = b"DXBC: probe-supplied stand-in container";

/// The window a presenting probe test registers. The probe treats these
/// handles as its window; any other target names no window.
const PROBE_WINDOW: SurfaceTarget = SurfaceTarget::win32(0x0000_0A11, 0x0000_0B22);

/// Check `words` the way a SPIR-V consumer would before it builds a pipeline
/// stage from them: a header, whole instructions, exactly one entry point,
/// with `model` and `entry_point`, that names a function the module defines,
/// and no descriptor set or binding decoration.
fn check_spirv(words: &[u32], model: u32, entry_point: &str) -> Result<(), &'static str> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("not a spir-v module");
    }
    if !(0x0001_0000..=0x0001_0600).contains(&words[1]) || words[1] & 0xFF != 0 {
        return Err("spir-v version");
    }
    let (bound, mut at) = (words[3], 5);
    let mut entry = None;
    let mut functions = Vec::new();
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err("spir-v instruction length");
        }
        let operands = &words[at + 1..at + count];
        match words[at] & 0xFFFF {
            // OpEntryPoint: model, id, NUL-terminated name.
            15 if operands.len() >= 3 => {
                if entry.is_some() {
                    return Err("more than one entry point");
                }
                let bytes: Vec<u8> = operands[2..]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                let Some(end) = bytes.iter().position(|&byte| byte == 0) else {
                    return Err("entry point name");
                };
                entry = Some((operands[0], operands[1], bytes[..end].to_vec()));
            }
            // OpFunction: result type, result id, control, type.
            54 if operands.len() == 4 => functions.push(operands[1]),
            // OpDecorate <target> Binding (33) / DescriptorSet (34).
            71 if matches!(operands.get(1), Some(33 | 34)) => {
                return Err("shader declares a descriptor binding");
            }
            _ => {}
        }
        at += count;
    }
    let Some((found_model, id, name)) = entry else {
        return Err("no entry point");
    };
    if found_model != model {
        return Err("entry point stage");
    }
    if name != entry_point.as_bytes() {
        return Err("entry point name");
    }
    if id >= bound || !functions.contains(&id) {
        return Err("entry point function");
    }
    Ok(())
}

/// Check one pipeline stage the way a module-checking probe does.
fn check_stage(stage: &ShaderDesc<'_>) -> Result<(), &'static str> {
    match stage.code {
        ShaderCode::Dxil(bytes) if bytes == PROBE_DXIL => Ok(()),
        ShaderCode::Dxil(_) => Err("not this host's dxil container"),
        ShaderCode::Spirv(words) => {
            let model = match stage.stage {
                ShaderStage::Vertex => 0,
                ShaderStage::Fragment => 4,
                ShaderStage::Compute => 5,
                // `TaskEXT` and `MeshEXT`.
                ShaderStage::Task => 5364,
                ShaderStage::Mesh => 5365,
                _ => return Err("stage"),
            };
            check_spirv(words, model, stage.entry_point)
        }
    }
}

/// A host type of its own: a mock behind a different identity, capability set
/// and, optionally, allocation order.
struct Probe {
    inner: MockHost,
    adapter: AdapterInfo,
    /// The limits the probe reports: the mock's, or `Features::minimal()`.
    features: Features,
    shape: Shape,
    seen: Arc<Requests>,
    /// A texture the caller never sees, for the view slots a fresh-slot probe
    /// burns.
    hidden_texture: Option<TextureId>,
    /// Each live command list's kind and whether a pipeline is bound in its
    /// current recording.
    lists: Mutex<HashMap<CommandListId, (CommandListKind, bool)>>,
    /// The mesh pipelines this probe made, when it opted in to the mesh group
    /// (`None` keeps the trait's defaults).
    meshes: Option<Mutex<HashSet<GraphicsPipelineId>>>,
    /// Whether the probe implements `create_graphics_pipeline_ex` (false keeps
    /// the trait's default `Unsupported("subgroup size")`).
    graphics_subgroup_sizes: bool,
    /// Optional live memory budget usage override for testing the `Some` path
    /// through forwarding wrappers (`None` forwards to `self.inner`).
    memory_budget_usage: Option<MemoryBudgetUsage>,
    /// The same for `host_import_budget`.
    host_import_budget: Option<HostImportBudget>,
    /// The same for `memory_stats`.
    memory_stats: Option<HostMemoryStats>,
}

impl Probe {
    fn new(shape: Shape, seen: &Arc<Requests>) -> Self {
        let inner = MockHost::new();
        let adapter = AdapterInfo {
            api: shape.api,
            ..inner.adapter_info().clone()
        };
        let made_before = seen.hosts.fetch_add(1, Ordering::Relaxed);
        let mut hidden_texture = None;
        if shape.fresh_slots {
            for _ in 0..made_before {
                inner.create_buffer(&hidden_buffer()).unwrap();
            }
            hidden_texture = Some(
                inner
                    .create_texture(&TextureDesc::texture_2d(
                        1,
                        1,
                        Format::R8Unorm,
                        TextureUsage::SAMPLED,
                    ))
                    .unwrap(),
            );
        }
        let features = if shape.minimal_limits {
            Features::minimal()
        } else {
            *inner.features()
        };
        Self {
            inner,
            adapter,
            features,
            shape,
            seen: Arc::clone(seen),
            hidden_texture,
            lists: Mutex::new(HashMap::new()),
            meshes: None,
            graphics_subgroup_sizes: false,
            memory_budget_usage: None,
            host_import_budget: None,
            memory_stats: None,
        }
    }

    /// The same host with RFC 0014's mesh group implemented: the flag is true,
    /// and `indirect` says whether it also reports indirect draws.
    fn with_meshes(mut self, indirect: bool) -> Self {
        self.features.mesh_shaders = true;
        self.features.indirect_draws = indirect;
        self.meshes = Some(Mutex::new(HashSet::new()));
        self
    }

    /// The same host opting in to `create_graphics_pipeline_ex` (accepting
    /// widths 32 and 64, refusing invalid arguments and unsupported widths).
    fn with_graphics_subgroup_sizes(mut self) -> Self {
        self.graphics_subgroup_sizes = true;
        self
    }

    /// The same host returning a live `MemoryBudgetUsage` snapshot.
    fn with_memory_budget_usage(mut self, usage: MemoryBudgetUsage) -> Self {
        self.memory_budget_usage = Some(usage);
        self
    }

    /// The same host returning a set `HostImportBudget`.
    fn with_host_import_budget(mut self, budget: HostImportBudget) -> Self {
        self.host_import_budget = Some(budget);
        self
    }

    /// The same host returning a `HostMemoryStats` snapshot.
    fn with_memory_stats(mut self, stats: HostMemoryStats) -> Self {
        self.memory_stats = Some(stats);
        self
    }

    /// The mock's result with its reason strings reworded, when the probe
    /// rewords: the category is kept, the wording is the probe's own.
    fn reword<T>(&self, result: GpuResult<T>) -> GpuResult<T> {
        if !self.shape.rewords_errors {
            return result;
        }
        result.map_err(|error| match error {
            GpuError::InvalidArgument(_) => GpuError::InvalidArgument("probe: rule broken"),
            GpuError::Unsupported(_) => GpuError::Unsupported("probe: capability missing"),
            other => other,
        })
    }

    /// Move a refusal from one category to another when the probe
    /// recategorizes; a documented category such as `InvalidHandle` is left
    /// alone.
    fn recategorize<T>(&self, result: GpuResult<T>, from: GpuError, to: GpuError) -> GpuResult<T> {
        match result {
            Err(error)
                if self.shape.recategorizes
                    && std::mem::discriminant(&error) == std::mem::discriminant(&from) =>
            {
                Err(to)
            }
            other => other,
        }
    }

    /// Report back buffer `i` as `image_count - 1 - i` when the probe
    /// reverses images. The map is its own inverse, so `present` applies it
    /// again to hand the mock back its own index; an image outside the
    /// swapchain is left alone for the mock to refuse.
    fn flip(&self, swapchain: SwapchainId, image: AcquiredImage) -> AcquiredImage {
        if !self.shape.reverses_images {
            return image;
        }
        match self.inner.swapchain_info(swapchain) {
            Ok(info) if info.contains(image.index) => AcquiredImage {
                index: info.image_count - 1 - image.index,
                ..image
            },
            _ => image,
        }
    }

    /// Mark whether `list`'s current recording has a pipeline bound.
    fn set_bound(&self, list: CommandListId, bound: bool) {
        if let Some(entry) = self.lists.lock().unwrap().get_mut(&list) {
            entry.1 = bound;
        }
    }

    /// RFC 0008's VkHost row: a root binding on a graphics or compute list
    /// needs a bound pipeline. A copy list is left to the mock, whose kind
    /// refusal comes first.
    fn root_binding(&self, list: CommandListId) -> GpuResult<()> {
        if !self.shape.rfc0008_bindings {
            return Ok(());
        }
        let state = self.lists.lock().unwrap().get(&list).copied();
        match state {
            Some((kind, false)) if kind != CommandListKind::Copy => {
                self.seen
                    .refused_root_bindings
                    .fetch_add(1, Ordering::Relaxed);
                Err(GpuError::InvalidArgument("root binding without a pipeline"))
            }
            Some((_, true)) => {
                self.seen
                    .bound_root_bindings
                    .fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Occupy one buffer slot the caller never sees, so a slot the caller
    /// freed is not the next one it is handed.
    fn burn_buffer_slot(&self) {
        if self.shape.fresh_slots {
            self.inner.create_buffer(&hidden_buffer()).unwrap();
        }
    }

    /// The same for a view slot.
    fn burn_view_slot(&self) {
        if let Some(texture) = self.hidden_texture {
            self.inner
                .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8Unorm))
                .unwrap();
        }
    }

    /// Record each stage's format, and refuse the pipeline with a named
    /// `Unsupported` if this probe does not consume one of them, the way a
    /// host without that shader consumer answers. A module-checking probe
    /// then refuses, with `InvalidArgument`, a stage that is not a real
    /// module.
    fn consume(&self, stages: &[ShaderDesc<'_>]) -> GpuResult<()> {
        let mut consumed = true;
        for stage in stages {
            let (counter, accepted) = match stage.code.format() {
                ShaderFormat::Dxil => (&self.seen.dxil_stages, self.shape.dxil),
                ShaderFormat::Spirv => (&self.seen.spirv_stages, self.shape.spirv),
            };
            counter.fetch_add(1, Ordering::Relaxed);
            consumed &= accepted;
        }
        if !consumed {
            self.seen.refused_pipelines.fetch_add(1, Ordering::Relaxed);
            return Err(GpuError::Unsupported("shader format"));
        }
        if self.shape.checks_modules {
            if let Some(what) = stages.iter().find_map(|stage| check_stage(stage).err()) {
                self.seen.refused_modules.fetch_add(1, Ordering::Relaxed);
                return Err(GpuError::InvalidArgument(what));
            }
        }
        Ok(())
    }
}

impl HostGpu for Probe {
    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.memory_budget_usage
            .or_else(|| self.inner.memory_budget_usage())
    }

    fn host_import_budget(&self) -> Option<HostImportBudget> {
        self.host_import_budget
            .or_else(|| self.inner.host_import_budget())
    }

    fn memory_stats(&self) -> Option<HostMemoryStats> {
        self.memory_stats.or_else(|| self.inner.memory_stats())
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.burn_buffer_slot();
        self.reword(self.inner.create_buffer(desc))
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer)
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.reword(self.inner.buffer_desc(buffer))
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.reword(self.inner.buffer_address(buffer))
    }

    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        self.reword(self.inner.buffer_host_ptr(buffer))
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.reword(self.inner.map_buffer(buffer, offset, size))
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range)
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        // RFC 0011: an `A8Unorm` texture follows the rule the probe reports.
        // The mock's own rule is native for every colour usage; the probe may
        // report `A8Support::NONE`, and then it refuses by name, as a host
        // that has no alpha-only storage does.
        if desc.format == Format::A8Unorm && self.features.a8.path(desc).is_none() {
            return Err(GpuError::Unsupported("texture format usage: A8Unorm"));
        }
        if desc.format.is_block_compressed() && !self.features.texture_compression_bc {
            return Err(GpuError::Unsupported("texture compression bc"));
        }
        // The mock's own checks first, so its named refusals keep their
        // order; then the reported limits, as the mock orders them.
        let texture = self.recategorize(
            self.reword(self.inner.create_texture(desc)),
            GpuError::InvalidArgument(""),
            GpuError::Unsupported("probe: texture cannot be expressed"),
        )?;
        if !self.features.accepts_texture(desc) {
            self.inner.destroy_texture(texture);
            self.seen.refused_textures.fetch_add(1, Ordering::Relaxed);
            return Err(GpuError::OutOfRange);
        }
        Ok(texture)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture)
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.reword(self.inner.texture_desc(texture))
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.burn_view_slot();
        self.reword(self.inner.create_texture_view(desc))
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view)
    }

    fn texture_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        self.inner.texture_view_slots(view)
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.reword(self.inner.create_descriptor_heap(desc))
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap)
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        for descriptor in descriptors {
            let (view, counted) = match descriptor {
                Descriptor::Buffer(view) if self.shape.rfc0008_bindings => (view, false),
                Descriptor::CountedBuffer { view, .. } => (view, true),
                _ => continue,
            };
            // A view the mock itself refuses is left to it.
            if (view.format.is_none() && view.address % 4 != 0)
                || (view.stride != 0
                    && (view.format.is_some() || view.size % u64::from(view.stride) != 0))
            {
                continue;
            }
            let refusal = if view.format.is_some() && !self.features.typed_buffer_views {
                Some("typed buffer view")
            } else if view.stride > 0x3FFF {
                Some("structured buffer stride")
            } else if view.stride != 0 && (view.size / u64::from(view.stride)) > u64::from(u32::MAX)
            {
                Some("buffer view size")
            } else if counted && !self.features.buffer_counters {
                Some("buffer counter")
            } else {
                None
            };
            if let Some(what) = refusal {
                self.seen
                    .refused_buffer_views
                    .fetch_add(1, Ordering::Relaxed);
                return Err(GpuError::Unsupported(what));
            }
        }
        self.reword(self.inner.write_descriptors(heap, first, descriptors))
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.reword(self.inner.copy_descriptors(copies))
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range)
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.seen.signatures.fetch_add(1, Ordering::Relaxed);
        if let Err(refusal) = shared_register_rows(desc, self.shape.refuses_mixed_tables) {
            self.seen.refused_signatures.fetch_add(1, Ordering::Relaxed);
            return Err(refusal);
        }
        self.reword(self.inner.create_root_signature(desc))
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature)
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.consume(&[desc.vertex, desc.fragment])?;
        self.reword(self.inner.create_graphics_pipeline(desc))
    }

    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if !self.graphics_subgroup_sizes {
            return Err(GpuError::Unsupported("subgroup size"));
        }
        for width in [desc.vertex_subgroup_size, desc.fragment_subgroup_size]
            .into_iter()
            .flatten()
        {
            if width == 0 || !width.is_power_of_two() {
                return Err(GpuError::InvalidArgument("subgroup size"));
            }
            if width != 32 && width != 64 {
                return Err(GpuError::Unsupported("subgroup size"));
            }
        }
        self.consume(&[desc.base.vertex, desc.base.fragment])?;
        self.reword(self.inner.create_graphics_pipeline(&desc.base))
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline)
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.consume(&[desc.shader])?;
        self.reword(self.inner.create_compute_pipeline(desc))
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline)
    }

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let list = self.reword(self.inner.create_command_list(kind))?;
        self.lists.lock().unwrap().insert(list, (kind, false));
        Ok(list)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.lists.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list)
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.reword(self.inner.begin_command_list(list))?;
        self.set_bound(list, false);
        Ok(())
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.reword(self.inner.end_command_list(list))
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.reword(self.inner.reset_command_list(list))?;
        self.set_bound(list, false);
        Ok(())
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.reword(self.inner.barriers(list, barriers))
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.reword(self.inner.copy_buffer(list, copy))
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.reword(self.inner.copy_texture(list, copy))
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.reword(self.inner.copy_buffer_to_texture(list, copy))
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.reword(self.inner.copy_texture_to_buffer(list, copy))
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.reword(self.inner.clear_render_target(list, view, color))
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.reword(self.inner.clear_depth_stencil(list, view, depth, stencil))
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.reword(self.inner.begin_render_pass(list, desc))
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.reword(self.inner.end_render_pass(list))
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.reword(self.inner.set_viewports(list, viewports))
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.reword(self.inner.set_scissors(list, scissors))
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.reword(self.inner.bind_graphics_pipeline(list, pipeline))?;
        self.set_bound(list, true);
        Ok(())
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.reword(self.inner.bind_compute_pipeline(list, pipeline))?;
        self.set_bound(list, true);
        Ok(())
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.root_binding(list)?;
        self.reword(self.inner.set_root_constants(list, constants))
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.root_binding(list)?;
        self.reword(self.inner.set_root_descriptor(list, descriptor))
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.root_binding(list)?;
        self.reword(self.inner.set_descriptor_table(list, table))
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.reword(self.inner.set_vertex_buffers(list, first_slot, views))
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.reword(self.inner.set_index_buffer(list, view))
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.reword(self.inner.draw(list, args))
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.recategorize(
            self.reword(self.inner.draw_indexed(list, args)),
            GpuError::OutOfRange,
            GpuError::InvalidArgument("probe: draw past the bound indices"),
        )
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.reword(self.inner.dispatch(list, args))
    }

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.reword(self.inner.create_fence(initial_value))
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence)
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.reword(self.inner.fence_value(fence))
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.reword(self.inner.submit(desc))
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.reword(self.inner.wait_fence(fence, value, timeout_ns))
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.reword(self.inner.signal_fence(fence, value))
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.reword(self.inner.wait_idle())
    }

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.seen.swapchains.fetch_add(1, Ordering::Relaxed);
        if !self.shape.presents {
            self.seen.refused_swapchains.fetch_add(1, Ordering::Relaxed);
            return Err(GpuError::Unsupported("presentation to this surface"));
        }
        if self
            .shape
            .window
            .is_some_and(|window| window != desc.target)
        {
            self.seen.refused_windows.fetch_add(1, Ordering::Relaxed);
            return Err(GpuError::InvalidArgument("no such window"));
        }
        self.reword(self.inner.create_swapchain(desc))
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain)
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.reword(self.inner.swapchain_info(swapchain))
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        let image = self.reword(self.inner.acquire_next_image(swapchain, timeout_ns))?;
        Ok(self.flip(swapchain, image))
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.reword(self.inner.present(swapchain, self.flip(swapchain, image)))
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.reword(self.inner.resize_swapchain(swapchain, width, height))
    }

    // The mesh group (RFC 0014), implemented when the probe opted in and
    // otherwise the trait's own defaults.

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(*desc))
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let Some(meshes) = &self.meshes else {
            return Err(GpuError::Unsupported("mesh shaders"));
        };
        let base = &desc.base;
        if base.task.is_some() {
            return Err(GpuError::Unsupported("task shaders"));
        }
        if base.mesh.stage != ShaderStage::Mesh || base.fragment.stage != ShaderStage::Fragment {
            return Err(GpuError::InvalidArgument("mesh pipeline stages"));
        }
        if desc
            .subgroup_size
            .is_some_and(|size| !size.is_power_of_two())
        {
            return Err(GpuError::Unsupported("mesh subgroup size"));
        }
        if let Some(size) = desc.fragment_subgroup_size {
            if size == 0 || !size.is_power_of_two() {
                return Err(GpuError::InvalidArgument("subgroup size"));
            }
            if size != 32 && size != 64 {
                return Err(GpuError::Unsupported("subgroup size"));
            }
        }
        self.consume(&[base.mesh, base.fragment])?;
        // The mock has no mesh stage: it makes an ordinary pipeline from a
        // stand-in vertex stage, and this probe remembers which ids are mesh.
        let pipeline = self.reword(self.inner.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: base.root_signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(SPIRV_VERTEX),
                SPIRV_ENTRY_POINT,
            ),
            fragment: base.fragment,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: base.render_targets,
            depth_format: base.depth_format,
            depth: base.depth,
            raster: base.raster,
            sample_count: base.sample_count,
        }))?;
        meshes.lock().unwrap().insert(pipeline);
        self.seen.mesh_pipelines.fetch_add(1, Ordering::Relaxed);
        Ok(pipeline)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        if self.meshes.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        if args.x == 0 || args.y == 0 || args.z == 0 {
            return Err(GpuError::InvalidArgument("zero mesh dispatch"));
        }
        // The mock's state rules (a render pass, a bound pipeline) are the
        // stand-in draw's.
        self.reword(self.inner.draw(list, DrawArgs::new(3)))?;
        self.seen.mesh_draws.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        if self.meshes.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        if !self.features.indirect_draws {
            return Err(GpuError::Unsupported("indirect draws"));
        }
        if args.address % 4 != 0 {
            return Err(GpuError::InvalidArgument("indirect draw address alignment"));
        }
        self.reword(self.inner.draw(list, DrawArgs::new(3)))?;
        self.seen.mesh_draws.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Run the portable suite on fresh probes of one shape and return what it asked
/// them for.
fn run_portable(shape: Shape) -> Arc<Requests> {
    let seen = Arc::new(Requests::default());
    conformance(|| Box::new(Probe::new(shape, &seen)));
    seen
}

#[test]
fn a_d3d12_host_gets_dxil_and_may_refuse_presentation() {
    // This probe also allocates fresh slots, so the portable profile must not
    // depend on the mock's slot reuse or on two hosts minting equal ids.
    let seen = run_portable(Shape {
        api: Api::D3d12,
        dxil: true,
        spirv: false,
        presents: false,
        fresh_slots: true,
        refuses_mixed_tables: false,
        rfc0008_bindings: false,
        minimal_limits: false,
        rewords_errors: true,
        reverses_images: false,
        recategorizes: true,
        checks_modules: false,
        window: None,
    });
    // Every root signature passed RFC 0008's register-overlap rule.
    assert!(Requests::get(&seen.signatures) > 0);
    assert_eq!(Requests::get(&seen.refused_signatures), 0);
    // The D3D12 identity passes the portable identity check, and every
    // pipeline arrives in DXIL, its native format, so none is refused and the
    // binds, draws and dispatches behind them all run.
    assert!(Requests::get(&seen.dxil_stages) > 0);
    assert_eq!(Requests::get(&seen.spirv_stages), 0);
    assert_eq!(Requests::get(&seen.refused_pipelines), 0);
    // The portable swapchain case asked, was refused by name, and skipped only
    // what needs the swapchain. (The view-format case that also builds a
    // swapchain is MockHost policy and runs only in the exact profile.)
    assert_eq!(Requests::get(&seen.swapchains), 1);
    assert_eq!(Requests::get(&seen.refused_swapchains), 1);
}

#[test]
fn a_vulkan_host_gets_spirv_and_runs_the_swapchain_path() {
    let seen = run_portable(Shape {
        api: Api::Vulkan,
        dxil: false,
        spirv: true,
        presents: true,
        fresh_slots: false,
        refuses_mixed_tables: false,
        rfc0008_bindings: true,
        minimal_limits: false,
        rewords_errors: true,
        reverses_images: true,
        recategorizes: false,
        checks_modules: false,
        window: None,
    });
    assert!(Requests::get(&seen.signatures) > 0);
    assert_eq!(Requests::get(&seen.refused_signatures), 0);
    // RFC 0008's binding rows: every root binding came after a pipeline was
    // bound, and every buffer view written was raw.
    assert!(Requests::get(&seen.bound_root_bindings) > 0);
    assert_eq!(Requests::get(&seen.refused_root_bindings), 0);
    assert_eq!(Requests::get(&seen.refused_buffer_views), 0);
    // Every pipeline arrives in SPIR-V, including the stages the mock oracle
    // writes in DXIL, so none is refused.
    assert!(Requests::get(&seen.spirv_stages) > 0);
    assert_eq!(Requests::get(&seen.dxil_stages), 0);
    assert_eq!(Requests::get(&seen.refused_pipelines), 0);
    // A host that presents runs the full swapchain path in the portable
    // profile too.
    assert_eq!(Requests::get(&seen.swapchains), 1);
    assert_eq!(Requests::get(&seen.refused_swapchains), 0);
}

#[test]
fn a_host_refusing_every_pipeline_and_surface_passes_the_portable_suite() {
    let seen = run_portable(Shape {
        api: Api::D3d12,
        dxil: false,
        spirv: false,
        presents: false,
        fresh_slots: true,
        refuses_mixed_tables: true,
        rfc0008_bindings: true,
        minimal_limits: true,
        rewords_errors: true,
        reverses_images: false,
        recategorizes: false,
        checks_modules: false,
        window: None,
    });
    // The boot path's table mixes a sampler range with view ranges, and only
    // that signature is refused, by name; no signature overlaps registers.
    assert_eq!(Requests::get(&seen.refused_signatures), 1);
    // With no pipeline ever bound, the suite made no root binding a Vulkan
    // host would refuse; with `minimal_limits` (`typed_buffer_views == false`),
    // the typed-buffer-view case ran its one refusal probe.
    assert_eq!(Requests::get(&seen.refused_root_bindings), 0);
    assert_eq!(Requests::get(&seen.refused_buffer_views), 1);
    // The probe reports one mip and one layer, and the suite asked for no
    // texture past those limits.
    assert_eq!(Requests::get(&seen.refused_textures), 0);
    // The suite still asked in the native format only, and every request was
    // refused by name; the cases skipped what depended on it and passed the
    // rest.
    assert!(Requests::get(&seen.dxil_stages) > 0);
    assert_eq!(Requests::get(&seen.spirv_stages), 0);
    assert!(Requests::get(&seen.refused_pipelines) > 0);
    assert_eq!(Requests::get(&seen.swapchains), 1);
    assert_eq!(Requests::get(&seen.refused_swapchains), 1);
}

#[test]
fn the_probe_applies_the_rfc_0008_register_rules() {
    // The portable runs only prove the suite's signatures are valid if the
    // probe's rules would catch an invalid one. These are the boot path's
    // signature before and after the fix, and section 3's table example.
    let sampler = |register| StaticSampler {
        shader_register: register,
        register_space: 0,
        desc: SamplerDesc::linear_wrap(),
    };
    let constants = RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    };
    let cbv = |register| RootParameter::Cbv {
        shader_register: register,
        register_space: 0,
    };
    let mixed = [
        TableRange::new(DescriptorKind::ShaderResourceView, 4),
        TableRange::new(DescriptorKind::Sampler, 1),
    ];
    let table = |ranges| RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges,
    };
    let overlap = Err(GpuError::InvalidArgument("root register overlap"));

    // Constants and a CBV both at b0.
    let shared_b0 = [constants, cbv(0)];
    assert_eq!(
        shared_register_rows(&RootSignatureDesc::new(&shared_b0), false),
        overlap
    );
    // The table's sampler range is s0, and so is the static sampler.
    let fixed_b = [constants, cbv(1), table(&mixed)];
    let s0 = [sampler(0)];
    let s1 = [sampler(1)];
    assert_eq!(
        shared_register_rows(
            &RootSignatureDesc::new(&fixed_b).with_static_samplers(&s0),
            false
        ),
        overlap
    );
    // The boot path's signature now: b0, b1, t0-t3, s0 and s1.
    let boot = RootSignatureDesc::new(&fixed_b).with_static_samplers(&s1);
    assert_eq!(shared_register_rows(&boot, false), Ok(()));
    // Its table mixes a sampler range with views, which the refusing probe
    // names.
    assert_eq!(
        shared_register_rows(&boot, true),
        Err(GpuError::Unsupported(
            "descriptor table mixes samplers and views"
        ))
    );
    // `pipeline.rs`'s plain-data signature: a two-sampler range is s0-s1, so a
    // static sampler at s1 is inside it and s2 is the first free register.
    let two_samplers = [
        TableRange::new(DescriptorKind::ShaderResourceView, 4),
        TableRange::new(DescriptorKind::Sampler, 2),
    ];
    let plain = [constants, table(&two_samplers)];
    let s2 = [sampler(2)];
    assert_eq!(
        shared_register_rows(
            &RootSignatureDesc::new(&plain).with_static_samplers(&s1),
            false
        ),
        overlap
    );
    assert_eq!(
        shared_register_rows(
            &RootSignatureDesc::new(&plain).with_static_samplers(&s2),
            false
        ),
        Ok(())
    );
    // `[Srv x 4, Srv x 1]` at register 0 is t0-t3 and t4.
    let srvs = [
        TableRange::new(DescriptorKind::ShaderResourceView, 4),
        TableRange::new(DescriptorKind::ShaderResourceView, 1),
    ];
    let srv = |register| RootParameter::Srv {
        shader_register: register,
        register_space: 0,
    };
    let at_t4 = [table(&srvs), srv(4)];
    let at_t5 = [table(&srvs), srv(5)];
    assert_eq!(
        shared_register_rows(&RootSignatureDesc::new(&at_t4), true),
        overlap
    );
    assert_eq!(
        shared_register_rows(&RootSignatureDesc::new(&at_t5), true),
        Ok(())
    );
}

#[test]
fn the_strict_probe_applies_rfc_0008_bindings_and_minimal_limits() {
    // The strict runs only prove the suite stays inside these rules if the
    // probe would catch a breach.
    let seen = Arc::new(Requests::default());
    let probe = Probe::new(
        Shape {
            api: Api::Vulkan,
            dxil: false,
            spirv: true,
            presents: false,
            fresh_slots: false,
            refuses_mixed_tables: true,
            rfc0008_bindings: true,
            minimal_limits: true,
            rewords_errors: false,
            reverses_images: false,
            recategorizes: false,
            checks_modules: false,
            window: None,
        },
        &seen,
    );

    // A root binding on a compute list with no pipeline is refused; on a copy
    // list the mock's kind refusal comes first.
    let compute = probe.create_command_list(CommandListKind::Compute).unwrap();
    probe.begin_command_list(compute).unwrap();
    assert_eq!(
        probe.set_root_constants(compute, RootConstants::new(0, &[1])),
        Err(GpuError::InvalidArgument("root binding without a pipeline"))
    );
    let copy = probe.create_command_list(CommandListKind::Copy).unwrap();
    probe.begin_command_list(copy).unwrap();
    assert_eq!(
        probe.set_root_constants(copy, RootConstants::new(0, &[1])),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );

    // A typed or over-stride buffer view is refused by name; valid raw and
    // structured views are written.
    let heap = probe
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    assert_eq!(
        probe.write_descriptors(
            heap,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(0x1000, 64)
            })]
        ),
        Err(GpuError::Unsupported("typed buffer view"))
    );
    for (addr, size, format) in [
        (0x1001, 1, Format::R8Uint),
        (0x1002, 2, Format::R16Uint),
        (0x1002, 64, Format::R32Float),
    ] {
        assert_eq!(
            probe.write_descriptors(
                heap,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(format),
                    ..BufferView::raw(addr, size)
                })]
            ),
            Err(GpuError::Unsupported("typed buffer view"))
        );
    }
    assert_eq!(
        probe.write_descriptors(
            heap,
            0,
            &[Descriptor::Buffer(BufferView::structured(
                0x1000, 0x4000, 0x4000
            ))]
        ),
        Err(GpuError::Unsupported("structured buffer stride"))
    );
    probe
        .write_descriptors(
            heap,
            0,
            &[
                Descriptor::Buffer(BufferView::raw(0x1000, 64)),
                Descriptor::Buffer(BufferView::structured(0x1000, 64, 16)),
            ],
        )
        .unwrap();
    // The probe reports no buffer counters, so it takes no view with one.
    assert_eq!(
        probe.write_descriptors(
            heap,
            0,
            &[Descriptor::CountedBuffer {
                view: BufferView::structured(0x1000, 64, 16),
                counter_address: 0x2000,
            }]
        ),
        Err(GpuError::Unsupported("buffer counter"))
    );

    // One mip and one layer: a three-mip chain and a two-layer array are past
    // the limits, while the mock's shape refusal still comes first.
    assert_eq!(probe.features().max_mip_levels, 1);
    let sampled = || TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    assert_eq!(
        probe.create_texture(&sampled().with_mips(3)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        probe.create_texture(&sampled().with_layers(2)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        probe.create_texture(&sampled().with_mips(4)),
        Err(GpuError::InvalidArgument(
            "mip count exceeds the texture dimensions"
        ))
    );
    probe.create_texture(&sampled()).unwrap();
}

#[test]
fn the_probe_rewords_refusals_and_reverses_acquisition() {
    // The portable runs only prove the suite ignores the mock's wording and
    // image order if the probe really departs from both.
    let seen = Arc::new(Requests::default());
    let probe = Probe::new(
        Shape {
            api: Api::Vulkan,
            dxil: false,
            spirv: true,
            presents: true,
            fresh_slots: false,
            refuses_mixed_tables: false,
            rfc0008_bindings: false,
            minimal_limits: false,
            rewords_errors: true,
            reverses_images: true,
            recategorizes: false,
            checks_modules: false,
            window: None,
        },
        &seen,
    );

    // The mock's "device-local memory is not mappable" keeps its category
    // and loses its wording.
    let device = probe
        .create_buffer(&BufferDesc::new(16, BufferUsage::VERTEX))
        .unwrap();
    assert_eq!(
        probe.map_buffer(device, 0, 16),
        Err(GpuError::Unsupported("probe: capability missing"))
    );

    // The mock hands out image 0 first; the probe reports it as image 1,
    // takes it back on present, and then reports the mock's image 1 as 0.
    let swapchain = probe
        .create_swapchain(&SwapchainDesc::new(
            SurfaceTarget::win32(1, 2),
            8,
            8,
            Format::B8G8R8A8Unorm,
        ))
        .unwrap();
    let first = probe.acquire_next_image(swapchain, None).unwrap();
    assert_eq!(first.index, 1);
    probe.present(swapchain, first).unwrap();
    let second = probe.acquire_next_image(swapchain, None).unwrap();
    assert_eq!(second.index, 0);
    probe.present(swapchain, second).unwrap();
}

#[test]
fn the_probe_recategorizes_undocumented_refusals() {
    // The portable run only proves the suite asserts no undocumented category
    // if the probe really reports another one.
    let seen = Arc::new(Requests::default());
    let probe = Probe::new(
        Shape {
            api: Api::D3d12,
            dxil: true,
            spirv: false,
            presents: false,
            fresh_slots: false,
            refuses_mixed_tables: false,
            rfc0008_bindings: false,
            minimal_limits: false,
            rewords_errors: false,
            reverses_images: false,
            recategorizes: true,
            checks_modules: false,
            window: None,
        },
        &seen,
    );
    // The mock refuses an inexpressible sample count with `InvalidArgument`.
    assert_eq!(
        probe.create_texture(&TextureDesc {
            sample_count: 3,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
        }),
        Err(GpuError::Unsupported("probe: texture cannot be expressed"))
    );
    // The draw-past-the-end mapping moves `OutOfRange` and leaves the
    // documented `InvalidHandle` alone.
    let past_end = GpuError::InvalidArgument("probe: draw past the bound indices");
    assert_eq!(
        probe.recategorize(
            Err::<(), _>(GpuError::OutOfRange),
            GpuError::OutOfRange,
            past_end
        ),
        Err(past_end)
    );
    assert_eq!(
        probe.recategorize(
            Err::<(), _>(GpuError::InvalidHandle),
            GpuError::OutOfRange,
            past_end
        ),
        Err(GpuError::InvalidHandle)
    );
}

#[test]
fn the_fresh_slot_probe_breaks_the_mock_allocation_order() {
    // The portable runs above only prove something if this probe really
    // allocates differently from the mock: the exact profile's slot-reuse and
    // equal-first-id assertions must not hold for it.
    let seen = Arc::new(Requests::default());
    let shape = Shape {
        api: Api::D3d12,
        dxil: true,
        spirv: false,
        presents: false,
        fresh_slots: true,
        refuses_mixed_tables: false,
        rfc0008_bindings: false,
        minimal_limits: false,
        rewords_errors: false,
        reverses_images: false,
        recategorizes: false,
        checks_modules: false,
        window: None,
    };
    let a = Probe::new(shape, &seen);
    let b = Probe::new(shape, &seen);
    let desc = BufferDesc::new(8, BufferUsage::STAGING);

    // Two hosts from one factory mint different first ids.
    let a_first = a.create_buffer(&desc).unwrap();
    let b_first = b.create_buffer(&desc).unwrap();
    assert_ne!(a_first, b_first);

    // A freed buffer slot is not the next one handed out, and the stale id
    // stays invalid.
    a.destroy_buffer(a_first);
    let a_second = a.create_buffer(&desc).unwrap();
    assert_ne!(a_second.index(), a_first.index());
    assert_eq!(a.buffer_desc(a_first), Err(GpuError::InvalidHandle));

    // The same for a view slot.
    let texture = a
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = a
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8Unorm))
        .unwrap();
    a.destroy_texture_view(view);
    let replacement = a
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8Unorm))
        .unwrap();
    assert_ne!(replacement.index(), view.index());
}

/// A probe that checks every module, and presents only to `PROBE_WINDOW`
/// when `presents`, in the native format of `api`; it also avoids the mock's
/// allocation order, rewords refusals and reverses acquisition.
fn strict(api: Api, presents: bool) -> Shape {
    Shape {
        api,
        dxil: api == Api::D3d12,
        spirv: api == Api::Vulkan,
        presents,
        fresh_slots: true,
        refuses_mixed_tables: false,
        rfc0008_bindings: api == Api::Vulkan,
        minimal_limits: false,
        rewords_errors: true,
        reverses_images: true,
        recategorizes: false,
        checks_modules: true,
        window: Some(PROBE_WINDOW),
    }
}

/// What a recording provider was asked: the stage, the format, and the root
/// signature's parameter and static-sampler counts.
type Asked = Mutex<Vec<(ShaderStage, ShaderFormat, usize, usize)>>;

fn record(asked: &Asked, request: &ShaderRequest<'_>) {
    asked.lock().unwrap().push((
        request.stage,
        request.format,
        request.root_signature.parameters.len(),
        request.root_signature.static_samplers.len(),
    ));
}

#[test]
fn a_real_vulkan_host_runs_the_contract_cases_with_valid_spirv_and_its_window() {
    let seen = Arc::new(Requests::default());
    let asked = Asked::default();
    // A host test wraps the built-in modules to see what the suite asks for.
    let provider = |request: &ShaderRequest<'_>| {
        record(&asked, request);
        MinimalSpirv.shader(request)
    };
    let fixtures = Fixtures::new(&provider).with_surface(PROBE_WINDOW);
    conformance_with_fixtures(
        || Box::new(Probe::new(strict(Api::Vulkan, true), &seen)),
        &fixtures,
    );
    // Every stage was a real SPIR-V module: none was refused by format or as a
    // module, so every bind, draw and dispatch behind the pipelines ran. The
    // probe refuses the placeholders with `InvalidArgument`, so this run
    // passes only on the fixtures.
    assert!(Requests::get(&seen.spirv_stages) > 0);
    assert_eq!(Requests::get(&seen.dxil_stages), 0);
    assert_eq!(Requests::get(&seen.refused_pipelines), 0);
    assert_eq!(Requests::get(&seen.refused_modules), 0);
    assert!(Requests::get(&seen.bound_root_bindings) > 0);
    // The whole swapchain path ran on the caller's window.
    assert_eq!(Requests::get(&seen.swapchains), 1);
    assert_eq!(Requests::get(&seen.refused_swapchains), 0);
    assert_eq!(Requests::get(&seen.refused_windows), 0);
    // The provider was asked in SPIR-V only, for each stage kind, with the
    // signature each pipeline is created on: the boot path's three
    // parameters and static sampler, the root-binding case's three
    // parameters, and the draw cases' empty signature.
    let asked = asked.into_inner().unwrap();
    assert!(
        asked
            .iter()
            .all(|&(_, format, ..)| format == ShaderFormat::Spirv)
    );
    for stage in [ShaderStage::Vertex, ShaderStage::Fragment] {
        assert!(asked.contains(&(stage, ShaderFormat::Spirv, 3, 1)));
        assert!(asked.contains(&(stage, ShaderFormat::Spirv, 0, 0)));
    }
    assert!(asked.contains(&(ShaderStage::Compute, ShaderFormat::Spirv, 3, 1)));
    assert!(asked.contains(&(ShaderStage::Compute, ShaderFormat::Spirv, 3, 0)));
}

#[test]
fn a_real_d3d12_host_supplies_its_own_dxil_and_may_run_without_a_window() {
    let seen = Arc::new(Requests::default());
    let asked = Asked::default();
    // There is no built-in DXIL: the host supplies its own container.
    let provider = |request: &ShaderRequest<'_>| {
        record(&asked, request);
        (request.format == ShaderFormat::Dxil).then(|| FixtureShader::dxil(PROBE_DXIL, "main"))
    };
    // A headless run supplies no surface, so the swapchain case skips
    // presentation instead of handing the host handles that name no window.
    conformance_with_fixtures(
        || Box::new(Probe::new(strict(Api::D3d12, true), &seen)),
        &Fixtures::new(&provider),
    );
    assert!(Requests::get(&seen.dxil_stages) > 0);
    assert_eq!(Requests::get(&seen.spirv_stages), 0);
    assert_eq!(Requests::get(&seen.refused_pipelines), 0);
    assert_eq!(Requests::get(&seen.refused_modules), 0);
    assert_eq!(Requests::get(&seen.swapchains), 0);
    let asked = asked.into_inner().unwrap();
    assert!(!asked.is_empty());
    assert!(
        asked
            .iter()
            .all(|&(_, format, ..)| format == ShaderFormat::Dxil)
    );
}

#[test]
fn the_module_checking_probe_refuses_placeholders_and_foreign_windows() {
    // The fixture runs above only prove the fixtures were used if this probe
    // really refuses what the default suite hands it.
    let seen = Arc::new(Requests::default());
    let vulkan = Probe::new(strict(Api::Vulkan, true), &seen);
    let signature = vulkan
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let compute = |words: &[u32], entry_point: &str| {
        vulkan.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), entry_point),
        ))
    };
    fn refused<T>(what: &'static str) -> GpuResult<T> {
        Err(GpuError::InvalidArgument(what))
    }
    // The placeholder is the magic and version words, not a module.
    assert_eq!(
        compute(&[0x0723_0203, 0x0001_0000], "cs"),
        refused("not a spir-v module")
    );
    // A real module of another stage, or under another name, is refused.
    assert_eq!(compute(SPIRV_VERTEX, "main"), refused("entry point stage"));
    assert_eq!(compute(SPIRV_COMPUTE, "cs"), refused("entry point name"));
    // A module that declares a binding is refused: no set/binding ABI.
    let mut bound = SPIRV_COMPUTE.to_vec();
    let types = bound.iter().position(|&word| word == 0x0002_0013).unwrap();
    bound.splice(types..types, [0x0004_0047, 1, 33, 0]);
    assert_eq!(
        compute(&bound, "main"),
        refused("shader declares a descriptor binding")
    );
    // The built-in module is accepted.
    compute(SPIRV_COMPUTE, SPIRV_ENTRY_POINT).unwrap();
    assert_eq!(Requests::get(&seen.refused_modules), 4);

    // The placeholder handles name no window; the probe's window works.
    let swapchain =
        |target| vulkan.create_swapchain(&SwapchainDesc::new(target, 8, 8, Format::B8G8R8A8Unorm));
    assert_eq!(
        swapchain(SurfaceTarget::win32(0x0000_1234, 0x0000_5678)),
        refused("no such window")
    );
    swapchain(PROBE_WINDOW).unwrap();
    assert_eq!(Requests::get(&seen.refused_windows), 1);

    // The D3D12 probe accepts only its own container.
    let d3d12 = Probe::new(strict(Api::D3d12, false), &seen);
    let signature = d3d12
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let dxil = |bytes: &[u8]| {
        d3d12.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Dxil(bytes), "cs"),
        ))
    };
    assert_eq!(dxil(b"DXBC"), refused("not this host's dxil container"));
    dxil(PROBE_DXIL).unwrap();
}

#[test]
fn the_default_suite_fails_a_host_that_checks_modules() {
    // `conformance` keeps the placeholders, which a module-checking host
    // refuses with `InvalidArgument`, so the default run fails where the
    // fixture runs above pass: the fixtures, not a weaker suite, make the
    // difference.
    let seen = Arc::new(Requests::default());
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        conformance(|| Box::new(Probe::new(strict(Api::Vulkan, true), &seen)));
    }));
    assert!(run.is_err());
    assert!(Requests::get(&seen.refused_modules) > 0);
}

#[test]
fn the_mesh_case_runs_its_refusal_half_on_hosts_that_keep_the_defaults() {
    // The default probe keeps the trait's defaults: the case's flag-false half
    // runs inside the whole portable suite, on both identities, and no mesh
    // pipeline or draw is ever made.
    for (api, dxil, spirv) in [(Api::Vulkan, false, true), (Api::D3d12, true, false)] {
        let seen = run_portable(Shape {
            api,
            dxil,
            spirv,
            presents: false,
            fresh_slots: false,
            refuses_mixed_tables: false,
            rfc0008_bindings: false,
            minimal_limits: false,
            rewords_errors: true,
            reverses_images: false,
            recategorizes: false,
            checks_modules: false,
            window: None,
        });
        assert_eq!(Requests::get(&seen.mesh_pipelines), 0);
        assert_eq!(Requests::get(&seen.mesh_draws), 0);
    }
}

#[test]
fn the_mesh_case_runs_its_behaviour_half_on_a_host_with_the_group() {
    // A host that implements the group and reports the flag meets the case's
    // second half: the fixtures' real mesh module is accepted by a
    // module-checking probe (`MeshEXT`, entry point `main`), a task stage and
    // a misplaced stage are refused by name, and the pipeline is created
    // through both entry points (three pinned-size forms among them) and
    // drawn.
    let fixtures = Fixtures::new(&MinimalSpirv).with_surface(PROBE_WINDOW);
    for indirect in [false, true] {
        let seen = Arc::new(Requests::default());
        gantry_host_api::conformance::conformance_case_with_fixtures(
            || Box::new(Probe::new(strict(Api::Vulkan, true), &seen).with_meshes(indirect)),
            &fixtures,
            "mesh_shaders_follow_their_flag",
        );
        // One pipeline through `create_mesh_pipeline` and five through the
        // `_ex` form (device default, two mesh-stage pinned sizes, and two
        // fragment-stage pinned sizes).
        assert_eq!(Requests::get(&seen.mesh_pipelines), 6);
        // The module-checking probe accepted every stage it was handed.
        assert_eq!(Requests::get(&seen.refused_modules), 0);
        // The direct draw ran; the indirect draw never reaches the stand-in
        // draw (a misaligned record, or a host without indirect draws).
        assert_eq!(Requests::get(&seen.mesh_draws), 1);
    }
}

#[test]
fn the_module_checking_probe_accepts_the_mesh_fixture_and_refuses_a_wrong_one() {
    let seen = Arc::new(Requests::default());
    let probe = Probe::new(strict(Api::Vulkan, true), &seen).with_meshes(true);
    let signature = probe
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let stage = |stage, words| ShaderDesc::new(stage, ShaderCode::Spirv(words), SPIRV_ENTRY_POINT);
    let mesh = stage(ShaderStage::Mesh, SPIRV_MESH);
    let fragment = stage(ShaderStage::Fragment, SPIRV_FRAGMENT);
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let desc = |mesh| MeshPipelineDesc {
        root_signature: signature,
        task: None,
        mesh,
        fragment,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    probe.create_mesh_pipeline(&desc(mesh)).unwrap();
    // A compute module in the mesh slot fails the module check (`MeshEXT` is
    // the model the checker wants); a vertex stage in the slot is a stage
    // mismatch of the description.
    assert_eq!(
        probe.create_mesh_pipeline(&desc(stage(ShaderStage::Mesh, SPIRV_COMPUTE))),
        Err(GpuError::InvalidArgument("entry point stage"))
    );
    assert_eq!(
        probe.create_mesh_pipeline(&desc(stage(ShaderStage::Vertex, SPIRV_VERTEX))),
        Err(GpuError::InvalidArgument("mesh pipeline stages"))
    );
    // A pinned size that is not a power of two is a named `Unsupported`.
    assert_eq!(
        probe.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(desc(mesh)).with_subgroup_size(3)),
        Err(GpuError::Unsupported("mesh subgroup size"))
    );
    assert_eq!(
        probe.create_mesh_pipeline_ex(
            &MeshPipelineDescEx::new(desc(mesh)).with_fragment_subgroup_size(3)
        ),
        Err(GpuError::InvalidArgument("subgroup size"))
    );
    assert_eq!(
        probe.create_mesh_pipeline_ex(
            &MeshPipelineDescEx::new(desc(mesh)).with_fragment_subgroup_size(1024)
        ),
        Err(GpuError::Unsupported("subgroup size"))
    );
    let frag_mesh = probe
        .create_mesh_pipeline_ex(
            &MeshPipelineDescEx::new(desc(mesh)).with_fragment_subgroup_size(32),
        )
        .unwrap();
    probe.destroy_graphics_pipeline(frag_mesh);
    assert_eq!(Requests::get(&seen.mesh_pipelines), 2);
    assert_eq!(Requests::get(&seen.refused_modules), 1);
}

#[test]
fn the_graphics_subgroup_size_case_runs_on_default_and_opted_in_probes() {
    let fixtures = Fixtures::new(&MinimalSpirv).with_surface(PROBE_WINDOW);
    let seen_default = Arc::new(Requests::default());
    gantry_host_api::conformance::conformance_case_with_fixtures(
        || Box::new(Probe::new(strict(Api::Vulkan, true), &seen_default)),
        &fixtures,
        "graphics_subgroup_size_is_validated_and_optional",
    );
    let seen_opt_in = Arc::new(Requests::default());
    gantry_host_api::conformance::conformance_case_with_fixtures(
        || {
            Box::new(
                Probe::new(strict(Api::Vulkan, true), &seen_opt_in).with_graphics_subgroup_sizes(),
            )
        },
        &fixtures,
        "graphics_subgroup_size_is_validated_and_optional",
    );
    assert_eq!(Requests::get(&seen_opt_in.refused_modules), 0);
}

#[test]
fn texture_view_slots_forwards_through_wrappers() {
    let seen = Arc::default();
    let host = RecordingHost::new(Box::new(Probe::new(strict(Api::Vulkan, false), &seen)));
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8Unorm))
        .unwrap();
    // The mock's answer, not the trait's refusal, arrives through both.
    assert_eq!(
        host.texture_view_slots(view),
        Ok(TextureViewSlots::default())
    );
    host.destroy_texture_view(view);
    assert_eq!(host.texture_view_slots(view), Err(GpuError::InvalidHandle));
}

#[test]
fn memory_budget_usage_forwards_none_and_some_through_wrappers() {
    // MockHost inherits the trait default (`None`).
    let mock = MockHost::new();
    assert_eq!(mock.memory_budget_usage(), None);

    // Without an override, Probe forwards `None` from its inner MockHost.
    let seen = Arc::new(Requests::default());
    let plain = Probe::new(strict(Api::Vulkan, false), &seen);
    assert_eq!(plain.memory_budget_usage(), None);
    let plain_dyn: Box<dyn HostGpu> = Box::new(plain);
    assert_eq!(plain_dyn.memory_budget_usage(), None);

    // With an override, Probe exposes `Some(...)` directly, through
    // `Box<dyn HostGpu>`, and through `RecordingHost` without marking the
    // recording unrepresentable.
    let expected = MemoryBudgetUsage {
        device_local_usage: 3 << 30,
        device_local_budget: 12 << 30,
    };
    let configured =
        Probe::new(strict(Api::Vulkan, false), &seen).with_memory_budget_usage(expected);
    assert_eq!(configured.memory_budget_usage(), Some(expected));

    let boxed: Box<dyn HostGpu> = Box::new(configured);
    assert_eq!(boxed.memory_budget_usage(), Some(expected));

    let recorder = RecordingHost::new(boxed);
    assert_eq!(recorder.memory_budget_usage(), Some(expected));
    assert!(recorder.trace().is_ok());
}

#[test]
fn host_import_budget_forwards_none_and_some_through_wrappers() {
    let seen = Arc::new(Requests::default());
    let plain = RecordingHost::new(Box::new(Probe::new(strict(Api::Vulkan, false), &seen)));
    assert_eq!(plain.host_import_budget(), None);

    let expected = HostImportBudget {
        usage: Some(3),
        budget: 7,
        device_local: true,
    };
    let configured =
        Probe::new(strict(Api::Vulkan, false), &seen).with_host_import_budget(expected);
    assert_eq!(configured.host_import_budget(), Some(expected));
    let boxed: Box<dyn HostGpu> = Box::new(configured);
    assert_eq!(boxed.host_import_budget(), Some(expected));
    assert_eq!(
        RecordingHost::new(boxed).host_import_budget(),
        Some(expected)
    );
}

#[test]
fn memory_stats_forwards_through_the_recording_host() {
    let seen = Arc::new(Requests::default());
    let plain = RecordingHost::new(Box::new(Probe::new(strict(Api::Vulkan, false), &seen)));
    assert_eq!(plain.memory_stats(), None);

    let expected = HostMemoryStats {
        live_buffer_count: 3,
        live_buffer_requirements_bytes: 4096,
        ..HostMemoryStats::default()
    };
    let probe = Probe::new(strict(Api::Vulkan, false), &seen).with_memory_stats(expected);
    let recorder = RecordingHost::new(Box::new(probe));
    assert_eq!(recorder.memory_stats(), Some(expected));
    // A device query is not an operation.
    let trace = recorder.trace().expect("still recordable");
    assert!(trace.ops.is_empty());
}

#[test]
fn buffer_address_defaults_and_forwarding_through_recording_host() {
    let seen = Arc::new(Requests::default());
    // Probe inherits the trait defaults: untracked (`None`) and empty.
    let plain = RecordingHost::new(Box::new(Probe::new(strict(Api::Vulkan, false), &seen)));
    assert_eq!(plain.buffer_address_generation(), None);
    assert_eq!(
        plain.buffer_address_ranges(),
        gantry_host_api::BufferAddressRanges {
            generation: 0,
            ranges: Vec::new(),
        }
    );
    let trace = plain.trace().expect("still recordable");
    assert!(trace.ops.is_empty());
}
