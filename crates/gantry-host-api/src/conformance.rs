//! V4: one conformance suite for every [`HostGpu`].
//!
//! The suite is the contract in executable form: one boxed host, the whole
//! boot/menu path, a real map/fill/copy/submit/wait/compare, the handle
//! lifecycle, the recording order and the one visible-descriptor notification.
//! It is a library function rather than a `tests/` file so that any adapter can
//! run the same cases from its own crate:
//!
//! ```
//! use gantry_host_api::conformance;
//! use gantry_host_api::mock::MockHost;
//!
//! conformance(|| Box::new(MockHost::new()));
//! ```
//!
//! [`conformance`] calls the factory once per case (twice for the case that
//! needs two independent hosts), so no case sees another case's objects. Each
//! case prints its name before it runs, so a failing assertion names its case in
//! the captured test output.
//!
//! # Two oracles, one table of cases
//!
//! The suite has 40 cases. Each is marked in the case table as checking the
//! documented contract or MockHost's own policy, and the two entry points are
//! two oracles over that table:
//!
//! - **Portable**, run by [`conformance`], is the documented-contract oracle.
//!   It runs the 28 contract cases, whose rules the trait and the types it
//!   takes document (lifecycle and stale handles, map/fill/copy/submit/wait,
//!   the boot path, fences across threads, the swapchain rules, the RFC 0008
//!   root-binding rows the trait points to, sample counts, mapping ownership,
//!   indexed-draw bounds, descriptor kinds and ranges, RFC 0010's global
//!   barriers, RFC 0011's neutral formats, separate alpha blending,
//!   standard vertex formats, optional compute subgroup size, structured buffer
//!   views, extended uncompressed and BC1-BC7 formats, indirect draws/dispatches,
//!   queries and timestamps, selective depth/stencil clears, the sampler
//!   mirror-once flag, the mesh-shader group, stencil reference, depth bounds,
//!   conservative rasterization, and typed buffer views). It skips the 12
//!   MockHost-policy cases: validation the trait leaves to the host, such as
//!   texture and copy shapes, usage flags, render-pass and barrier checks,
//!   view-format compatibility and refusals at submission.
//! - **MockExact**, run by [`conformance_with_counters`], is the MockHost
//!   policy oracle. It runs all 40 cases with every exact assertion: the
//!   policy cases exactly as they moved out of `tests/`, and the contract
//!   cases with the mock's exact wording, categories, allocation and image
//!   order, its Vulkan identity, both shader formats with their placeholder
//!   bytes, and the host's [`Counters`]. A host that passes it behaves like
//!   [`MockHost`], which is what `tests/mock_host.rs` checks.
//!
//! Moving a case to the policy oracle is a design decision, not a weakening of
//! the MockHost oracle: every case and assertion still runs there.
//!
//! Inside a contract case the portable oracle asserts only what is documented:
//!
//! - **Refusals.** Where the documentation names the category ("a host refuses
//!   one with `InvalidArgument`", a write past the window "fails with
//!   `OutOfRange`", a stale id is `InvalidHandle`), the category is checked.
//!   Where it says only that a request is refused, any named refusal passes:
//!   a [`GpuError`] whose `InvalidArgument` or `Unsupported` reason is not
//!   empty. The mock's reason strings are never required.
//! - **Capabilities.** Either neutral identity ([`Api::Vulkan`] or
//!   [`Api::D3d12`]); pipelines in the host's native shader format (SPIR-V for
//!   Vulkan, DXIL for D3D12), never both; and a named `Unsupported` wherever
//!   the documentation lets a host refuse (a shader it cannot consume, a
//!   surface it cannot present to, a format the device lacks, the boot path's
//!   table that mixes samplers with views), skipping only what needs the
//!   refused object.
//! - **Shared rules.** No two root bindings overlap a register (RFC 0008
//!   section 3); every submitted resource leaves `Common` by an explicit
//!   barrier; buffer descriptors are raw views and root state is bound only
//!   after a pipeline (RFC 0008's Vulkan rows); submission is asynchronous, so
//!   the case waits before reading a fence or reusing what it submitted.
//! - **No mock order.** No allocation order or slot reuse beyond the
//!   generation rule, and no swapchain image order beyond an index in
//!   `0..image_count`.
//!
//! # Fixtures: shaders and a surface
//!
//! [`conformance`] and the MockHost oracle create pipelines from placeholder
//! bytes (the SPIR-V magic and version words, a bare `DXBC` tag) and present to
//! Win32 handles that name no window. The mock accepts them, and a real GPU
//! host may refuse them with a named `Unsupported`, which the portable profile
//! accepts. A real host runs the same contract cases with its own
//! [`Fixtures`] through [`conformance_with_fixtures`]
//! (host-trace design):
//!
//! - a [`ShaderProvider`] answers each pipeline stage in the host's native
//!   format, given the stage and the root signature the pipeline uses.
//!   [`MinimalSpirv`] is the built-in SPIR-V provider; a D3D12 host supplies
//!   its own DXIL, because a DXIL container cannot be written out by hand.
//! - an optional caller-provided [`SurfaceTarget`] is the swapchain case's
//!   window. With none, the case skips presentation by name.
//!
//! ```
//! use gantry_host_api::conformance::{Fixtures, MinimalSpirv, conformance_with_fixtures};
//! use gantry_host_api::mock::MockHost;
//! use gantry_host_api::swapchain::SurfaceTarget;
//!
//! // A real host passes its own window's handles; the mock accepts any.
//! let window = SurfaceTarget::win32(0x10, 0x20);
//! let fixtures = Fixtures::new(&MinimalSpirv).with_surface(window);
//! conformance_with_fixtures(|| Box::new(MockHost::new()), &fixtures);
//! ```
//!
//! Fixtures never add a set/binding ABI (RFC 0004, RFC 0008): the built-in
//! modules declare no set, binding or push-constant block, and a host whose
//! modules must declare the signature's root fields (RFC 0008 section 6.3)
//! builds them from [`ShaderRequest::root_signature`]. The MockHost oracle
//! keeps the placeholders, so it still checks both shader formats and the
//! placeholder Win32 swapchain. The [trace oracle](crate::trace)
//! (buffer-copy trace oracle) records
//! buffers only; when its schema grows pipelines and presentation, a script
//! takes its shaders and surface from the same [`Fixtures`].
//!
//! [`Counters`] are host bookkeeping, not part of the [`HostGpu`] contract: the
//! trait lets a host make [`HostGpu::descriptors_written`] a no-op, so a flush
//! count only means something for a host that keeps one. `tests/forwarding_host.rs`
//! runs the portable oracle against test-only hosts that differ from the mock
//! wherever the contract allows, so the portable paths are exercised too.

// A case function missing from `CASES` is unused; deny that so it cannot be
// forgotten quietly. The table's contents are pinned by a unit test below.
#![deny(dead_code)]

pub mod fixture;
mod sparse;

pub use fixture::{FixtureShader, Fixtures, MinimalSpirv, ShaderProvider, ShaderRequest};
use sparse::{sparse_render_targets_follow_its_flag, sparse_textures_follow_its_flag};

use std::fmt::Debug;
use std::mem::discriminant;
use std::sync::Arc;

use crate::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    Extent3, IndexBufferView, IndexFormat, IndirectArgs, LoadOp, Offset3, Rect, RenderPassDesc,
    RenderPassDescEx, ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureResolve,
    TextureSubresource, VertexBufferView, Viewport,
};
use crate::descriptor::{
    AddressMode, BorderColor, BufferView, CompareOp, Descriptor, DescriptorCopy,
    DescriptorHeapDesc, DescriptorKind, DescriptorRange, Filter, SamplerDesc,
};
use crate::device::Api;
use crate::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use crate::handle::{DescriptorHeapId, QueryHeapId, RootSignatureId};
use crate::mock::MockHost;
use crate::pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, ComputePipelineDesc, ConservativeRaster,
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx,
    PrimitiveTopology, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderFormat, ShaderStage, StaticSampler, StencilFaceState, StencilOp,
    StencilState, TableRange, VertexElement, VertexFormat,
};
use crate::query::{QueryHeapDesc, QueryKind, QueryRange};
use crate::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureDimension, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use crate::swapchain::{PresentResult, SurfaceTarget, SwapchainDesc};
use crate::{GpuError, GpuResult, HostGpu};

/// Host bookkeeping that a conformance case checks when a host keeps it.
///
/// This is not part of the [`HostGpu`] contract and an adapter does not need to
/// implement it. [`MockHost`] keeps these counts so the suite can confirm the
/// mock's own accounting; [`conformance`] runs every case without them.
pub trait Counters {
    /// How many times [`HostGpu::descriptors_written`] has flushed `heap`.
    fn descriptor_flushes(&self, heap: DescriptorHeapId) -> GpuResult<u32>;

    /// How many submissions the host has accepted: one per successful
    /// [`HostGpu::submit`], however many command lists it carried.
    fn submissions(&self) -> u64;
}

impl Counters for MockHost {
    fn descriptor_flushes(&self, heap: DescriptorHeapId) -> GpuResult<u32> {
        MockHost::descriptor_flushes(self, heap)
    }

    fn submissions(&self) -> u64 {
        MockHost::submissions(self)
    }
}

/// Run the documented-contract oracle against hosts from `make_host`.
///
/// `make_host` is called for each case, so every case starts from a fresh host
/// with no objects. The case's name is printed before it runs, and a failed
/// assertion panics. This runs the 27 contract cases and skips (by name) the 12
/// MockHost-policy cases; inside a contract case it asserts only what the
/// trait and its types document: documented error categories, any named
/// refusal where only the refusal is documented, either neutral identity, the
/// host's native shader format, and a named [`GpuError::Unsupported`] where a
/// refusal is allowed (see the [module documentation](self)). Host
/// [`Counters`] are not checked.
///
/// Pipelines get placeholder shader bytes and the swapchain case presents to
/// placeholder Win32 handles ([`Fixtures::placeholders`]). A real host that
/// needs valid shaders or a real window uses [`conformance_with_fixtures`].
pub fn conformance(make_host: impl Fn() -> Box<dyn HostGpu>) {
    conformance_with_fixtures(make_host, &Fixtures::placeholders());
}

/// Run the documented-contract oracle, exactly as [`conformance`] does, with
/// the caller's shaders and surface.
///
/// Each pipeline stage a contract case creates comes from
/// `fixtures.shaders` in the host's native format; a stage the provider
/// answers with `None` keeps the case's placeholder. The swapchain case
/// presents to `fixtures.surface`, and skips presentation by name when it is
/// `None`. Every other assertion, and the cases that run, are those of
/// [`conformance`].
pub fn conformance_with_fixtures(
    make_host: impl Fn() -> Box<dyn HostGpu>,
    fixtures: &Fixtures<'_>,
) {
    run(
        &|| Fresh {
            host: Arc::from(make_host()),
            counters: None,
        },
        Profile::Portable,
        fixtures,
    );
}

/// Run the MockHost policy oracle: every case, every assertion exact, plus
/// the host's [`Counters`].
///
/// The host must behave like [`MockHost`]: report [`Api::Vulkan`], accept both
/// shader formats' placeholder bytes, present to the placeholder surface,
/// allocate and reuse slots in the mock's order, pass the 12 MockHost-policy
/// cases, and answer every refusal with the mock's exact error. On top of that,
/// the boot path checks its descriptor-flush and submission counts and the
/// indexed-draw case checks its submission count. This oracle always runs with
/// [`Fixtures::placeholders`].
pub fn conformance_with_counters<H: HostGpu + Counters + 'static>(make_host: impl Fn() -> Box<H>) {
    run(
        &|| {
            let host: Arc<H> = Arc::from(make_host());
            Fresh {
                host: host.clone(),
                counters: Some(host),
            }
        },
        Profile::MockExact,
        &Fixtures::placeholders(),
    );
}

/// Which oracle a run is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    /// The documented-contract oracle: the contract cases, asserting only
    /// what the trait and its types document.
    Portable,
    /// The MockHost policy oracle: every case, every assertion exact.
    MockExact,
}

/// Placeholder DXIL: not a valid container. The mock accepts it; a real host
/// may refuse it with a named `Unsupported`, or replace it through its
/// [`Fixtures`].
const PLACEHOLDER_DXIL: &[u8] = b"DXBC";

/// Placeholder SPIR-V: the magic number and a version word, not a module. The
/// mock accepts it; a real host may refuse it, or replace it through its
/// [`Fixtures`] ([`MinimalSpirv`] is a valid module per stage).
const PLACEHOLDER_SPIRV: &[u32] = &[0x0723_0203, 0x0001_0000];

/// One host from the caller's factory, with its counters when the entry point
/// has them. Both point at the same object.
struct Fresh {
    host: Arc<dyn HostGpu>,
    counters: Option<Arc<dyn Counters>>,
}

/// What one case receives.
struct Cx<'a> {
    /// The case's own fresh host.
    host: &'a dyn HostGpu,
    /// The same host, for the case that shares it with another thread.
    shared: &'a Arc<dyn HostGpu>,
    /// The host's counters, or `None` when the entry point has none.
    counters: Option<&'a dyn Counters>,
    /// The factory, for the case that needs a second, independent host.
    make: &'a dyn Fn() -> Fresh,
    /// How exact this run's assertions are.
    profile: Profile,
    /// The shaders and surface the portable profile creates pipelines and
    /// the swapchain with.
    fixtures: &'a Fixtures<'a>,
}

/// One pipeline stage as a run creates it: the case's own bytes, a placeholder
/// in the host's native format, or a module from the caller's provider.
struct Stage<'s> {
    stage: ShaderStage,
    code: StageCode<'s>,
}

enum StageCode<'s> {
    Case(ShaderCode<'s>, &'s str),
    Fixture(FixtureShader),
}

impl Stage<'_> {
    /// The stage as a pipeline description takes it.
    fn desc(&self) -> ShaderDesc<'_> {
        match &self.code {
            StageCode::Case(code, entry_point) => ShaderDesc::new(self.stage, *code, entry_point),
            StageCode::Fixture(shader) => {
                ShaderDesc::new(self.stage, shader.code(), shader.entry_point())
            }
        }
    }
}

impl Cx<'_> {
    /// Whether this run makes the mock's exact assertions: allocation order,
    /// slot reuse, and the refusals the mock makes but the trait leaves open.
    fn exact(&self) -> bool {
        self.profile == Profile::MockExact
    }

    /// Assert that `result` is the refusal `expected`, for a refusal whose
    /// category the documentation does not name.
    ///
    /// The exact profile compares the whole error, reason string included,
    /// so the mock's wording and category are checked word for word. The
    /// portable profile requires only a refusal: any [`GpuError`], with a
    /// non-empty reason when it carries one, because the trait documents that
    /// the request is refused but not which category the host reports.
    #[track_caller]
    fn refused<T: Debug + PartialEq>(&self, result: GpuResult<T>, expected: GpuError) {
        match self.profile {
            Profile::MockExact => assert_eq!(result, Err(expected)),
            Profile::Portable => {
                named_refusal(result, &expected);
            }
        }
    }

    /// Assert that `result` is the refusal `expected`, for a refusal whose
    /// category the documentation names (a host "refuses one with
    /// `InvalidArgument`", a write that leaves the window "fails with
    /// `OutOfRange`").
    ///
    /// The exact profile compares the whole error. The portable profile
    /// requires the documented category and, for `InvalidArgument` and
    /// `Unsupported`, a non-empty reason in any wording: the documentation
    /// names categories, not the mock's reason strings.
    #[track_caller]
    fn refused_as<T: Debug + PartialEq>(&self, result: GpuResult<T>, expected: GpuError) {
        match self.profile {
            Profile::MockExact => assert_eq!(result, Err(expected)),
            Profile::Portable => {
                let error = named_refusal(result, &expected);
                assert_eq!(
                    discriminant(&error),
                    discriminant(&expected),
                    "expected the documented category of {expected:?}, got {error:?}"
                );
            }
        }
    }

    /// The `stage` a case writes as `code` and `entry_point`, in the format
    /// this run creates pipelines with, for a pipeline on `root_signature`.
    ///
    /// The exact profile keeps the case's own format and bytes. The portable
    /// profile uses the host's native format (SPIR-V for Vulkan, DXIL for
    /// D3D12) and asks the caller's [`ShaderProvider`] first; when it answers
    /// `None`, the case's bytes are kept if they are already native and the
    /// placeholder in the native format is used otherwise. An answer in
    /// another format fails the case, so a host is never handed both.
    fn shader<'s>(
        &self,
        stage: ShaderStage,
        code: ShaderCode<'s>,
        entry_point: &'s str,
        root_signature: &RootSignatureDesc<'_>,
    ) -> Stage<'s> {
        let case = |code| Stage {
            stage,
            code: StageCode::Case(code, entry_point),
        };
        let format = match (self.profile, self.host.adapter_info().api) {
            (Profile::MockExact, _) => return case(code),
            (Profile::Portable, Api::Vulkan) => ShaderFormat::Spirv,
            (Profile::Portable, Api::D3d12) => ShaderFormat::Dxil,
        };
        let request = ShaderRequest {
            stage,
            format,
            root_signature,
        };
        if let Some(shader) = self.fixtures.shaders.shader(&request) {
            assert_eq!(
                shader.code().format(),
                format,
                "a shader provider must answer {stage:?} in the requested format"
            );
            return Stage {
                stage,
                code: StageCode::Fixture(shader),
            };
        }
        case(match (format, code) {
            (ShaderFormat::Spirv, ShaderCode::Spirv(_))
            | (ShaderFormat::Dxil, ShaderCode::Dxil(_)) => code,
            (ShaderFormat::Spirv, ShaderCode::Dxil(_)) => ShaderCode::Spirv(PLACEHOLDER_SPIRV),
            (ShaderFormat::Dxil, ShaderCode::Spirv(_)) => ShaderCode::Dxil(PLACEHOLDER_DXIL),
        })
    }

    /// The surface the swapchain case presents to: the fixtures' surface, which
    /// is the placeholder Win32 handles unless the caller supplied its own or
    /// none.
    fn surface(&self) -> Option<SurfaceTarget> {
        self.fixtures.surface
    }

    /// Whether `result` is a refusal the portable profile accepts: a
    /// [`GpuError::Unsupported`] that names the capability. The exact profile
    /// accepts none, so its assertions stay exact.
    fn refuses_capability<T>(&self, result: &GpuResult<T>) -> bool {
        match (self.profile, result) {
            (Profile::Portable, Err(GpuError::Unsupported(what))) => {
                assert!(
                    !what.is_empty(),
                    "an Unsupported refusal must name the capability"
                );
                println!("conformance:   host answered Unsupported({what:?})");
                true
            }
            _ => false,
        }
    }

    /// The object `created` holds, or `None` when the portable profile meets a
    /// named `Unsupported` and the case must skip what depends on the object.
    /// Every other error, and any error in the exact profile, fails the case.
    fn supported<T>(&self, created: GpuResult<T>) -> Option<T> {
        if self.refuses_capability(&created) {
            return None;
        }
        Some(created.unwrap())
    }
}

/// The error `result` holds, asserting that it is a refusal and that an
/// `InvalidArgument` or `Unsupported` names its rule.
#[track_caller]
fn named_refusal<T: Debug>(result: GpuResult<T>, expected: &GpuError) -> GpuError {
    match result {
        Ok(value) => panic!("expected a refusal like {expected:?}, got Ok({value:?})"),
        Err(error) => {
            if let GpuError::InvalidArgument(what) | GpuError::Unsupported(what) = error {
                assert!(!what.is_empty(), "a refusal must name its rule: {error:?}");
            }
            error
        }
    }
}

/// One conformance case.
type Case = fn(&Cx<'_>);

/// Which profiles run a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    /// The case checks the documented contract, so every profile runs it.
    Contract,
    /// The case checks MockHost's own validation policy, which the trait does
    /// not require of other hosts, so only the exact profile runs it.
    MockPolicy,
}

/// One row of the case table.
struct Entry {
    name: &'static str,
    run: Case,
    scope: Scope,
}

/// Pair each case with its own name and scope, so the table cannot misname
/// one.
macro_rules! cases {
    ($($scope:ident $case:ident,)*) => {
        [$(Entry { name: stringify!($case), run: $case as Case, scope: Scope::$scope },)*]
    };
}

/// Every case, in the order they run, and the profiles that run it.
///
/// `Contract` cases check what the trait and the types it takes document,
/// and both profiles run them. `MockPolicy` cases check validation the trait
/// leaves to the host (texture and copy shape rules, usage flags, render-pass
/// and barrier checks, view-format compatibility, refusals at submission):
/// MockHost makes those choices and the exact profile holds it to them, but
/// another host may decide differently, so the portable profile skips them.
const CASES: &[Entry] = &cases![
    Contract a_boxed_host_runs_map_fill_copy_submit_wait_compare,
    Contract the_boot_path_records_every_v0_object,
    Contract stale_handles_are_rejected_instead_of_aliasing_a_reused_slot,
    Contract submission_refuses_open_lists_and_unsignalled_waits,
    Contract a_swapchain_acquires_alternates_presents_and_resizes,
    MockPolicy mip_chains_are_bounded_by_the_texture,
    MockPolicy view_dimensions_follow_the_texture,
    MockPolicy index_and_copy_layouts_are_aligned,
    MockPolicy barriers_validate_their_targets,
    Contract a_wait_blocks_until_another_thread_signals,
    MockPolicy descriptor_tables_reject_a_destroyed_texture,
    Contract root_bindings_match_the_signature,
    MockPolicy bindings_require_their_usage_flags,
    MockPolicy copies_require_transfer_usage,
    MockPolicy shader_work_needs_a_bound_pipeline,
    Contract draws_match_the_bound_pipeline_sample_count,
    MockPolicy render_areas_and_view_aspects_are_validated,
    MockPolicy copies_are_validated_against_buffers_and_textures,
    MockPolicy a_refused_submission_keeps_its_recorded_copies,
    Contract views_are_registry_checked_and_keep_their_slots,
    Contract texture_view_slots_follow_the_view,
    Contract a_mapping_is_owned_by_the_host_that_minted_it,
    MockPolicy texture_views_must_have_a_compatible_format,
    Contract indexed_draws_are_bounded_by_the_bound_index_view,
    Contract descriptor_writes_and_tables_are_validated,
    Contract global_barriers_follow_their_flag,
    Contract neutral_formats_follow_rfc_0011,
    Contract separate_alpha_blending_is_accepted_on_render_targets,
    Contract standard_vertex_formats_are_accepted_in_graphics_pipelines,
    Contract compute_subgroup_size_is_validated_and_optional,
    Contract graphics_subgroup_size_is_validated_and_optional,
    Contract structured_buffer_views_are_validated,
    Contract extended_uncompressed_and_bc_formats_round_trip,
    Contract indirect_draws_follow_their_flag,
    Contract queries_and_timestamps_follow_their_flags,
    Contract selective_depth_stencil_clears_follow_their_flag,
    Contract sampler_mirror_once_follows_its_flag,
    Contract mesh_shaders_follow_their_flag,
    Contract stencil_reference_follows_its_flag,
    Contract depth_bounds_follow_its_flag,
    Contract conservative_rasterization_follows_its_flag,
    Contract typed_buffer_views_follow_their_flag,
    Contract compressed_uncompressed_copies_follow_size_compatibility,
    Contract blend_factor_follows_its_flag,
    Contract dual_source_blend_follows_its_flag,
    Contract sparse_render_targets_follow_its_flag,
    Contract sparse_textures_follow_its_flag,
    Contract indirect_dispatch_ex_follows_its_flags,
    Contract read_only_depth_attachment_rules,
    Contract placed_resources_follow_their_flag,
    Contract transfer_clears_and_resolve_follow_their_flag,
    Contract attachmentless_pipelines_and_passes_require_an_explicit_area,
    Contract direct_command_list_interleaves_graphics_and_compute,
];

/// Run each case the profile covers on its own fresh host, printing its name
/// first. A case the profile skips is named too, so the output lists every one.
fn run(make: &dyn Fn() -> Fresh, profile: Profile, fixtures: &Fixtures<'_>) {
    for entry in CASES {
        let name = entry.name;
        if profile == Profile::Portable && entry.scope == Scope::MockPolicy {
            println!("conformance case: {name} (mock policy: exact profile only)");
            continue;
        }
        run_case(entry, make, profile, fixtures);
    }
}

/// Run one case on a fresh host, printing its name first.
fn run_case(entry: &Entry, make: &dyn Fn() -> Fresh, profile: Profile, fixtures: &Fixtures<'_>) {
    println!("conformance case: {}", entry.name);
    let fresh = make();
    (entry.run)(&Cx {
        host: &*fresh.host,
        shared: &fresh.host,
        counters: fresh.counters.as_deref(),
        make,
        profile,
        fixtures,
    });
}

/// Run one contract case by name, as [`conformance_with_fixtures`] runs it
/// (the portable profile, the caller's fixtures), for a host that can pass
/// that case before it can pass the whole suite
/// (fence-wait conformance).
///
/// # Panics
///
/// When `name` is not a contract case in the table, or an assertion fails.
pub fn conformance_case_with_fixtures(
    make_host: impl Fn() -> Box<dyn HostGpu>,
    fixtures: &Fixtures<'_>,
    name: &str,
) {
    let entry = CASES
        .iter()
        .find(|entry| entry.name == name && entry.scope == Scope::Contract)
        .unwrap_or_else(|| panic!("{name} is not a contract case of the conformance table"));
    run_case(
        entry,
        &|| Fresh {
            host: Arc::from(make_host()),
            counters: None,
        },
        Profile::Portable,
        fixtures,
    );
}

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

fn a_boxed_host_runs_map_fill_copy_submit_wait_compare(cx: &Cx<'_>) {
    assert_send_sync::<dyn HostGpu>();

    let host: &dyn HostGpu = cx.host;
    assert_send_sync::<Box<dyn HostGpu>>();

    // The device reports itself before anything is created.
    match cx.profile {
        // The mock opens its adapter through the Vulkan identity.
        Profile::MockExact => assert_eq!(host.adapter_info().api, crate::device::Api::Vulkan),
        // Any host reports one of the neutral identities. `Api` has exactly
        // these two today; a third one has to be admitted here deliberately.
        Profile::Portable => assert!(matches!(host.adapter_info().api, Api::Vulkan | Api::D3d12)),
    }
    assert!(!host.adapter_info().name.is_empty());
    assert!(host.features().max_texture_2d >= 1024);

    let source = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let destination = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();

    // Fill A through a mapped window.
    let pattern: Vec<u8> = (0..256u32)
        .map(|index| (index as u8).wrapping_mul(7).wrapping_add(3))
        .collect();
    let mut mapped = host.map_buffer(source, 0, 256).unwrap();
    assert_eq!(mapped.len(), 256);
    mapped.write(0, &pattern).unwrap();
    // A write that leaves the window is refused before it touches memory.
    assert_eq!(mapped.write(250, &[0; 16]), Err(GpuError::OutOfRange));
    host.unmap_buffer(mapped);

    // Copy A -> B on a copy list, submit, and wait for the timeline value.
    let fence = host.create_fence(0).unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[
            Barrier::buffer(source, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(destination, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(source, 0, 256), destination, 0),
    )
    .unwrap();
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    // A submission signals when it completes, which an asynchronous host does
    // after `submit` returns: wait (with a generous deadline, not a race), then
    // read the completed value.
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    assert_eq!(host.fence_value(fence).unwrap(), 1);
    host.wait_idle().unwrap();

    // Compare B.
    let mut readback = host.map_buffer(destination, 0, 256).unwrap();
    let mut actual = vec![0u8; 256];
    readback.read(0, &mut actual).unwrap();
    host.unmap_buffer(readback);
    assert_eq!(actual, pattern);

    // The copy consumed the list, which is closed again; it can be recorded
    // and submitted another time.
    host.begin_command_list(list).unwrap();
    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(destination);
    host.destroy_buffer(source);
}

fn the_boot_path_records_every_v0_object(cx: &Cx<'_>) {
    let host = cx.host;

    // A texture and a view, like the menu's backdrop.
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::B8G8R8A8UnormSrgb,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let texture_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            texture,
            Format::B8G8R8A8UnormSrgb,
        ))
        .unwrap();

    let target = host
        .create_texture(&TextureDesc::texture_2d(
            320,
            200,
            Format::B8G8R8A8UnormSrgb,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let depth_target = host
        .create_texture(&TextureDesc::texture_2d(
            320,
            200,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let depth_target_view = host
        .create_texture_view(&TextureViewDesc::level_zero(depth_target, Format::D32Float))
        .unwrap();
    let target_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            target,
            Format::B8G8R8A8UnormSrgb,
        ))
        .unwrap();

    // Root signature: constants plus one table with two ranges and a static
    // sampler. No two bindings share a register in one class (RFC 0008
    // section 3): the constants are b0 and the CBV b1, the table is t0-t3 and
    // s0, and the static sampler is s1. D3D12 refuses an overlap too, and the
    // mock does not check registers yet, so `tests/forwarding_host.rs` is what
    // catches one here (#149).
    let ranges = [
        TableRange::new(DescriptorKind::ShaderResourceView, 4),
        TableRange::new(DescriptorKind::Sampler, 1),
    ];
    let parameters = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ];
    let static_samplers = [StaticSampler {
        shader_register: 1,
        register_space: 0,
        desc: SamplerDesc {
            address_u: AddressMode::Clamp,
            ..SamplerDesc::linear_wrap()
        },
    }];
    // The table mixes a sampler range with view ranges, which the mock
    // accepts and RFC 0008 lets a host refuse with a named `Unsupported`. A
    // portable host that does skips the pipelines built on the signature and
    // their root bindings; the descriptors, the frame and the copies still run.
    let signature_desc = RootSignatureDesc::new(&parameters).with_static_samplers(&static_samplers);
    let signature = cx.supported(host.create_root_signature(&signature_desc));

    // Two encodings, one pipeline each, for the mock. The portable profile
    // creates both in the host's native format, from the caller's fixtures or
    // the placeholder, and a host that cannot consume the placeholder may
    // refuse with a named `Unsupported`; only the binds, draw and dispatch
    // that need the refused pipeline are skipped.
    let dxil: [u8; 4] = *b"DXBC";
    let spirv: [u32; 2] = [0x0723_0203, 0x0001_0000];
    let vertices = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(1, 0, 12, VertexFormat::Float32x2),
    ];
    let render_targets =
        [RenderTargetState::new(Format::B8G8R8A8UnormSrgb).with_blend(BlendState::alpha())];
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs_main",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps_main",
        &signature_desc,
    );
    let graphics = signature.and_then(|root_signature| {
        cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &render_targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        }))
    });
    let compute_stage = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Spirv(&spirv),
        "cs_main",
        &signature_desc,
    );
    let compute = signature.and_then(|root_signature| {
        cx.supported(host.create_compute_pipeline(&ComputePipelineDesc::new(
            root_signature,
            compute_stage.desc(),
        )))
    });

    // Descriptors: one SRV heap holding a buffer view and a texture view, one
    // sampler heap, a copy between SRV slots, and the visibility notification.
    let vertices_buffer = host
        .create_buffer(&BufferDesc::new(128, BufferUsage::VERTEX))
        .unwrap();
    let address = host.buffer_address(vertices_buffer).unwrap();
    let srv_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let buffer_view = BufferView::structured(address, 128, 16);
    host.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Buffer(buffer_view),
            Descriptor::Texture(texture_view),
        ],
    )
    .unwrap();
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(srv_heap, 2, 2),
        DescriptorRange::new(srv_heap, 0, 2),
    )])
    .unwrap();
    let written = DescriptorRange::new(srv_heap, 0, 4);
    host.descriptors_written(written);
    if let Some(counters) = cx.counters {
        assert_eq!(counters.descriptor_flushes(srv_heap).unwrap(), 1);
    }

    let sampler_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 2))
        .unwrap();
    host.write_descriptors(
        sampler_heap,
        0,
        &[Descriptor::Sampler(SamplerDesc::linear_wrap())],
    )
    .unwrap();
    host.descriptors_written(DescriptorRange::new(sampler_heap, 0, 1));

    // A graphics frame.
    let index_buffer = host
        .create_buffer(&BufferDesc::new(36, BufferUsage::INDEX))
        .unwrap();
    let fence = host.create_fence(0).unwrap();
    let frame = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(frame).unwrap();
    // Every resource the frame touches leaves `Common` explicitly: the colour
    // and depth attachments, and the texture the draw samples through the
    // table.
    host.barriers(
        frame,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                depth_target,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
            Barrier::texture(
                texture,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::ShaderResource,
            ),
        ],
    )
    .unwrap();
    host.begin_render_pass(
        frame,
        &RenderPassDesc::color(&[ColorAttachment {
            view: target_view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: [0.05, 0.06, 0.07, 1.0],
        }])
        .with_depth(DepthAttachment::clear(depth_target_view, 1.0)),
    )
    .unwrap();
    host.clear_render_target(frame, target_view, [0.05, 0.06, 0.07, 1.0])
        .unwrap();
    host.set_viewports(frame, &[Viewport::new(0.0, 0.0, 320.0, 200.0)])
        .unwrap();
    host.set_scissors(frame, &[ScissorRect::new(0, 0, 320, 200)])
        .unwrap();
    if let Some(graphics) = graphics {
        // Root bindings are validated against the bound pipeline's signature.
        host.bind_graphics_pipeline(frame, graphics).unwrap();
        host.set_root_constants(frame, crate::command::RootConstants::new(0, &[1, 2, 3, 4]))
            .unwrap();
        host.set_root_descriptor(
            frame,
            crate::command::RootDescriptor {
                parameter: 1,
                address,
                size: 128,
            },
        )
        .unwrap();
        host.set_descriptor_table(
            frame,
            DescriptorTable::new(
                2,
                &[
                    DescriptorRange::new(srv_heap, 0, 4),
                    DescriptorRange::new(sampler_heap, 0, 1),
                ],
            ),
        )
        .unwrap();
    }
    host.set_vertex_buffers(
        frame,
        0,
        &[VertexBufferView {
            buffer: vertices_buffer,
            offset: 0,
            stride: 16,
            size: 128,
        }],
    )
    .unwrap();
    host.set_index_buffer(
        frame,
        IndexBufferView::whole(index_buffer, 36, IndexFormat::Uint32),
    )
    .unwrap();
    if graphics.is_some() {
        host.draw_indexed(frame, DrawIndexedArgs::new(3)).unwrap();
    }
    host.end_render_pass(frame).unwrap();
    host.end_command_list(frame).unwrap();

    // A compute pass, submitted in the same batch.
    let dispatch = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(dispatch).unwrap();
    if let Some(compute) = compute {
        host.bind_compute_pipeline(dispatch, compute).unwrap();
        host.set_root_constants(dispatch, crate::command::RootConstants::new(0, &[64]))
            .unwrap();
        host.dispatch(dispatch, DispatchArgs::new(4, 4, 1)).unwrap();
    }
    host.end_command_list(dispatch).unwrap();

    host.submit(
        &SubmitDesc::new(&[frame, dispatch])
            .waiting_on(fence, 0)
            .signalling(fence, 3),
    )
    .unwrap();
    host.wait_fence(fence, 3, None).unwrap();

    // A texture-to-texture copy of one mip, which is the boot path's upload.
    // 64 rows of 64 RGBA8 texels need 16 KiB, so the staging buffer is sized
    // for the whole footprint, not just the first row.
    let upload = host
        .create_buffer(
            &BufferDesc::new(16 * 1024, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let copy_list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(copy_list).unwrap();
    // Waiting on the frame's fence completes it but changes no state: move the
    // sampled texture and the attachment into their copy states, and the upload
    // buffer into the source state for the first copy that reads it.
    host.barriers(
        copy_list,
        &[
            Barrier::texture(
                texture,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::ShaderResource,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::RenderTarget,
                ResourceState::CopyDest,
            ),
            Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
        ],
    )
    .unwrap();
    host.copy_texture(
        copy_list,
        &crate::command::TextureCopy {
            src: TextureSubresource::whole(texture, TextureAspect::Color),
            dst: TextureSubresource::whole(target, TextureAspect::Color).at(Offset3::new(0, 0, 0)),
            extent: Extent3::texture_2d(64, 64),
        },
    )
    .unwrap();
    // A row pitch narrower than the copy's rows is refused before anything is
    // recorded: `BufferTextureCopy` requires the pitch to cover a row of the
    // extent, and `Format::row_bytes` says the host rejects a smaller one. 64
    // RGBA8 texels need 256 bytes a row.
    cx.refused(
        host.copy_buffer_to_texture(
            copy_list,
            &BufferTextureCopy {
                buffer: upload,
                buffer_offset: 0,
                row_pitch: 128,
                slice_pitch: 0,
                texture: TextureSubresource::whole(target, TextureAspect::Color)
                    .at(Offset3::new(64, 0, 0)),
                extent: Extent3::texture_2d(64, 64),
            },
        ),
        GpuError::InvalidArgument("row pitch is too small"),
    );
    // The upload lands beside the texture copy, not on top of it, so the two
    // writes to the attachment never touch the same texels.
    host.copy_buffer_to_texture(
        copy_list,
        &BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 0,
            texture: TextureSubresource::whole(target, TextureAspect::Color)
                .at(Offset3::new(64, 0, 0)),
            extent: Extent3::texture_2d(64, 64),
        },
    )
    .unwrap();
    // The upload buffer was just read; it is written next.
    host.barriers(
        copy_list,
        &[Barrier::buffer(
            upload,
            ResourceState::CopySource,
            ResourceState::CopyDest,
        )],
    )
    .unwrap();
    host.copy_texture_to_buffer(
        copy_list,
        &BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 0,
            texture: TextureSubresource::whole(texture, TextureAspect::Color),
            extent: Extent3::texture_2d(64, 64),
        },
    )
    .unwrap();
    host.end_command_list(copy_list).unwrap();
    host.submit(&SubmitDesc::new(&[copy_list]).signalling(fence, 4))
        .unwrap();
    host.wait_fence(fence, 4, None).unwrap();

    // Clears belong on a compute list too (`CommandListKind::Compute`:
    // barriers, copies, clears, dispatches and compute state). This list is
    // recorded, not submitted.
    let compute_clears = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(compute_clears).unwrap();
    host.clear_render_target(compute_clears, target_view, [0.0, 0.0, 0.0, 1.0])
        .unwrap();
    host.clear_depth_stencil(compute_clears, depth_target_view, 1.0, 0)
        .unwrap();
    host.end_command_list(compute_clears).unwrap();
    host.destroy_command_list(compute_clears);

    // A buffer copy that names the depth aspect of a combined depth/stencil
    // format sizes its rows by the depth plane, not the combined texel
    // (`Format::texel_size`): 4x4 texels of D32FloatS8Uint depth are 16-byte
    // rows in a 64-byte buffer. A device without the format may refuse the
    // texture with a named `Unsupported`. This list is recorded, not
    // submitted.
    if let Some(combined) = cx.supported(host.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::D32FloatS8Uint,
        TextureUsage {
            depth_stencil: true,
            copy_source: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))) {
        let plane = host
            .create_buffer(
                &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let plane_copy = BufferTextureCopy {
            buffer: plane,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource::whole(combined, TextureAspect::Depth),
            extent: Extent3::texture_2d(4, 4),
        };
        let depth_list = host.create_command_list(CommandListKind::Copy).unwrap();
        host.begin_command_list(depth_list).unwrap();
        // The caller tracks states: the texture and the buffer leave `Common`
        // for the first copy, and swap roles for the second. A combined
        // depth/stencil format's barrier names both planes.
        host.barriers(
            depth_list,
            &[
                Barrier::texture(
                    combined,
                    SubresourceRange::single(TextureAspect::DepthStencil),
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ),
                Barrier::buffer(plane, ResourceState::Common, ResourceState::CopySource),
            ],
        )
        .unwrap();
        host.copy_buffer_to_texture(depth_list, &plane_copy)
            .unwrap();
        host.barriers(
            depth_list,
            &[
                Barrier::texture(
                    combined,
                    SubresourceRange::single(TextureAspect::DepthStencil),
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(plane, ResourceState::CopySource, ResourceState::CopyDest),
            ],
        )
        .unwrap();
        host.copy_texture_to_buffer(depth_list, &plane_copy)
            .unwrap();
        host.end_command_list(depth_list).unwrap();
        host.destroy_command_list(depth_list);
        host.destroy_buffer(plane);
        host.destroy_texture(combined);
    }

    if let Some(counters) = cx.counters {
        assert_eq!(counters.submissions(), 2);
    }

    host.destroy_command_list(copy_list);
    host.destroy_command_list(dispatch);
    host.destroy_command_list(frame);
    host.destroy_fence(fence);
    host.destroy_buffer(upload);
    host.destroy_buffer(index_buffer);
    host.destroy_buffer(vertices_buffer);
    host.destroy_descriptor_heap(sampler_heap);
    host.destroy_descriptor_heap(srv_heap);
    if let Some(compute) = compute {
        host.destroy_compute_pipeline(compute);
    }
    if let Some(graphics) = graphics {
        host.destroy_graphics_pipeline(graphics);
    }
    if let Some(signature) = signature {
        host.destroy_root_signature(signature);
    }
    host.destroy_texture_view(depth_target_view);
    host.destroy_texture(depth_target);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
    host.destroy_texture_view(texture_view);
    host.destroy_texture(texture);
}

fn stale_handles_are_rejected_instead_of_aliasing_a_reused_slot(cx: &Cx<'_>) {
    let host = cx.host;
    let first = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
        .unwrap();
    host.destroy_buffer(first);
    assert_eq!(host.buffer_desc(first), Err(GpuError::InvalidHandle));

    // The old id is still invalid after another buffer is created, and the new
    // one works. The mock reuses the freed slot with a new generation; the
    // trait only requires the bump when a slot is reused, not the reuse, so
    // that allocation policy is checked in the exact profile alone.
    let second = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
        .unwrap();
    if cx.exact() {
        assert_eq!(second.index(), first.index());
        assert_ne!(second.generation(), first.generation());
    }
    assert_eq!(host.buffer_desc(first), Err(GpuError::InvalidHandle));
    assert_eq!(host.buffer_desc(second).unwrap().size, 64);

    // Destroying twice is a no-op, not an error.
    host.destroy_buffer(first);
    host.destroy_buffer(second);

    // A device-local buffer cannot be mapped; an upload buffer can be mapped
    // once at a time.
    let device = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::VERTEX))
        .unwrap();
    cx.refused_as(
        host.map_buffer(device, 0, 16),
        GpuError::Unsupported("device-local memory is not mappable"),
    );
    let upload = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let mapped = host.map_buffer(upload, 0, 16).unwrap();
    cx.refused(
        host.map_buffer(upload, 0, 16),
        GpuError::InvalidArgument("buffer is already mapped"),
    );
    host.unmap_buffer(mapped);
    assert_eq!(host.map_buffer(upload, 15, 2), Err(GpuError::OutOfRange));
    cx.refused(
        host.map_buffer(upload, 0, 0),
        GpuError::InvalidArgument("zero-size mapping"),
    );
    host.destroy_buffer(upload);
    host.destroy_buffer(device);

    // A view never outlives its texture: destroying the texture invalidates
    // the view id too.
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    host.destroy_texture(texture);
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    assert_eq!(
        host.clear_render_target(list, view, [0.0, 0.0, 0.0, 1.0]),
        Err(GpuError::InvalidHandle)
    );
    host.destroy_command_list(list);

    // Destroying a mapped buffer defers the release to unmap, so the window is
    // never left pointing at freed storage.
    let deferred = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let mut live = host.map_buffer(deferred, 0, 8).unwrap();
    live.write(0, b"live").unwrap();
    host.destroy_buffer(deferred);
    assert_eq!(host.buffer_desc(deferred).unwrap().size, 8);
    live.write(4, b"live").unwrap();
    host.unmap_buffer(live);
    assert_eq!(host.buffer_desc(deferred), Err(GpuError::InvalidHandle));
}

fn submission_refuses_open_lists_and_unsignalled_waits(cx: &Cx<'_>) {
    let host = cx.host;
    let buffer = host
        .create_buffer(&BufferDesc::new(32, BufferUsage::STAGING))
        .unwrap();
    let fence = host.create_fence(0).unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();

    host.begin_command_list(list).unwrap();
    // Overlapping copies are refused before anything is recorded.
    cx.refused_as(
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(buffer, 0, 32), buffer, 0),
        ),
        GpuError::InvalidArgument("overlapping buffer copy"),
    );
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(buffer, 0, 16), buffer, 16),
    )
    .unwrap();
    // Still recording: the submission refuses rather than running a partial
    // list (`SubmitDesc`: every list must be closed).
    cx.refused(
        host.submit(&SubmitDesc::new(&[list])),
        GpuError::InvalidArgument("command list is not closed"),
    );
    host.end_command_list(list).unwrap();

    // The mock refuses the same list twice before anything is consumed: it
    // executes each list once, so a duplicate would silently drop its work.
    // The trait does not forbid a duplicate, so that refusal is the exact
    // profile's.
    if cx.exact() {
        cx.refused(
            host.submit(&SubmitDesc::new(&[list, list])),
            GpuError::InvalidArgument("duplicate command list in submission"),
        );
    }

    // The mock refuses a wait on a value nothing has signalled yet, and the
    // list is not consumed by the failed submission. The trait lets an
    // asynchronous host queue that wait instead, and the signal below could
    // then sit behind it, so this refusal is checked in the exact profile only.
    if cx.exact() {
        assert!(
            host.submit(&SubmitDesc::new(&[list]).waiting_on(fence, 1))
                .is_err()
        );
    }
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();

    // Every host accepts a wait that earlier work satisfies: this submission
    // waits on the value the one above signals.
    let waiter = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(waiter).unwrap();
    host.end_command_list(waiter).unwrap();
    host.submit(&SubmitDesc::new(&[waiter]).waiting_on(fence, 1))
        .unwrap();
    host.wait_idle().unwrap();
    assert_eq!(host.fence_value(fence).unwrap(), 1);

    // A wait for a value that nothing will signal times out with a bounded
    // deadline instead of hanging.
    assert_eq!(
        host.wait_fence(fence, 2, Some(1_000_000)),
        Err(GpuError::Timeout)
    );
    // A submission of no command lists that signals a fence is not empty: it
    // signals once everything submitted before it has completed. The same
    // holds for one that only waits on a value earlier work already reached.
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 3))
        .unwrap();
    host.wait_fence(fence, 3, Some(5_000_000_000)).unwrap();
    assert_eq!(host.fence_value(fence).unwrap(), 3);
    host.submit(&SubmitDesc::new(&[]).waiting_on(fence, 3))
        .unwrap();
    host.wait_idle().unwrap();
    // The mock refuses an empty submission rather than silently dropping it.
    // The trait does not say an empty submission is an error (a host may
    // treat it as a no-op), so that refusal is the exact profile's.
    if cx.exact() {
        cx.refused(
            host.submit(&SubmitDesc::new(&[])),
            GpuError::InvalidArgument("empty submission"),
        );
    }

    host.destroy_command_list(waiter);
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(buffer);
}

fn a_swapchain_acquires_alternates_presents_and_resizes(cx: &Cx<'_>) {
    let host = cx.host;
    // The target is the caller's surface or, by default, placeholder handles
    // that name no window. The portable profile accepts a host that cannot
    // present to it and answers a named `Unsupported`; acquire, present and
    // resize need the swapchain, so they are skipped. A caller that supplied
    // no surface skips presentation by name. The mock must create it.
    let Some(target) = cx.surface() else {
        println!("conformance:   no surface supplied: presentation skipped");
        return;
    };
    let Some(swapchain) = cx.supported(host.create_swapchain(&SwapchainDesc::new(
        target,
        320,
        200,
        Format::B8G8R8A8Unorm,
    ))) else {
        return;
    };

    // `generation` starts at 0 and counts resizes (`SwapchainInfo`'s
    // contract). The mock creates exactly the two images asked for; another
    // host may create more, so that count is the exact profile's.
    let info = host.swapchain_info(swapchain).unwrap();
    assert_eq!((info.width, info.height), (320, 200));
    if cx.exact() {
        assert_eq!(info.image_count, 2);
    }
    assert_eq!(info.generation, 0);

    // An acquired image has an index in `0..image_count` and is a texture of
    // the swapchain's extent; that is all `acquire_next_image` promises. Which
    // image comes next is the host's choice, and the mock's round-robin order
    // (0, then 1, then 0 again after a resize) is checked in the exact profile
    // only, as are its default present flags.
    let image_fits = |image: crate::swapchain::AcquiredImage, info: crate::SwapchainInfo| {
        assert!(info.contains(image.index), "{image:?} is outside {info:?}");
        let desc = host.texture_desc(image.texture).unwrap();
        assert_eq!((desc.width, desc.height), (info.width, info.height));
    };

    let first = host.acquire_next_image(swapchain, None).unwrap();
    image_fits(first, info);
    if cx.exact() {
        assert_eq!(first.index, 0);
    }
    // Only one image may be outstanding (v0 acquires one image at a time).
    cx.refused(
        host.acquire_next_image(swapchain, None),
        GpuError::InvalidArgument("an image is still acquired"),
    );
    let presented = host.present(swapchain, first).unwrap();
    if cx.exact() {
        assert_eq!(presented, PresentResult::default());
    }
    let second = host.acquire_next_image(swapchain, None).unwrap();
    image_fits(second, info);
    if cx.exact() {
        assert_eq!(second.index, 1);
        assert_ne!(first.texture, second.texture);
    }
    let presented = host.present(swapchain, second).unwrap();
    if cx.exact() {
        assert_eq!(presented, PresentResult::default());
    }
    // Presenting it twice is not a second acquisition.
    cx.refused(
        host.present(swapchain, second),
        GpuError::InvalidArgument("image is not currently acquired"),
    );

    // Presenting an image that was not acquired from this swapchain is refused.
    let foreign = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::B8G8R8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    cx.refused(
        host.present(
            swapchain,
            crate::swapchain::AcquiredImage {
                index: 0,
                texture: foreign,
                suboptimal: false,
            },
        ),
        GpuError::InvalidArgument("image was not acquired here"),
    );

    // Resize bumps the generation; the mock also restarts its image cycle.
    let resized = host.resize_swapchain(swapchain, 640, 400).unwrap();
    assert_eq!((resized.width, resized.height), (640, 400));
    assert_eq!(resized.generation, 1);
    let after = host.acquire_next_image(swapchain, None).unwrap();
    assert!(
        resized.contains(after.index),
        "{after:?} is outside {resized:?}"
    );
    if cx.exact() {
        assert_eq!(after.index, 0);
    }
    let desc = host.texture_desc(after.texture).unwrap();
    assert_eq!((desc.width, desc.height), (640, 400));

    // Minimising reports an empty swapchain and refuses to acquire, without
    // destroying the handle.
    let minimised = host.resize_swapchain(swapchain, 0, 0).unwrap();
    assert!(minimised.is_empty());
    assert_eq!(
        host.acquire_next_image(swapchain, None),
        Err(GpuError::OutOfDate)
    );

    host.destroy_texture(foreign);
    host.destroy_swapchain(swapchain);
    assert_eq!(host.swapchain_info(swapchain), Err(GpuError::InvalidHandle));
}

fn mip_chains_are_bounded_by_the_texture(cx: &Cx<'_>) {
    let host = cx.host;
    // 1x1 has one level, 4x4 has three, 4x4x4 has three.
    assert_eq!(
        host.create_texture(
            &TextureDesc::texture_2d(1, 1, Format::R8Unorm, TextureUsage::SAMPLED).with_mips(2)
        ),
        Err(GpuError::InvalidArgument(
            "mip count exceeds the texture dimensions"
        ))
    );
    assert_eq!(
        host.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_mips(4)
        ),
        Err(GpuError::InvalidArgument(
            "mip count exceeds the texture dimensions"
        ))
    );
    assert_eq!(
        host.create_texture(
            &TextureDesc::texture_3d(4, 4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_mips(4)
        ),
        Err(GpuError::InvalidArgument(
            "mip count exceeds the texture dimensions"
        ))
    );
    // Multisampled textures have exactly one level.
    assert_eq!(
        host.create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
                .with_mips(2)
        }),
        Err(GpuError::InvalidArgument(
            "multisampled texture has more than one mip"
        ))
    );
    let msaa = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
        })
        .unwrap();
    host.destroy_texture(msaa);
    // A volume cannot be multisampled.
    assert_eq!(
        host.create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_3d(4, 4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
        }),
        Err(GpuError::InvalidArgument(
            "a 3D texture cannot be multisampled"
        ))
    );
    // Only the expressible sample counts are accepted.
    for count in [3, 5, u32::MAX] {
        assert_eq!(
            host.create_texture(&TextureDesc {
                sample_count: count,
                ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
            }),
            Err(GpuError::InvalidArgument("unsupported sample count"))
        );
    }

    let one = host
        .create_texture(&TextureDesc::texture_2d(
            1,
            1,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let full_chain = host
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_mips(3),
        )
        .unwrap();
    host.destroy_texture(full_chain);
    host.destroy_texture(one);
}

fn view_dimensions_follow_the_texture(cx: &Cx<'_>) {
    let host = cx.host;
    let texture = |host: &dyn HostGpu, layers: u32, dimension: TextureDimension| {
        let desc = match dimension {
            TextureDimension::D1 => {
                TextureDesc::texture_1d(4, Format::R8Unorm, TextureUsage::SAMPLED)
                    .with_layers(layers)
            }
            TextureDimension::D2 => {
                TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED)
                    .with_layers(layers)
            }
            TextureDimension::D3 => {
                TextureDesc::texture_3d(4, 4, 4, Format::R8Unorm, TextureUsage::SAMPLED)
            }
        };
        host.create_texture(&desc).unwrap()
    };
    let line = texture(host, 1, TextureDimension::D1);
    let line_array = texture(host, 3, TextureDimension::D1);
    let flat = texture(host, 1, TextureDimension::D2);
    let six = texture(host, 6, TextureDimension::D2);
    let twelve = texture(host, 12, TextureDimension::D2);
    let volume = texture(host, 1, TextureDimension::D3);

    // A 1D texture requires height == 1, depth == 1 and sample_count == 1.
    let mut bad_1d_h = TextureDesc::texture_1d(4, Format::R8Unorm, TextureUsage::SAMPLED);
    bad_1d_h.height = 2;
    assert_eq!(
        host.create_texture(&bad_1d_h),
        Err(GpuError::InvalidArgument(
            "dimension does not match depth/layers"
        ))
    );
    let mut bad_1d_d = TextureDesc::texture_1d(4, Format::R8Unorm, TextureUsage::SAMPLED);
    bad_1d_d.depth = 2;
    assert_eq!(
        host.create_texture(&bad_1d_d),
        Err(GpuError::InvalidArgument(
            "dimension does not match depth/layers"
        ))
    );
    let mut bad_1d_msaa = TextureDesc::texture_1d(4, Format::R8Unorm, TextureUsage::SAMPLED);
    bad_1d_msaa.sample_count = 4;
    assert_eq!(
        host.create_texture(&bad_1d_msaa),
        Err(GpuError::InvalidArgument(
            "a 1D texture cannot be multisampled"
        ))
    );

    // Cross-dimension mismatches for D1/D1Array/D2/D2Array/D3/Cube.
    for (tex, bad_dim, layers) in [
        (line, TextureViewDimension::D2, 1),
        (line_array, TextureViewDimension::D1, 2),
        (line_array, TextureViewDimension::D2Array, 2),
        (line, TextureViewDimension::D3, 1),
        (flat, TextureViewDimension::D1, 1),
        (six, TextureViewDimension::D1Array, 2),
        (volume, TextureViewDimension::D1, 1),
        (volume, TextureViewDimension::D2Array, 1),
    ] {
        let mut desc = TextureViewDesc::level_zero(tex, Format::R8Unorm);
        desc.dimension = bad_dim;
        desc.layer_count = layers;
        assert_eq!(
            host.create_texture_view(&desc),
            Err(GpuError::InvalidArgument(
                "view dimension does not match the texture"
            )),
            "expected refusal for {bad_dim:?} layers={layers}"
        );
    }

    // A cube needs six layers, and a D3 view needs a 3D texture.
    let mut cube_over_flat = TextureViewDesc::level_zero(flat, Format::R8Unorm);
    cube_over_flat.dimension = TextureViewDimension::Cube;
    assert_eq!(
        host.create_texture_view(&cube_over_flat),
        Err(GpuError::InvalidArgument(
            "view dimension does not match the texture"
        ))
    );
    let mut volume_over_flat = TextureViewDesc::level_zero(flat, Format::R8Unorm);
    volume_over_flat.dimension = TextureViewDimension::D3;
    assert_eq!(
        host.create_texture_view(&volume_over_flat),
        Err(GpuError::InvalidArgument(
            "view dimension does not match the texture"
        ))
    );
    let mut cube_over_volume = TextureViewDesc::level_zero(volume, Format::R8Unorm);
    cube_over_volume.dimension = TextureViewDimension::Cube;
    assert_eq!(
        host.create_texture_view(&cube_over_volume),
        Err(GpuError::InvalidArgument(
            "view dimension does not match the texture"
        ))
    );

    // A cube must be square: 8x4 is not a cube-compatible array.
    let rectangular = host
        .create_texture(
            &TextureDesc::texture_2d(8, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_layers(6),
        )
        .unwrap();
    let mut cube_rect = TextureViewDesc::level_zero(rectangular, Format::R8Unorm);
    cube_rect.dimension = TextureViewDimension::Cube;
    cube_rect.layer_count = 6;
    assert_eq!(
        host.create_texture_view(&cube_rect),
        Err(GpuError::InvalidArgument(
            "view dimension does not match the texture"
        ))
    );
    let mut cube_array_rect = TextureViewDesc::array(rectangular, Format::R8Unorm, 6);
    cube_array_rect.dimension = TextureViewDimension::CubeArray;
    assert_eq!(
        host.create_texture_view(&cube_array_rect),
        Err(GpuError::InvalidArgument(
            "view dimension does not match the texture"
        ))
    );
    host.destroy_texture(rectangular);

    // The shapes the textures do have are accepted.
    let mut d1_desc = TextureViewDesc::level_zero(line, Format::R8Unorm);
    d1_desc.dimension = TextureViewDimension::D1;
    let d1_view = host.create_texture_view(&d1_desc).unwrap();
    let mut d1_array_desc = TextureViewDesc::array(line_array, Format::R8Unorm, 3);
    d1_array_desc.dimension = TextureViewDimension::D1Array;
    let d1_array_view = host.create_texture_view(&d1_array_desc).unwrap();
    let d2_array_view = host
        .create_texture_view(&TextureViewDesc::array(six, Format::R8Unorm, 4))
        .unwrap();
    let mut cube = TextureViewDesc::level_zero(six, Format::R8Unorm);
    cube.dimension = TextureViewDimension::Cube;
    cube.layer_count = 6;
    let cube_view = host.create_texture_view(&cube).unwrap();
    let mut cube_array = TextureViewDesc::array(twelve, Format::R8Unorm, 6);
    cube_array.dimension = TextureViewDimension::CubeArray;
    cube_array.base_layer = 6;
    let cube_array_view = host.create_texture_view(&cube_array).unwrap();
    let slice = host
        .create_texture_view(&TextureViewDesc::level_zero(volume, Format::R8Unorm))
        .unwrap();
    let mut volume_view_desc = TextureViewDesc::level_zero(volume, Format::R8Unorm);
    volume_view_desc.dimension = TextureViewDimension::D3;
    let volume_view = host.create_texture_view(&volume_view_desc).unwrap();

    host.destroy_texture_view(volume_view);
    host.destroy_texture_view(slice);
    host.destroy_texture_view(cube_array_view);
    host.destroy_texture_view(cube_view);
    host.destroy_texture_view(d2_array_view);
    host.destroy_texture_view(d1_array_view);
    host.destroy_texture_view(d1_view);
    host.destroy_texture(volume);
    host.destroy_texture(twelve);
    host.destroy_texture(six);
    host.destroy_texture(flat);
    host.destroy_texture(line_array);
    host.destroy_texture(line);
}

fn index_and_copy_layouts_are_aligned(cx: &Cx<'_>) {
    let host = cx.host;
    let indices = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::INDEX))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // A Uint16 index view cannot start one byte into the buffer.
    assert_eq!(
        host.set_index_buffer(
            list,
            IndexBufferView {
                buffer: indices,
                offset: 1,
                size: 4,
                format: IndexFormat::Uint16,
            },
        ),
        Err(GpuError::InvalidArgument(
            "index buffer offset is not aligned"
        ))
    );
    host.set_index_buffer(
        list,
        IndexBufferView {
            buffer: indices,
            offset: 2,
            size: 4,
            format: IndexFormat::Uint16,
        },
    )
    .unwrap();
    host.end_command_list(list).unwrap();

    // A texel transfer's offset and pitches are whole texels.
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let staging = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let copies = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(copies).unwrap();
    let copy = |buffer_offset: u64, row_pitch: u32| BufferTextureCopy {
        buffer: staging,
        buffer_offset,
        row_pitch,
        slice_pitch: 0,
        texture: TextureSubresource::whole(texture, TextureAspect::Color),
        extent: Extent3::texture_2d(2, 1),
    };
    assert_eq!(
        host.copy_buffer_to_texture(copies, &copy(1, 12)),
        Err(GpuError::InvalidArgument(
            "buffer offset is not texel-aligned"
        ))
    );
    assert_eq!(
        host.copy_texture_to_buffer(copies, &copy(1, 12)),
        Err(GpuError::InvalidArgument(
            "buffer offset is not texel-aligned"
        ))
    );
    // 10 bytes of row pitch is 2.5 RGBA8 texels.
    assert_eq!(
        host.copy_buffer_to_texture(copies, &copy(0, 10)),
        Err(GpuError::InvalidArgument("row pitch is not texel-aligned"))
    );
    assert_eq!(
        host.copy_texture_to_buffer(copies, &copy(0, 10)),
        Err(GpuError::InvalidArgument("row pitch is not texel-aligned"))
    );
    host.copy_buffer_to_texture(copies, &copy(4, 12)).unwrap();
    host.end_command_list(copies).unwrap();

    host.destroy_command_list(copies);
    host.destroy_buffer(staging);
    host.destroy_texture(texture);
    host.destroy_command_list(list);
    host.destroy_buffer(indices);
}

fn barriers_validate_their_targets(cx: &Cx<'_>) {
    let host = cx.host;
    let buffer = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING))
        .unwrap();
    host.destroy_buffer(buffer);
    let replacement = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING))
        .unwrap();
    // The replacement reuses the slot with a new generation.
    assert_eq!(replacement.index(), buffer.index());
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();

    assert_eq!(
        host.barriers(
            list,
            &[Barrier::buffer(
                buffer,
                ResourceState::Common,
                ResourceState::CopySource,
            )],
        ),
        Err(GpuError::InvalidHandle)
    );
    // A window past the texture's mips is out of range.
    assert_eq!(
        host.barriers(
            list,
            &[Barrier::texture(
                texture,
                SubresourceRange {
                    base_mip: 1,
                    ..SubresourceRange::single(TextureAspect::Color)
                },
                ResourceState::Common,
                ResourceState::ShaderResource,
            )],
        ),
        Err(GpuError::OutOfRange)
    );

    // A valid batch is accepted.
    host.barriers(
        list,
        &[
            Barrier::buffer(
                replacement,
                ResourceState::Common,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                texture,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::ShaderResource,
            ),
        ],
    )
    .unwrap();
    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_texture(texture);
    host.destroy_buffer(replacement);
}

fn a_wait_blocks_until_another_thread_signals(cx: &Cx<'_>) {
    use std::sync::Arc;
    use std::time::Duration;

    let host: Arc<dyn HostGpu> = Arc::clone(cx.shared);
    let fence = host.create_fence(0).unwrap();
    let waiter = {
        let host = Arc::clone(&host);
        std::thread::spawn(move || host.wait_fence(fence, 1, None))
    };

    // Give the waiter time to block, then advance the fence from this thread.
    std::thread::sleep(Duration::from_millis(20));
    let source = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(list, &[]).unwrap();
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();

    // An infinite wait returns only once the other thread's signal lands.
    waiter.join().unwrap().unwrap();
    assert_eq!(host.fence_value(fence).unwrap(), 1);

    host.destroy_command_list(list);
    host.destroy_buffer(source);
    host.destroy_fence(fence);
}

fn descriptor_tables_reject_a_destroyed_texture(cx: &Cx<'_>) {
    let host = cx.host;
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    let storage_texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let storage_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            storage_texture,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    host.write_descriptors(
        heap,
        0,
        &[
            Descriptor::Texture(view),
            Descriptor::StorageTexture(storage_view),
        ],
    )
    .unwrap();
    host.descriptors_written(DescriptorRange::new(heap, 0, 2));

    // Destroying the texture invalidates the descriptor's view.
    host.destroy_texture(texture);
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(list).unwrap();
    assert_eq!(
        host.set_descriptor_table(
            list,
            DescriptorTable::new(0, &[DescriptorRange::new(heap, 0, 1)]),
        ),
        Err(GpuError::InvalidHandle)
    );
    host.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(heap, 1, 1)]),
    )
    .unwrap();
    host.destroy_texture(storage_texture);
    assert_eq!(
        host.set_descriptor_table(
            list,
            DescriptorTable::new(0, &[DescriptorRange::new(heap, 1, 1)]),
        ),
        Err(GpuError::InvalidHandle)
    );
    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_descriptor_heap(heap);
}

fn root_bindings_match_the_signature(cx: &Cx<'_>) {
    let host = cx.host;
    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
    let parameters = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
        // b1: the constants already hold b0, and two parameters may not share
        // a register in one class (RFC 0008 section 3).
        RootParameter::Cbv {
            shader_register: 1,
            register_space: 0,
        },
    ];
    let signature_desc = RootSignatureDesc::new(&parameters);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let words = [0x0723_0203u32, 0x0001_0000];
    // Root bindings are validated against the bound pipeline's signature, so a
    // portable host that refuses the placeholder shader with a named
    // `Unsupported` skips them; the copy-list checks below need no pipeline.
    let stage = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Spirv(&words),
        "cs",
        &signature_desc,
    );
    let pipeline = cx.supported(
        host.create_compute_pipeline(&ComputePipelineDesc::new(signature, stage.desc())),
    );
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(list).unwrap();
    if let Some(pipeline) = pipeline {
        host.bind_compute_pipeline(list, pipeline).unwrap();

        // Parameter 0 is one constant word.
        host.set_root_constants(list, crate::command::RootConstants::new(0, &[1]))
            .unwrap();
        cx.refused_as(
            host.set_root_constants(list, crate::command::RootConstants::new(0, &[1, 2])),
            GpuError::InvalidArgument("root constants exceed the signature"),
        );
        cx.refused_as(
            host.set_root_constants(list, crate::command::RootConstants::new(1, &[1])),
            GpuError::InvalidArgument("root parameter kind mismatch"),
        );
        cx.refused_as(
            host.set_root_constants(list, crate::command::RootConstants::new(999, &[1])),
            GpuError::InvalidArgument("root parameter does not exist"),
        );
        cx.refused_as(
            host.set_root_descriptor(
                list,
                crate::command::RootDescriptor {
                    parameter: 0,
                    address: 0x1000_0000,
                    size: 16,
                },
            ),
            GpuError::InvalidArgument("root parameter kind mismatch"),
        );
    }

    // The table declares one SRV; two is a mismatch and one succeeds.
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    host.write_descriptors(
        srv,
        0,
        &[
            Descriptor::Buffer(BufferView::raw(0x1000, 16)),
            Descriptor::Buffer(BufferView::raw(0x2000, 16)),
        ],
    )
    .unwrap();
    host.descriptors_written(DescriptorRange::new(srv, 0, 2));
    if pipeline.is_some() {
        cx.refused_as(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(1, &[DescriptorRange::new(srv, 0, 2)]),
            ),
            GpuError::InvalidArgument("descriptor table does not match the signature"),
        );
        host.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(srv, 0, 1)]),
        )
        .unwrap();
    }
    host.end_command_list(list).unwrap();

    // Root bindings are graphics/compute state, not copy state.
    let copy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(copy).unwrap();
    cx.refused(
        host.set_root_constants(copy, crate::command::RootConstants::new(0, &[1])),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    cx.refused(
        host.set_root_descriptor(
            copy,
            crate::command::RootDescriptor {
                parameter: 2,
                address: 0x1000_0000,
                size: 16,
            },
        ),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    cx.refused(
        host.set_descriptor_table(
            copy,
            DescriptorTable::new(1, &[DescriptorRange::new(srv, 0, 1)]),
        ),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    host.end_command_list(copy).unwrap();
    host.destroy_command_list(copy);

    host.destroy_command_list(list);
    host.destroy_descriptor_heap(srv);
    if let Some(pipeline) = pipeline {
        host.destroy_compute_pipeline(pipeline);
    }
    host.destroy_root_signature(signature);
}

fn bindings_require_their_usage_flags(cx: &Cx<'_>) {
    let host = cx.host;
    let staging = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    assert_eq!(
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: staging,
                offset: 0,
                stride: 4,
                size: 16,
            }],
        ),
        Err(GpuError::InvalidArgument(
            "vertex buffer is missing vertex usage"
        ))
    );
    assert_eq!(
        host.set_index_buffer(
            list,
            IndexBufferView::whole(staging, 16, IndexFormat::Uint32)
        ),
        Err(GpuError::InvalidArgument(
            "index buffer is missing index usage"
        ))
    );

    // True bindings still respect the advertised slot limit.
    let vertex = host
        .create_buffer(&BufferDesc::new(16, BufferUsage::VERTEX))
        .unwrap();
    let one = [VertexBufferView {
        buffer: vertex,
        offset: 0,
        stride: 4,
        size: 16,
    }];
    assert_eq!(
        host.set_vertex_buffers(list, 8, &one),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        host.set_vertex_buffers(list, 7, &[one[0], one[0]]),
        Err(GpuError::OutOfRange)
    );
    host.set_vertex_buffers(list, 7, &one).unwrap();
    host.end_command_list(list).unwrap();

    // Input bindings are graphics state, not copy or compute state.
    let copy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(copy).unwrap();
    assert_eq!(
        host.set_vertex_buffers(copy, 0, &one),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    assert_eq!(
        host.set_index_buffer(
            copy,
            IndexBufferView::whole(staging, 16, IndexFormat::Uint32)
        ),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    host.end_command_list(copy).unwrap();
    host.destroy_command_list(copy);

    let compute = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(compute).unwrap();
    assert_eq!(
        host.set_vertex_buffers(compute, 0, &one),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    host.end_command_list(compute).unwrap();
    host.destroy_command_list(compute);

    // A shader descriptor needs the matching texture usage.
    let attachment = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let attachment_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            attachment,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let sampled = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let sampled_view = host
        .create_texture_view(&TextureViewDesc::level_zero(sampled, Format::R8G8B8A8Unorm))
        .unwrap();
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            1,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            1,
        ))
        .unwrap();
    let uav_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let uav_view = host
        .create_texture_view(&TextureViewDesc::level_zero(uav_tex, Format::R8G8B8A8Unorm))
        .unwrap();
    assert_eq!(
        host.write_descriptors(srv, 0, &[Descriptor::Texture(attachment_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not a shader resource"
        ))
    );
    assert_eq!(
        host.write_descriptors(uav, 0, &[Descriptor::Texture(sampled_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not an unordered access"
        ))
    );
    assert_eq!(
        host.write_descriptors(srv, 0, &[Descriptor::StorageTexture(sampled_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not an unordered access"
        ))
    );
    assert_eq!(
        host.write_descriptors(uav, 0, &[Descriptor::StorageTexture(attachment_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not an unordered access"
        ))
    );
    // The matching pairs succeed, including StorageTexture in both SRV and UAV heaps.
    host.write_descriptors(srv, 0, &[Descriptor::Texture(sampled_view)])
        .unwrap();
    host.write_descriptors(srv, 0, &[Descriptor::StorageTexture(uav_view)])
        .unwrap();
    host.write_descriptors(uav, 0, &[Descriptor::StorageTexture(uav_view)])
        .unwrap();
    host.descriptors_written(DescriptorRange::new(srv, 0, 1));
    host.descriptors_written(DescriptorRange::new(uav, 0, 1));

    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(srv);
    host.destroy_texture_view(uav_view);
    host.destroy_texture(uav_tex);
    host.destroy_texture_view(sampled_view);
    host.destroy_texture(sampled);
    host.destroy_texture_view(attachment_view);
    host.destroy_texture(attachment);
    host.destroy_command_list(list);
    host.destroy_buffer(vertex);
    host.destroy_buffer(staging);
}

fn copies_require_transfer_usage(cx: &Cx<'_>) {
    let host = cx.host;
    let vertex = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::VERTEX))
        .unwrap();
    let index = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::INDEX))
        .unwrap();
    let staging = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();

    // Neither a vertex nor an index buffer declares a transfer usage.
    assert_eq!(
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(vertex, 0, 8), index, 0),
        ),
        Err(GpuError::InvalidArgument(
            "source buffer is not a copy source"
        ))
    );
    assert_eq!(
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(staging, 0, 8), index, 0),
        ),
        Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination"
        ))
    );

    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let copy = |buffer| BufferTextureCopy {
        buffer,
        buffer_offset: 0,
        row_pitch: 4,
        slice_pitch: 0,
        texture: TextureSubresource::whole(texture, TextureAspect::Color),
        extent: Extent3::texture_2d(2, 2),
    };
    assert_eq!(
        host.copy_buffer_to_texture(list, &copy(index)),
        Err(GpuError::InvalidArgument("buffer is not a copy source"))
    );
    assert_eq!(
        host.copy_texture_to_buffer(list, &copy(vertex)),
        Err(GpuError::InvalidArgument(
            "buffer is not a copy destination"
        ))
    );

    // A staging buffer is both a source and a destination.
    host.copy_buffer_to_texture(list, &copy(staging)).unwrap();
    host.copy_texture_to_buffer(list, &copy(staging)).unwrap();

    // A texture needs a transfer usage too, in both directions and for a
    // texture-to-texture copy.
    let sampled_only = |host: &dyn HostGpu| {
        host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap()
    };
    let source_texture = sampled_only(host);
    let target_texture = sampled_only(host);
    let sampled_copy = |buffer| BufferTextureCopy {
        buffer,
        buffer_offset: 0,
        row_pitch: 4,
        slice_pitch: 0,
        texture: TextureSubresource::whole(source_texture, TextureAspect::Color),
        extent: Extent3::texture_2d(2, 2),
    };
    assert_eq!(
        host.copy_buffer_to_texture(list, &sampled_copy(staging)),
        Err(GpuError::InvalidArgument(
            "texture is not a copy destination"
        ))
    );
    assert_eq!(
        host.copy_texture_to_buffer(list, &sampled_copy(staging)),
        Err(GpuError::InvalidArgument("texture is not a copy source"))
    );
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(source_texture, TextureAspect::Color),
                dst: TextureSubresource::whole(target_texture, TextureAspect::Color),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        Err(GpuError::InvalidArgument(
            "source texture is not a copy source"
        ))
    );

    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_texture(target_texture);
    host.destroy_texture(source_texture);
    host.destroy_texture(texture);
    host.destroy_buffer(staging);
    host.destroy_buffer(index);
    host.destroy_buffer(vertex);
}

fn shader_work_needs_a_bound_pipeline(cx: &Cx<'_>) {
    let host = cx.host;

    let compute = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(compute).unwrap();
    // A fresh list has no pipeline: a dispatch is refused, not recorded.
    assert_eq!(
        host.dispatch(compute, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidArgument("dispatch needs a bound pipeline"))
    );
    host.end_command_list(compute).unwrap();
    host.destroy_command_list(compute);

    // A pipeline destroyed after binding is stale at dispatch.
    let signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let words = [0x0723_0203u32, 0x0001_0000];
    let pipeline = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "cs"),
        ))
        .unwrap();
    let bound = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(bound).unwrap();
    host.bind_compute_pipeline(bound, pipeline).unwrap();
    host.destroy_compute_pipeline(pipeline);
    assert_eq!(
        host.dispatch(bound, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidHandle)
    );
    host.end_command_list(bound).unwrap();
    host.destroy_command_list(bound);
    host.destroy_root_signature(signature);

    let target = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let target_view = host
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .unwrap();
    let graphics = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(graphics).unwrap();
    host.begin_render_pass(
        graphics,
        &RenderPassDesc::color(&[ColorAttachment::load(target_view)]),
    )
    .unwrap();
    assert_eq!(
        host.draw(graphics, DrawArgs::new(3)),
        Err(GpuError::InvalidArgument("draw needs a bound pipeline"))
    );
    host.end_render_pass(graphics).unwrap();
    host.end_command_list(graphics).unwrap();
    host.destroy_command_list(graphics);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
}

fn draws_match_the_bound_pipeline_sample_count(cx: &Cx<'_>) {
    let host = cx.host;
    // A sample count outside the set the API can describe is refused rather
    // than rounded to a nearby one (`device::is_supported_sample_count`: "a
    // host must refuse it"), for a texture as for the pipeline below.
    for count in [3, 5, u32::MAX] {
        cx.refused(
            host.create_texture(&TextureDesc {
                sample_count: count,
                ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
            }),
            GpuError::InvalidArgument("unsupported sample count"),
        );
    }
    let empty = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&empty).unwrap();
    let vertex = cx.shader(ShaderStage::Vertex, ShaderCode::Dxil(&[0u8]), "vs", &empty);
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&[0u8]),
        "ps",
        &empty,
    );
    // A pipeline cannot promise a sample count the API cannot express. The
    // trait does not name the category, and a portable host that cannot
    // consume the placeholder shader at all may refuse with a named
    // `Unsupported` first; the mock names the sample count.
    let refused = host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: signature,
        vertex: vertex.desc(),
        fragment: fragment.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 3,
    });
    cx.refused(
        refused,
        GpuError::InvalidArgument("unsupported sample count"),
    );
    // Every check below draws through this pipeline, so a portable host that
    // refuses it with a named `Unsupported` ends the case here.
    let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: signature,
        vertex: vertex.desc(),
        fragment: fragment.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 4,
    })) else {
        host.destroy_root_signature(signature);
        return;
    };

    let single = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let single_view = host
        .create_texture_view(&TextureViewDesc::level_zero(single, Format::R8G8B8A8Unorm))
        .unwrap();
    let msaa = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
        })
        .unwrap();
    let msaa_view = host
        .create_texture_view(&TextureViewDesc::level_zero(msaa, Format::R8G8B8A8Unorm))
        .unwrap();

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    host.bind_graphics_pipeline(list, pipeline).unwrap();
    // The pipeline is 4x but the attachment is single-sampled.
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(single_view)]),
    )
    .unwrap();
    cx.refused(
        host.draw(list, DrawArgs::new(3)),
        GpuError::InvalidArgument("draw sample count does not match the pass"),
    );
    host.end_render_pass(list).unwrap();

    // The attachment format must match the pipeline too.
    let narrow = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::RENDER_TARGET)
        })
        .unwrap();
    let narrow_view = host
        .create_texture_view(&TextureViewDesc::level_zero(narrow, Format::R8Unorm))
        .unwrap();
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(narrow_view)]),
    )
    .unwrap();
    cx.refused(
        host.draw(list, DrawArgs::new(3)),
        GpuError::InvalidArgument("draw attachments do not match the pipeline"),
    );
    host.end_render_pass(list).unwrap();
    host.destroy_texture_view(narrow_view);
    host.destroy_texture(narrow);

    // The matching 4x attachment accepts the same draw.
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(msaa_view)]),
    )
    .unwrap();
    host.draw(list, DrawArgs::new(3)).unwrap();
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();
    host.destroy_command_list(list);

    host.destroy_texture_view(msaa_view);
    host.destroy_texture(msaa);
    host.destroy_texture_view(single_view);
    host.destroy_texture(single);
    host.destroy_graphics_pipeline(pipeline);
    host.destroy_root_signature(signature);
}

fn render_areas_and_view_aspects_are_validated(cx: &Cx<'_>) {
    let host = cx.host;
    let color = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(color, Format::R8G8B8A8Unorm))
        .unwrap();
    let copy_a = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let copy_b = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // A draw needs an open render pass: nothing can be recorded outside one.
    assert_eq!(
        host.draw(list, DrawArgs::new(3)),
        Err(GpuError::InvalidArgument(
            "draw needs an active render pass"
        ))
    );
    // A graphics list tracks its pass state: an unmatched end is refused.
    assert_eq!(
        host.end_render_pass(list),
        Err(GpuError::InvalidArgument("no render pass is active"))
    );
    let colors = [ColorAttachment::load(view)];

    // The render area is measured against the attachment, not just checked
    // for being non-empty: one pixel past a 4x4 edge is out of range.
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&colors).in_area(Rect::new(4, 0, 1, 1)),
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&colors).in_area(Rect::new(0, 4, 1, 1)),
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&colors).in_area(Rect::new(0, 0, 0, 1)),
        ),
        Err(GpuError::InvalidArgument("empty render area"))
    );
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&colors).in_area(Rect::new(0, 0, 1, 0)),
        ),
        Err(GpuError::InvalidArgument("empty render area"))
    );
    // A colour view cannot be attached as depth, even outside a pass.
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&colors).with_depth(DepthAttachment::clear(view, 1.0)),
        ),
        Err(GpuError::InvalidArgument(
            "depth attachment view is not depth"
        ))
    );
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&colors).in_area(Rect::new(3, 3, 1, 1)),
    )
    .unwrap();
    // A nested begin and a close with the pass still open are refused.
    assert_eq!(
        host.begin_render_pass(list, &RenderPassDesc::color(&colors)),
        Err(GpuError::InvalidArgument("render pass already active"))
    );
    assert_eq!(
        host.end_command_list(list),
        Err(GpuError::InvalidArgument("render pass is still open"))
    );
    // Transfer commands belong outside the pass.
    assert_eq!(
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(copy_a, 0, 4), copy_b, 0),
        ),
        Err(GpuError::InvalidArgument("transfer inside a render pass"))
    );
    // A view's attachment role is checked too: a valid colour view cannot be
    // cleared as depth.
    assert_eq!(
        host.clear_depth_stencil(list, view, 1.0, 0),
        Err(GpuError::InvalidArgument("depth view is not depth"))
    );
    host.end_render_pass(list).unwrap();
    // Outside the pass the same copy is legal.
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(copy_a, 0, 4), copy_b, 0),
    )
    .unwrap();
    // After the pass ends, an indexed draw is refused for the same reason.
    assert_eq!(
        host.draw_indexed(list, DrawIndexedArgs::new(3)),
        Err(GpuError::InvalidArgument(
            "draw needs an active render pass"
        ))
    );
    host.end_command_list(list).unwrap();

    // An aspect is only legal when the texture's format carries it.
    let mut depth_over_color = TextureViewDesc::level_zero(color, Format::R8G8B8A8Unorm);
    depth_over_color.aspect = TextureAspect::Depth;
    assert_eq!(
        host.create_texture_view(&depth_over_color),
        Err(GpuError::InvalidArgument(
            "view aspect does not match the format"
        ))
    );

    let depth = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let depth_view = host
        .create_texture_view(&TextureViewDesc::level_zero(depth, Format::D32Float))
        .unwrap();
    assert_eq!(host.texture_desc(depth).unwrap().format, Format::D32Float);
    let mut color_over_depth = TextureViewDesc::level_zero(depth, Format::D32Float);
    color_over_depth.aspect = TextureAspect::Color;
    assert_eq!(
        host.create_texture_view(&color_over_depth),
        Err(GpuError::InvalidArgument(
            "view aspect does not match the format"
        ))
    );

    // A valid depth view cannot be a colour target, and a depth-only pass is
    // accepted with it.
    let depth_list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(depth_list).unwrap();
    assert_eq!(
        host.clear_render_target(depth_list, depth_view, [0.0; 4]),
        Err(GpuError::InvalidArgument(
            "render target view is not colour"
        ))
    );
    assert_eq!(
        host.begin_render_pass(
            depth_list,
            &RenderPassDesc::color(&[ColorAttachment::load(depth_view)]),
        ),
        Err(GpuError::InvalidArgument(
            "colour attachment view is not colour"
        ))
    );
    host.begin_render_pass(
        depth_list,
        &RenderPassDesc::color(&[]).with_depth(DepthAttachment::clear(depth_view, 1.0)),
    )
    .unwrap();
    host.end_render_pass(depth_list).unwrap();
    host.end_command_list(depth_list).unwrap();
    host.destroy_command_list(depth_list);

    // With no explicit area the first attachment defines the whole area, so
    // it still has to fit every other attachment.
    let big = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let big_view = host
        .create_texture_view(&TextureViewDesc::level_zero(big, Format::R8G8B8A8Unorm))
        .unwrap();
    let unequal = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(unequal).unwrap();
    let both = [ColorAttachment::load(big_view), ColorAttachment::load(view)];
    assert_eq!(
        host.begin_render_pass(unequal, &RenderPassDesc::color(&both)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        host.begin_render_pass(
            unequal,
            &RenderPassDesc::color(&both).in_area(Rect::new(0, 0, 8, 8)),
        ),
        Err(GpuError::OutOfRange)
    );
    host.begin_render_pass(
        unequal,
        &RenderPassDesc::color(&both).in_area(Rect::new(0, 0, 4, 4)),
    )
    .unwrap();
    host.end_render_pass(unequal).unwrap();
    host.end_command_list(unequal).unwrap();
    host.destroy_command_list(unequal);
    host.destroy_texture_view(big_view);
    host.destroy_texture(big);

    // Every attachment must agree on the sample count.
    let msaa_color = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
        })
        .unwrap();
    let msaa_color_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            msaa_color,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let msaa_depth = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(
                4,
                4,
                Format::D32Float,
                TextureUsage {
                    depth_stencil: true,
                    ..TextureUsage::NONE
                },
            )
        })
        .unwrap();
    let msaa_depth_view = host
        .create_texture_view(&TextureViewDesc::level_zero(msaa_depth, Format::D32Float))
        .unwrap();
    let mixed = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(mixed).unwrap();
    assert_eq!(
        host.begin_render_pass(
            mixed,
            &RenderPassDesc::color(&[
                ColorAttachment::load(view),
                ColorAttachment::load(msaa_color_view),
            ]),
        ),
        Err(GpuError::InvalidArgument("attachment sample counts differ"))
    );
    assert_eq!(
        host.begin_render_pass(
            mixed,
            &RenderPassDesc::color(&[ColorAttachment::load(view)])
                .with_depth(DepthAttachment::clear(msaa_depth_view, 1.0)),
        ),
        Err(GpuError::InvalidArgument("attachment sample counts differ"))
    );
    host.begin_render_pass(
        mixed,
        &RenderPassDesc::color(&[ColorAttachment::load(msaa_color_view)])
            .with_depth(DepthAttachment::clear(msaa_depth_view, 1.0)),
    )
    .unwrap();
    host.end_render_pass(mixed).unwrap();
    host.end_command_list(mixed).unwrap();
    host.destroy_command_list(mixed);
    host.destroy_texture_view(msaa_depth_view);
    host.destroy_texture(msaa_depth);
    host.destroy_texture_view(msaa_color_view);
    host.destroy_texture(msaa_color);

    // A view does not confer attachment usage on its texture.
    let sampled_color = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let sampled_color_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            sampled_color,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let sampled_depth = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let sampled_depth_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            sampled_depth,
            Format::D32Float,
        ))
        .unwrap();
    let usage_list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(usage_list).unwrap();
    assert_eq!(
        host.clear_render_target(usage_list, sampled_color_view, [0.0; 4]),
        Err(GpuError::InvalidArgument(
            "colour attachment is not a render target"
        ))
    );
    assert_eq!(
        host.clear_depth_stencil(usage_list, sampled_depth_view, 1.0, 0),
        Err(GpuError::InvalidArgument(
            "depth attachment is not a depth target"
        ))
    );
    assert_eq!(
        host.begin_render_pass(
            usage_list,
            &RenderPassDesc::color(&[ColorAttachment::load(sampled_color_view)]),
        ),
        Err(GpuError::InvalidArgument(
            "colour attachment is not a render target"
        ))
    );
    assert_eq!(
        host.begin_render_pass(
            usage_list,
            &RenderPassDesc::color(&[ColorAttachment::load(view)])
                .with_depth(DepthAttachment::clear(sampled_depth_view, 1.0)),
        ),
        Err(GpuError::InvalidArgument(
            "depth attachment is not a depth target"
        ))
    );
    host.end_command_list(usage_list).unwrap();
    host.destroy_command_list(usage_list);
    host.destroy_texture_view(sampled_depth_view);
    host.destroy_texture(sampled_depth);
    host.destroy_texture_view(sampled_color_view);
    host.destroy_texture(sampled_color);

    // Clears are valid on a compute list too, as CommandListKind documents.
    let compute = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(compute).unwrap();
    host.clear_render_target(compute, view, [0.0, 0.0, 0.0, 1.0])
        .unwrap();
    host.clear_depth_stencil(compute, depth_view, 1.0, 0)
        .unwrap();
    host.end_command_list(compute).unwrap();
    host.destroy_command_list(compute);

    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth);
    host.destroy_command_list(list);
    host.destroy_buffer(copy_b);
    host.destroy_buffer(copy_a);
    host.destroy_texture_view(view);
    host.destroy_texture(color);
}

fn copies_are_validated_against_buffers_and_textures(cx: &Cx<'_>) {
    let host = cx.host;
    let small = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let large = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let staging = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();

    // A depth aspect on a colour texture is refused before the extent check.
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(small, TextureAspect::Depth),
                dst: TextureSubresource::whole(large, TextureAspect::Color),
                extent: Extent3::texture_2d(1, 1),
            },
        ),
        Err(GpuError::InvalidArgument(
            "aspect does not match the format"
        ))
    );

    // One texel starting at x = 4 of a 4x4 texture is outside it.
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(small, TextureAspect::Color)
                    .at(Offset3::new(4, 0, 0)),
                dst: TextureSubresource::whole(large, TextureAspect::Color),
                extent: Extent3::texture_2d(1, 1),
            },
        ),
        Err(GpuError::OutOfRange)
    );

    // The reviewer's shape: 64 rows of 256-byte RGBA8 rows need 16 KiB, which
    // a 512-byte staging buffer cannot hold even though its first row fits.
    assert_eq!(
        host.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: staging,
                buffer_offset: 0,
                row_pitch: 256,
                slice_pitch: 0,
                texture: TextureSubresource::whole(large, TextureAspect::Color),
                extent: Extent3::texture_2d(64, 64),
            },
        ),
        Err(GpuError::OutOfRange)
    );

    // A window that does fit is accepted: 4 R8 rows of 4 bytes are 16 bytes.
    host.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: staging,
            buffer_offset: 0,
            row_pitch: 4,
            slice_pitch: 0,
            texture: TextureSubresource::whole(small, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();

    // A row pitch narrower than the row is refused on its own.
    assert_eq!(
        host.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: staging,
                buffer_offset: 0,
                row_pitch: 2,
                slice_pitch: 0,
                texture: TextureSubresource::whole(small, TextureAspect::Color),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument("row pitch is too small"))
    );

    // A raw texture copy cannot change the texel layout, but the linear and
    // sRGB encodings of one layout are interchangeable.
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(small, TextureAspect::Color),
                dst: TextureSubresource::whole(large, TextureAspect::Color),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument("copy formats are incompatible"))
    );
    let srgb = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8UnormSrgb,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: TextureSubresource::whole(large, TextureAspect::Color),
            dst: TextureSubresource::whole(srgb, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();

    // A buffer copy describes one subresource; two array layers would need a
    // layout this v0 does not express, so it is refused rather than counted
    // as one layer's rows.
    let layers = host
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_layers(2),
        )
        .unwrap();
    assert_eq!(
        host.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: staging,
                buffer_offset: 0,
                row_pitch: 4,
                slice_pitch: 16,
                texture: TextureSubresource {
                    texture: layers,
                    subresource: SubresourceRange {
                        base_layer: 0,
                        layer_count: 2,
                        ..SubresourceRange::single(TextureAspect::Color)
                    },
                    offset: Offset3::ZERO,
                },
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument(
            "buffer copy addresses one subresource"
        ))
    );

    // A copy may not read and write the same texels of one texture, but an
    // adjacent region that only touches the edge is fine.
    let overlap = |src_x: u32, dst_x: u32, width: u32| TextureCopy {
        src: TextureSubresource::whole(small, TextureAspect::Color).at(Offset3::new(src_x, 0, 0)),
        dst: TextureSubresource::whole(small, TextureAspect::Color).at(Offset3::new(dst_x, 0, 0)),
        extent: Extent3::texture_2d(width, 4),
    };
    assert_eq!(
        host.copy_texture(list, &overlap(0, 1, 3)),
        Err(GpuError::InvalidArgument("overlapping texture copy"))
    );
    host.copy_texture(list, &overlap(0, 3, 1)).unwrap();
    host.copy_texture(list, &overlap(0, 1, 1)).unwrap();
    assert_eq!(
        host.copy_texture(list, &overlap(0, 0, 4)),
        Err(GpuError::InvalidArgument("overlapping texture copy"))
    );

    // Unequal windows and dimensionality have no destination mapping.
    let two_layers = host
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_layers(2),
        )
        .unwrap();
    let single = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource {
                    texture: two_layers,
                    subresource: SubresourceRange {
                        layer_count: 2,
                        ..SubresourceRange::single(TextureAspect::Color)
                    },
                    offset: Offset3::ZERO,
                },
                dst: TextureSubresource::whole(single, TextureAspect::Color),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument("copy subresource counts differ"))
    );
    let volume = host
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(volume, TextureAspect::Color),
                dst: TextureSubresource::whole(single, TextureAspect::Color),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument(
            "copy dimensions are incompatible"
        ))
    );

    // A transfer is not a resolve: a buffer cannot carry a multisampled
    // texture, and texture copies need matching sample counts.
    let msaa = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        })
        .unwrap();
    let msaa_other = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        })
        .unwrap();
    let plain = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let msaa_buffer = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let msaa_copy = BufferTextureCopy {
        buffer: msaa_buffer,
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 0,
        texture: TextureSubresource::whole(msaa, TextureAspect::Color),
        extent: Extent3::texture_2d(4, 4),
    };
    assert_eq!(
        host.copy_buffer_to_texture(list, &msaa_copy),
        Err(GpuError::InvalidArgument("buffer copy needs one sample"))
    );
    assert_eq!(
        host.copy_texture_to_buffer(list, &msaa_copy),
        Err(GpuError::InvalidArgument("buffer copy needs one sample"))
    );
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(msaa, TextureAspect::Color),
                dst: TextureSubresource::whole(plain, TextureAspect::Color),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument("copy sample counts differ"))
    );
    host.copy_texture(
        list,
        &TextureCopy {
            src: TextureSubresource::whole(msaa, TextureAspect::Color),
            dst: TextureSubresource::whole(msaa_other, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();

    // A buffer transfer names one aspect: a combined depth/stencil window is
    // refused in both directions, while the depth plane alone is accepted.
    let depth = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D24UnormS8Uint,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let depth_buffer = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let combined = BufferTextureCopy {
        buffer: depth_buffer,
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 0,
        texture: TextureSubresource::whole(depth, TextureAspect::DepthStencil),
        extent: Extent3::texture_2d(4, 4),
    };
    assert_eq!(
        host.copy_buffer_to_texture(list, &combined),
        Err(GpuError::InvalidArgument(
            "buffer copy needs one texture aspect"
        ))
    );
    assert_eq!(
        host.copy_texture_to_buffer(list, &combined),
        Err(GpuError::InvalidArgument(
            "buffer copy needs one texture aspect"
        ))
    );
    let depth_only = BufferTextureCopy {
        texture: TextureSubresource::whole(depth, TextureAspect::Depth),
        ..combined
    };
    host.copy_buffer_to_texture(list, &depth_only).unwrap();

    // Two windows of a combined format copy only when they name one aspect.
    let depth_other = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D24UnormS8Uint,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    assert_eq!(
        host.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(depth, TextureAspect::Depth),
                dst: TextureSubresource::whole(depth_other, TextureAspect::DepthStencil),
                extent: Extent3::texture_2d(4, 4),
            },
        ),
        Err(GpuError::InvalidArgument("copy aspects differ"))
    );
    host.copy_texture(
        list,
        &TextureCopy {
            src: TextureSubresource::whole(depth, TextureAspect::Depth),
            dst: TextureSubresource::whole(depth_other, TextureAspect::Depth),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();

    // A combined format's depth plane is 4 bytes, not the 8-byte texel, so
    // a tightly packed 4x4 depth upload fits a 64-byte buffer.
    let combined = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let combined_buffer = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let combined_copy = BufferTextureCopy {
        buffer: combined_buffer,
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 0,
        texture: TextureSubresource::whole(combined, TextureAspect::Depth),
        extent: Extent3::texture_2d(4, 4),
    };
    host.copy_buffer_to_texture(list, &combined_copy).unwrap();
    host.copy_texture_to_buffer(list, &combined_copy).unwrap();

    // A D16 depth transfer still needs a four-byte offset.
    let half = host
        .create_texture(&TextureDesc::texture_2d(
            1,
            1,
            Format::D16Unorm,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let half_buffer = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let mut half_copy = BufferTextureCopy {
        buffer: half_buffer,
        buffer_offset: 2,
        row_pitch: 2,
        slice_pitch: 0,
        texture: TextureSubresource::whole(half, TextureAspect::Depth),
        extent: Extent3::texture_2d(1, 1),
    };
    assert_eq!(
        host.copy_buffer_to_texture(list, &half_copy),
        Err(GpuError::InvalidArgument(
            "buffer offset is not texel-aligned"
        ))
    );
    assert_eq!(
        host.copy_texture_to_buffer(list, &half_copy),
        Err(GpuError::InvalidArgument(
            "buffer offset is not texel-aligned"
        ))
    );
    half_copy.buffer_offset = 0;
    host.copy_buffer_to_texture(list, &half_copy).unwrap();
    host.copy_texture_to_buffer(list, &half_copy).unwrap();

    host.end_command_list(list).unwrap();
    host.destroy_command_list(list);
    host.destroy_buffer(half_buffer);
    host.destroy_texture(half);
    host.destroy_buffer(combined_buffer);
    host.destroy_texture(combined);
    host.destroy_buffer(staging);
    host.destroy_buffer(depth_buffer);
    host.destroy_texture(depth_other);
    host.destroy_texture(depth);
    host.destroy_buffer(msaa_buffer);
    host.destroy_texture(plain);
    host.destroy_texture(msaa_other);
    host.destroy_texture(msaa);
    host.destroy_texture(volume);
    host.destroy_texture(single);
    host.destroy_texture(two_layers);
    host.destroy_texture(layers);
    host.destroy_texture(srgb);
    host.destroy_texture(large);
    host.destroy_texture(small);
}

fn a_refused_submission_keeps_its_recorded_copies(cx: &Cx<'_>) {
    let host = cx.host;
    let source = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let destination = host
        .create_buffer(&BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let mut fill = host.map_buffer(source, 0, 8).unwrap();
    fill.write(0, b"copydata").unwrap();
    host.unmap_buffer(fill);

    let fence = host.create_fence(0).unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(source, 0, 8), destination, 0),
    )
    .unwrap();
    host.end_command_list(list).unwrap();

    // The destination is mapped, so submission is refused before anything is
    // taken: the recorded copy must survive for the retry.
    let held = host.map_buffer(destination, 0, 8).unwrap();
    assert_eq!(
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1)),
        Err(GpuError::InvalidArgument("destination buffer is mapped"))
    );
    host.unmap_buffer(held);
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, None).unwrap();

    let mut read = host.map_buffer(destination, 0, 8).unwrap();
    let mut actual = [0u8; 8];
    read.read(0, &mut actual).unwrap();
    assert_eq!(&actual, b"copydata");

    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(destination);
    host.destroy_buffer(source);
}

/// [`HostGpu::texture_view_slots`]: a live view answers, its slot stays put
/// and is its own, and a dead view names none. Which slots a written view
/// holds is the host's choice (a host with no fixed set holds none).
fn texture_view_slots_follow_the_view(cx: &Cx<'_>) {
    let host = cx.host;
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let desc = TextureViewDesc::level_zero(texture, Format::R8Unorm);
    let first = host.create_texture_view(&desc).unwrap();
    let second = host.create_texture_view(&desc).unwrap();
    // The default is a refusal, which a host that has not implemented the
    // query may keep; the exact profile may not.
    if let Err(GpuError::Unsupported(_)) = host.texture_view_slots(first) {
        assert!(!cx.exact(), "the mock answers the query");
        println!("texture_view_slots: the host does not answer the query");
        return;
    }
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    host.write_descriptors(
        heap,
        0,
        &[Descriptor::Texture(first), Descriptor::Texture(second)],
    )
    .unwrap();
    let one = host.texture_view_slots(first).unwrap();
    let two = host.texture_view_slots(second).unwrap();
    assert_eq!(one.storage, None, "no unordered access view was written");
    if one.sampled.is_some() {
        assert_ne!(one.sampled, two.sampled, "each view has its own slot");
    }
    host.write_descriptors(heap, 1, &[Descriptor::Texture(first)])
        .unwrap();
    assert_eq!(host.texture_view_slots(first), Ok(one));

    host.destroy_texture_view(first);
    assert_eq!(host.texture_view_slots(first), Err(GpuError::InvalidHandle));
    assert_eq!(host.texture_view_slots(second), Ok(two));
    host.destroy_descriptor_heap(heap);
    host.destroy_texture(texture);
}

fn views_are_registry_checked_and_keep_their_slots(cx: &Cx<'_>) {
    let host = cx.host;
    let texture = |host: &dyn HostGpu| {
        host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap()
    };
    let a = texture(host);
    let b = texture(host);
    let view_a = host
        .create_texture_view(&TextureViewDesc::level_zero(a, Format::R8Unorm))
        .unwrap();
    let view_b = host
        .create_texture_view(&TextureViewDesc::level_zero(b, Format::R8Unorm))
        .unwrap();
    // A third view over the *first* texture: its slot index (2) is past the
    // texture registry (2 entries), which is the shape a descriptor write has
    // to resolve in the view registry, not the texture one.
    let view_a2 = host
        .create_texture_view(&TextureViewDesc::level_zero(a, Format::R8Unorm))
        .unwrap();
    // Slot numbers are the mock's allocation order, not a trait promise.
    if cx.exact() {
        assert_eq!(view_a.index(), 0);
        assert_eq!(view_b.index(), 1);
        assert_eq!(view_a2.index(), 2);
    }

    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            1,
        ))
        .unwrap();
    host.write_descriptors(heap, 0, &[Descriptor::Texture(view_a2)])
        .unwrap();

    // Destroying B clears only B's view slot; the later slot does not shift,
    // so the third view keeps its id and keeps working.
    host.destroy_texture(b);
    assert_eq!(
        host.write_descriptors(heap, 0, &[Descriptor::Texture(view_b)]),
        Err(GpuError::InvalidHandle)
    );
    host.write_descriptors(heap, 0, &[Descriptor::Texture(view_a2)])
        .unwrap();

    // The old id stays invalid after a new view is created, the new view
    // works, and the surviving view is untouched. The mock reuses the freed
    // slot with a bumped generation; only the exact profile asserts that
    // policy.
    let view_b2 = host
        .create_texture_view(&TextureViewDesc::level_zero(a, Format::R8Unorm))
        .unwrap();
    if cx.exact() {
        assert_eq!(view_b2.index(), view_b.index());
        assert_ne!(view_b2.generation(), view_b.generation());
    }
    assert_eq!(
        host.write_descriptors(heap, 0, &[Descriptor::Texture(view_b)]),
        Err(GpuError::InvalidHandle)
    );
    host.write_descriptors(heap, 0, &[Descriptor::Texture(view_b2)])
        .unwrap();
    host.write_descriptors(heap, 0, &[Descriptor::Texture(view_a2)])
        .unwrap();

    host.destroy_descriptor_heap(heap);
    host.destroy_texture(a);
}

fn a_mapping_is_owned_by_the_host_that_minted_it(cx: &Cx<'_>) {
    // Two live hosts can mint the same BufferId; two mocks always mint the
    // same first one. A range minted by one must never clear the other's
    // mapping state, even for the same slot, offset and length. Equal ids are
    // the mock's allocation order, so only the exact profile asserts them; the
    // ownership checks below hold either way.
    let a = cx.host;
    let second = (cx.make)();
    let b = &*second.host;
    let desc = || BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
    let a_buffer = a.create_buffer(&desc()).unwrap();
    let b_buffer = b.create_buffer(&desc()).unwrap();
    if cx.exact() {
        assert_eq!(a_buffer, b_buffer);
    }

    let mut a_mapping = a.map_buffer(a_buffer, 0, 8).unwrap();
    let b_mapping = b.map_buffer(b_buffer, 0, 8).unwrap();

    // A range minted elsewhere is ignored: A's mapping is still live, so a
    // second map of the same buffer still fails.
    a.unmap_buffer(b_mapping);
    cx.refused(
        a.map_buffer(a_buffer, 0, 8),
        GpuError::InvalidArgument("buffer is already mapped"),
    );

    // ... and destroying A's buffer still defers the release to its window,
    // which keeps reading and writing.
    a.destroy_buffer(a_buffer);
    assert_eq!(a.buffer_desc(a_buffer).unwrap().size, 8);
    a_mapping.write(0, b"live").unwrap();
    let mut actual = [0u8; 4];
    a_mapping.read(0, &mut actual).unwrap();
    assert_eq!(&actual, b"live");

    // The owning host's unmap clears the state and releases the deferred
    // storage.
    a.unmap_buffer(a_mapping);
    assert_eq!(a.buffer_desc(a_buffer), Err(GpuError::InvalidHandle));

    // The foreign unmap did not clear B's state either. That range was
    // consumed by the cross-host call (a caller error), so a fresh buffer
    // proves B can still map and unmap its own windows.
    cx.refused(
        b.map_buffer(b_buffer, 0, 8),
        GpuError::InvalidArgument("buffer is already mapped"),
    );
    let b_second = b.create_buffer(&desc()).unwrap();
    let mut b_second_mapping = b.map_buffer(b_second, 0, 8).unwrap();
    b_second_mapping.write(0, b"back").unwrap();
    b.unmap_buffer(b_second_mapping);
    let mut remapped = b.map_buffer(b_second, 0, 8).unwrap();
    let mut actual = [0u8; 4];
    remapped.read(0, &mut actual).unwrap();
    assert_eq!(&actual, b"back");
    b.unmap_buffer(remapped);

    b.destroy_buffer(b_second);
    b.destroy_buffer(b_buffer);
}

fn texture_views_must_have_a_compatible_format(cx: &Cx<'_>) {
    let host = cx.host;
    let texture = |format: Format| {
        host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            format,
            TextureUsage::SAMPLED,
        ))
        .unwrap()
    };
    let r8 = texture(Format::R8Unorm);
    let rgba = texture(Format::R8G8B8A8Unorm);
    let bgra = texture(Format::B8G8R8A8Unorm);
    let bgra_srgb = texture(Format::B8G8R8A8UnormSrgb);
    let depth = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let incompatible = GpuError::InvalidArgument("view format is incompatible with the texture");

    // A texel size is not enough: a 16-byte float format cannot view an 8-bit
    // texture.
    assert_eq!(
        host.create_texture_view(&TextureViewDesc::level_zero(r8, Format::R32G32B32A32Float)),
        Err(incompatible)
    );
    // Equal size is not enough either: the channel order is part of the
    // format.
    assert_eq!(
        host.create_texture_view(&TextureViewDesc::level_zero(rgba, Format::B8G8R8A8Unorm)),
        Err(incompatible)
    );
    // Colour and depth classes never mix, even at the same size.
    assert_eq!(
        host.create_texture_view(&TextureViewDesc::level_zero(depth, Format::R32Float)),
        Err(incompatible)
    );
    // RFC 0011 section 4.2: copies take D3D12's typeless groups, but a view
    // keeps the exact/sRGB rule, so the other member of a group is a cast
    // that the neutral view refuses (and `A8Unorm` is no `R8Unorm` view).
    let r8_uint = texture(Format::R8Uint);
    let r16_float = texture(Format::R16Float);
    let r16_uint = texture(Format::R16Uint);
    let rg16 = texture(Format::R16G16Float);
    for (of, view) in [
        (r8, Format::R8Uint),
        (r8_uint, Format::R8Unorm),
        (r8, Format::A8Unorm),
        (r16_float, Format::R16Uint),
        (r16_uint, Format::R16Float),
        (rg16, Format::R16G16Unorm),
        (rg16, Format::R32G32Float),
    ] {
        assert_eq!(
            host.create_texture_view(&TextureViewDesc::level_zero(of, view)),
            Err(incompatible),
            "{view:?}"
        );
    }
    host.destroy_texture(rg16);
    host.destroy_texture(r16_uint);
    host.destroy_texture(r16_float);
    host.destroy_texture(r8_uint);

    // Same-format views work.
    host.create_texture_view(&TextureViewDesc::level_zero(r8, Format::R8Unorm))
        .unwrap();
    host.create_texture_view(&TextureViewDesc::level_zero(bgra, Format::B8G8R8A8Unorm))
        .unwrap();
    // The linear/sRGB pair is compatible in both directions for each 8-bit RGBA
    // layout: same texels, same channel order, only the transfer function
    // differs.
    host.create_texture_view(&TextureViewDesc::level_zero(
        rgba,
        Format::R8G8B8A8UnormSrgb,
    ))
    .unwrap();
    let rgba_srgb = texture(Format::R8G8B8A8UnormSrgb);
    host.create_texture_view(&TextureViewDesc::level_zero(
        rgba_srgb,
        Format::R8G8B8A8Unorm,
    ))
    .unwrap();
    host.create_texture_view(&TextureViewDesc::level_zero(
        bgra_srgb,
        Format::B8G8R8A8Unorm,
    ))
    .unwrap();
    let bgra_linear = texture(Format::B8G8R8A8Unorm);
    host.create_texture_view(&TextureViewDesc::level_zero(
        bgra_linear,
        Format::B8G8R8A8UnormSrgb,
    ))
    .unwrap();

    // The swapchain path uses the same check: a B8G8R8A8Unorm image accepts
    // its own format and the sRGB view a frame would render through.
    let swapchain = host
        .create_swapchain(&SwapchainDesc::new(
            SurfaceTarget::win32(0x0000_1234, 0x0000_5678),
            8,
            8,
            Format::B8G8R8A8Unorm,
        ))
        .unwrap();
    let image = host.acquire_next_image(swapchain, None).unwrap();
    host.create_texture_view(&TextureViewDesc::level_zero(
        image.texture,
        Format::B8G8R8A8Unorm,
    ))
    .unwrap();
    host.create_texture_view(&TextureViewDesc::level_zero(
        image.texture,
        Format::B8G8R8A8UnormSrgb,
    ))
    .unwrap();
    host.destroy_swapchain(swapchain);

    host.destroy_texture(depth);
    host.destroy_texture(bgra_linear);
    host.destroy_texture(bgra_srgb);
    host.destroy_texture(bgra);
    host.destroy_texture(rgba_srgb);
    host.destroy_texture(rgba);
    host.destroy_texture(r8);
}

fn indexed_draws_are_bounded_by_the_bound_index_view(cx: &Cx<'_>) {
    let host = cx.host;
    let indices = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::INDEX))
        .unwrap();
    let target = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let target_view = host
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // This recording is submitted, so the attachment leaves `Common`
    // explicitly; it stays a render target for the later recordings.
    host.barriers(
        list,
        &[Barrier::texture(
            target,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(target_view)]),
    )
    .unwrap();
    // A draw needs a pipeline as well as a pass.
    let empty = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&empty).unwrap();
    let vertex = cx.shader(ShaderStage::Vertex, ShaderCode::Dxil(&[0u8]), "vs", &empty);
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&[0u8]),
        "ps",
        &empty,
    );
    // Every check below draws through this pipeline, so a portable host that
    // refuses the placeholder shader with a named `Unsupported` ends the case
    // here, after closing what it opened.
    let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: signature,
        vertex: vertex.desc(),
        fragment: fragment.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })) else {
        host.end_render_pass(list).unwrap();
        host.end_command_list(list).unwrap();
        host.destroy_command_list(list);
        host.destroy_root_signature(signature);
        host.destroy_texture_view(target_view);
        host.destroy_texture(target);
        host.destroy_buffer(indices);
        return;
    };
    host.bind_graphics_pipeline(list, pipeline).unwrap();

    // No binding yet: an indexed draw is refused, not silently recorded.
    cx.refused(
        host.draw_indexed(list, DrawIndexedArgs::new(1)),
        GpuError::InvalidArgument("no index buffer bound"),
    );

    // Four bytes of Uint16 are two indices; index 1 is the last valid one.
    host.set_index_buffer(
        list,
        IndexBufferView::whole(indices, 4, IndexFormat::Uint16),
    )
    .unwrap();

    // Intervening recorded commands do not drop the binding.
    host.set_viewports(list, &[Viewport::new(0.0, 0.0, 8.0, 8.0)])
        .unwrap();
    host.set_scissors(list, &[ScissorRect::new(0, 0, 8, 8)])
        .unwrap();
    host.draw_indexed(list, DrawIndexedArgs::new(1)).unwrap();
    host.draw_indexed(
        list,
        DrawIndexedArgs {
            first_index: 1,
            ..DrawIndexedArgs::new(1)
        },
    )
    .unwrap();

    // One past the end is refused with a named reason.
    cx.refused(
        host.draw_indexed(
            list,
            DrawIndexedArgs {
                first_index: 2,
                ..DrawIndexedArgs::new(1)
            },
        ),
        GpuError::InvalidArgument("indexed draw exceeds the bound index buffer"),
    );
    // The range check uses checked arithmetic, so it cannot wrap. The trait
    // says a draw past the end is refused, not with which category; the mock
    // answers `OutOfRange`.
    cx.refused(
        host.draw_indexed(
            list,
            DrawIndexedArgs {
                first_index: u32::MAX,
                ..DrawIndexedArgs::new(2)
            },
        ),
        GpuError::OutOfRange,
    );

    // The binding and the accepted draws survive to submission.
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list])).unwrap();
    // A submission with no signal completes only through `wait_idle` or a
    // later signal: wait before re-recording the list or destroying anything
    // it references.
    host.wait_idle().unwrap();
    if let Some(counters) = cx.counters {
        assert_eq!(counters.submissions(), 1);
    }

    // A new recording starts with no index buffer: the binding was recording
    // state, not list state.
    host.begin_command_list(list).unwrap();
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(target_view)]),
    )
    .unwrap();
    host.bind_graphics_pipeline(list, pipeline).unwrap();
    cx.refused(
        host.draw_indexed(list, DrawIndexedArgs::new(1)),
        GpuError::InvalidArgument("no index buffer bound"),
    );
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();

    // A destroyed index buffer is stale at draw time, even though the binding
    // itself was valid when recorded.
    host.reset_command_list(list).unwrap();
    host.begin_command_list(list).unwrap();
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::load(target_view)]),
    )
    .unwrap();
    host.bind_graphics_pipeline(list, pipeline).unwrap();
    host.set_index_buffer(
        list,
        IndexBufferView::whole(indices, 4, IndexFormat::Uint16),
    )
    .unwrap();
    host.destroy_buffer(indices);
    assert_eq!(
        host.draw_indexed(list, DrawIndexedArgs::new(1)),
        Err(GpuError::InvalidHandle)
    );
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_graphics_pipeline(pipeline);
    host.destroy_root_signature(signature);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
    host.destroy_buffer(indices);
}

fn descriptor_writes_and_tables_are_validated(cx: &Cx<'_>) {
    let host = cx.host;
    let heap: DescriptorHeapId = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 2))
        .unwrap();

    // A buffer descriptor in a sampler heap is a kind mismatch.
    cx.refused_as(
        host.write_descriptors(heap, 0, &[Descriptor::Buffer(BufferView::raw(0, 16))]),
        GpuError::InvalidArgument("descriptor kind mismatch"),
    );
    // A run that leaves the heap is out of range.
    assert_eq!(
        host.write_descriptors(
            heap,
            1,
            &[
                Descriptor::Sampler(SamplerDesc::linear_wrap()),
                Descriptor::Sampler(SamplerDesc::linear_wrap()),
            ]
        ),
        Err(GpuError::OutOfRange)
    );
    host.write_descriptors(heap, 0, &[Descriptor::Sampler(SamplerDesc::linear_wrap())])
        .unwrap();
    // Mixed mip filtering, comparison sampling, and all built-in border colours.
    for border_color in [
        BorderColor::TransparentBlack,
        BorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite,
    ] {
        host.write_descriptors(
            heap,
            1,
            &[Descriptor::Sampler(SamplerDesc {
                filter: Filter::Linear,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Border,
                compare: Some(CompareOp::LessEqual),
                border_color,
                ..SamplerDesc::linear_wrap()
            })],
        )
        .unwrap();
    }

    // Descriptor copies must be balanced and between equal kind heaps.
    let other = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    cx.refused(
        host.copy_descriptors(&[DescriptorCopy::new(
            DescriptorRange::new(other, 0, 1),
            DescriptorRange::new(heap, 0, 1),
        )]),
        GpuError::InvalidArgument("descriptor copy kind mismatch"),
    );
    cx.refused_as(
        host.copy_descriptors(&[DescriptorCopy::new(
            DescriptorRange::new(heap, 0, 2),
            DescriptorRange::new(heap, 0, 1),
        )]),
        GpuError::InvalidArgument("descriptor copy length mismatch"),
    );

    // The table checks below bind with no pipeline, which the mock accepts and
    // RFC 0008 has a Vulkan host refuse ("root binding without a pipeline"),
    // so they are the exact profile's. The descriptor writes around them run
    // in every profile. A portable form would first bind a pipeline built from
    // the caller's `Fixtures` on a signature that matches each table; it is not
    // part of this case yet.
    let exact = cx.exact();

    // Descriptor::StorageTexture is valid in both SRV and UAV heaps (requires
    // unordered_access) and refused in CBV and Sampler heaps.
    let cbv_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ConstantBufferView,
            1,
        ))
        .unwrap();
    let uav_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            2,
        ))
        .unwrap();
    let storage_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let storage_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            storage_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let sampled_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let sampled_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            sampled_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();

    cx.refused_as(
        host.write_descriptors(cbv_heap, 0, &[Descriptor::StorageTexture(storage_view)]),
        GpuError::InvalidArgument("descriptor kind mismatch"),
    );
    cx.refused_as(
        host.write_descriptors(heap, 0, &[Descriptor::StorageTexture(storage_view)]),
        GpuError::InvalidArgument("descriptor kind mismatch"),
    );
    cx.refused_as(
        host.write_descriptors(other, 0, &[Descriptor::StorageTexture(sampled_view)]),
        GpuError::InvalidArgument("texture is not an unordered access"),
    );
    cx.refused_as(
        host.write_descriptors(uav_heap, 0, &[Descriptor::StorageTexture(sampled_view)]),
        GpuError::InvalidArgument("texture is not an unordered access"),
    );
    host.write_descriptors(
        other,
        0,
        &[
            Descriptor::Texture(sampled_view),
            Descriptor::StorageTexture(storage_view),
        ],
    )
    .unwrap();
    host.write_descriptors(uav_heap, 0, &[Descriptor::StorageTexture(storage_view)])
        .unwrap();
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(uav_heap, 1, 1),
        DescriptorRange::new(uav_heap, 0, 1),
    )])
    .unwrap();
    host.descriptors_written(DescriptorRange::new(other, 0, 2));
    host.descriptors_written(DescriptorRange::new(uav_heap, 0, 2));

    // A descriptor table must not name a run outside its heap.
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(list).unwrap();
    if exact {
        assert_eq!(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(heap, 1, 2)])
            ),
            Err(GpuError::OutOfRange)
        );
    }

    // A heap with no writes cannot be bound: every slot the table reads must
    // hold a descriptor.
    let unwritten = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    if exact {
        cx.refused(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(unwritten, 0, 2)]),
            ),
            GpuError::InvalidArgument("descriptor range is not written"),
        );
    }
    host.write_descriptors(
        unwritten,
        0,
        &[Descriptor::Buffer(BufferView::raw(0x1000, 16))],
    )
    .unwrap();
    // Slot 0 is written and may be bound; slot 1 is still a hole.
    if exact {
        host.set_descriptor_table(
            list,
            DescriptorTable::new(0, &[DescriptorRange::new(unwritten, 0, 1)]),
        )
        .unwrap();
        cx.refused(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(unwritten, 0, 2)]),
            ),
            GpuError::InvalidArgument("descriptor range is not written"),
        );
    }

    // A staging heap is a copy source, not a shader-visible binding.
    let staging_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(DescriptorKind::Sampler, 1)
        })
        .unwrap();
    host.write_descriptors(
        staging_heap,
        0,
        &[Descriptor::Sampler(SamplerDesc::linear_wrap())],
    )
    .unwrap();
    if exact {
        cx.refused(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(staging_heap, 0, 1)]),
            ),
            GpuError::InvalidArgument("descriptor heap is not shader visible"),
        );
    }
    host.destroy_descriptor_heap(staging_heap);
    if exact {
        host.destroy_texture_view(storage_view);
        assert_eq!(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(other, 1, 1)]),
            ),
            Err(GpuError::InvalidHandle)
        );
        assert_eq!(
            host.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 1, 1)]),
            ),
            Err(GpuError::InvalidHandle)
        );
    }
    host.end_command_list(list).unwrap();

    // A draw on a compute list is refused by kind.
    let draw_list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(draw_list).unwrap();
    assert!(
        host.draw(draw_list, crate::command::DrawArgs::new(3))
            .is_err()
    );

    host.destroy_command_list(draw_list);
    host.destroy_command_list(list);
    host.destroy_texture_view(sampled_view);
    host.destroy_texture(sampled_tex);
    host.destroy_texture_view(storage_view);
    host.destroy_texture(storage_tex);
    host.destroy_descriptor_heap(uav_heap);
    host.destroy_descriptor_heap(cbv_heap);
    host.destroy_descriptor_heap(unwritten);
    host.destroy_descriptor_heap(other);
    host.destroy_descriptor_heap(heap);
}

/// RFC 0010 section 4: `global_barriers` follows `Features::global_barriers`
/// (#189).
///
/// With the flag false the whole group answers `Unsupported("global
/// barriers")`, whatever the slice, and records nothing: the list still
/// closes and submits. With it true the call is the contract's behaviour:
/// section 4.5's rows in order with their strings, an empty slice and
/// slices of no-ops recording nothing, and real barriers recording. A host
/// that has the flag false skips the behaviour half by name.
fn global_barriers_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let narrow = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(list).unwrap();

    if !host.features().global_barriers {
        println!("conformance:   global barriers not supported: refusal branch only");
        for barriers in [
            &[GlobalBarrier::FULL][..],
            &[narrow, GlobalBarrier::FULL],
            &[],
        ] {
            assert_eq!(
                host.global_barriers(list, barriers),
                Err(GpuError::Unsupported("global barriers"))
            );
        }
        // The refusals recorded nothing: the list ends and runs.
        host.end_command_list(list).unwrap();
        let fence = host.create_fence(0).unwrap();
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
            .unwrap();
        host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
        host.destroy_fence(fence);
        host.destroy_command_list(list);
        return;
    }

    // Recording: the pipeline sync, a narrow barrier, an empty slice, and a
    // slice whose elements order nothing.
    let no_before = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::NONE,
        SyncStages::ALL,
        MemoryAccess::ANY_READ,
    );
    let no_after = GlobalBarrier::new(
        SyncStages::ALL,
        MemoryAccess::ANY_WRITE,
        SyncStages::NONE,
        MemoryAccess::NONE,
    );
    host.global_barriers(list, &[GlobalBarrier::FULL]).unwrap();
    host.global_barriers(list, &[narrow]).unwrap();
    host.global_barriers(list, &[]).unwrap();
    host.global_barriers(list, &[no_before, no_after]).unwrap();
    host.global_barriers(list, &[narrow, no_before, GlobalBarrier::FULL])
        .unwrap();

    // Row 5, then row 6, with the shared strings: a graphics stage on a
    // compute list, and an access its side's stages cannot perform. A
    // refusal records nothing.
    let wrong_kind = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING,
        MemoryAccess::NONE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    let outside = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(
        host.global_barriers(list, &[GlobalBarrier::FULL, wrong_kind]),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    assert_eq!(
        host.global_barriers(list, &[outside]),
        Err(GpuError::InvalidArgument(
            "global barrier access outside its stages"
        ))
    );
    host.end_command_list(list).unwrap();

    // Row 2: a closed list is not recording, an empty slice included.
    for barriers in [&[GlobalBarrier::FULL][..], &[]] {
        assert_eq!(
            host.global_barriers(list, barriers),
            Err(GpuError::InvalidArgument("command list is not recording"))
        );
    }
    // A copy list runs only copy stages (row 5).
    let copy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(copy).unwrap();
    assert_eq!(
        host.global_barriers(copy, &[narrow]),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    host.global_barriers(
        copy,
        &[GlobalBarrier::new(
            SyncStages::COPY,
            MemoryAccess::COPY_WRITE,
            SyncStages::COPY,
            MemoryAccess::COPY_READ,
        )],
    )
    .unwrap();
    host.end_command_list(copy).unwrap();

    // Row 3: a non-empty slice inside an open render pass; an empty slice and
    // a barrier after the pass record.
    let target = host
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
                .starting_in(ResourceState::RenderTarget),
        )
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .unwrap();
    let graphics = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(graphics).unwrap();
    host.begin_render_pass(
        graphics,
        &RenderPassDesc::color(&[ColorAttachment::load(view)]),
    )
    .unwrap();
    assert_eq!(
        host.global_barriers(graphics, &[GlobalBarrier::FULL]),
        Err(GpuError::Unsupported("barrier inside a render pass"))
    );
    host.global_barriers(graphics, &[]).unwrap();
    host.end_render_pass(graphics).unwrap();
    host.global_barriers(graphics, &[GlobalBarrier::FULL])
        .unwrap();
    host.end_command_list(graphics).unwrap();

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list, copy, graphics]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();

    // Row 1: a destroyed list.
    host.destroy_command_list(copy);
    assert_eq!(
        host.global_barriers(copy, &[GlobalBarrier::FULL]),
        Err(GpuError::InvalidHandle)
    );
    host.destroy_fence(fence);
    host.destroy_command_list(graphics);
    host.destroy_command_list(list);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
}

/// RFC 0011 (F1, #204): the neutral formats `R32G32Float`, `R16G16Unorm`,
/// `R16Uint` and `R8Uint`, D3D12's typeless copy groups, integer clears, and
/// the A8 rule.
///
/// - **Row sizing.** A 13x7 texture of each format takes a buffer copy in at
///   a 256-byte pitch and out at that pitch and at exactly its row (13
///   texels of 8, 4, 2 and 1 bytes), and a pitch one texel short of the row is
///   refused in both directions. A host that has no such texture answers a
///   named `Unsupported`, and the portable profile skips that format by name.
/// - **Copy groups.** `R8Unorm` <-> `R8Uint`, `R16Float` <-> `R16Uint`, and
///   `R16G16Float` <-> `R16G16Unorm` texture copies are accepted both ways;
///   `R32G32Float` <-> `R16G16Float` and the other cross-group pairs are
///   `InvalidArgument`.
/// - **Integer clears.** A float clear of `R8Uint`, `R16Uint` and `R32Uint`
///   targets is accepted outside a pass, inside one and as a load, whatever the
///   floats (NaN, a negative value, infinity): the host converts them.
/// - **The A8 rule.** `Features::a8` decides every `A8Unorm` texture: one it
///   gives a path is created, and one it gives none is refused by name.
fn neutral_formats_follow_rfc_0011(cx: &Cx<'_>) {
    let host = cx.host;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let fence = host.create_fence(0).unwrap();
    let mut signalled = 0;
    let mut run = |list: crate::handle::CommandListId| {
        signalled += 1;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, signalled))
            .unwrap();
        host.wait_fence(fence, signalled, Some(10_000_000_000))
            .unwrap();
        host.destroy_command_list(list);
    };
    let sampled = |format| TextureDesc::texture_2d(13, 7, format, TextureUsage::SAMPLED);

    // Row sizing, per format. The buffers are the same for each: a 256-byte
    // pitch for 7 rows.
    let upload = host
        .create_buffer(&BufferDesc::new(4096, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let readback = host
        .create_buffer(
            &BufferDesc::new(4096, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let mut sized = 0;
    for (format, texel) in [
        (Format::R32G32Float, 8u32),
        (Format::R16G16Unorm, 4),
        (Format::R16Uint, 2),
        (Format::R8Uint, 1),
    ] {
        assert_eq!(format.bytes_per_pixel(), Some(texel), "{format:?}");
        assert_eq!(format.row_bytes(13), Some(u64::from(13 * texel)));
        let Some(texture) = cx.supported(host.create_texture(&sampled(format))) else {
            println!("conformance:   {format:?} is not available: sizing skipped");
            continue;
        };
        let row = 13 * texel;
        let copy = |row_pitch| BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: 0,
            texture: TextureSubresource::whole(texture, TextureAspect::Color),
            extent: Extent3::texture_2d(13, 7),
        };
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[
                Barrier::texture(
                    texture,
                    colour,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ),
                Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )
        .unwrap();
        host.copy_buffer_to_texture(list, &copy(256)).unwrap();
        // One texel short of the row: refused, whatever the format's size.
        let short = GpuError::InvalidArgument("row pitch is too small");
        cx.refused(host.copy_buffer_to_texture(list, &copy(row - texel)), short);
        host.barriers(
            list,
            &[Barrier::texture(
                texture,
                colour,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        )
        .unwrap();
        // The texture reads back at the 256-byte pitch and, into another part
        // of the buffer, at exactly its row.
        let out = |offset, row_pitch| BufferTextureCopy {
            buffer: readback,
            buffer_offset: offset,
            ..copy(row_pitch)
        };
        host.copy_texture_to_buffer(list, &out(0, 256)).unwrap();
        host.copy_texture_to_buffer(list, &out(2048, row)).unwrap();
        cx.refused(
            host.copy_texture_to_buffer(list, &out(2048, row - texel)),
            short,
        );
        host.end_command_list(list).unwrap();
        run(list);
        host.destroy_texture(texture);
        sized += 1;
    }
    host.destroy_buffer(readback);
    host.destroy_buffer(upload);
    println!("conformance:   {sized} of 4 new formats sized");

    // Copy groups: the typeless pairs both ways, and the pairs outside a
    // group.
    let formats = [
        Format::R8Unorm,
        Format::R8Uint,
        Format::R16G16Float,
        Format::R16G16Unorm,
        Format::R16Float,
        Format::R16Uint,
        Format::R32G32Float,
    ];
    let textures: Vec<Option<_>> = formats
        .iter()
        .map(|&format| cx.supported(host.create_texture(&sampled(format))))
        .collect();
    let copy = |from, to| TextureCopy {
        src: TextureSubresource::whole(from, TextureAspect::Color),
        dst: TextureSubresource::whole(to, TextureAspect::Color),
        extent: Extent3::texture_2d(13, 7),
    };
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // Every texture leaves `Common`: even index is a source, odd a
    // destination, and the copies below keep to that.
    let mut moved = Vec::new();
    for (index, texture) in textures.iter().enumerate() {
        if let Some(texture) = texture {
            let after = if index % 2 == 0 {
                ResourceState::CopySource
            } else {
                ResourceState::CopyDest
            };
            moved.push(Barrier::texture(
                *texture,
                colour,
                ResourceState::Common,
                after,
            ));
        }
    }
    host.barriers(list, &moved).unwrap();
    // Indices: 0 R8Unorm, 1 R8Uint, 2 R16G16Float, 3 R16G16Unorm, 4
    // R16Float, 5 R16Uint, 6 R32G32Float. The group pairs run source ->
    // destination.
    let mut grouped = 0;
    for (from, to) in [(0, 1), (2, 3), (4, 5)] {
        if let (Some(from), Some(to)) = (textures[from], textures[to]) {
            host.copy_texture(list, &copy(from, to)).unwrap();
            grouped += 1;
        }
    }
    // The other direction needs the roles swapped, so it moves each texture
    // across the list: destination -> source and source -> destination.
    let mut swapped = Vec::new();
    for (index, texture) in textures.iter().enumerate() {
        if let Some(texture) = texture {
            let (before, after) = if index % 2 == 0 {
                (ResourceState::CopySource, ResourceState::CopyDest)
            } else {
                (ResourceState::CopyDest, ResourceState::CopySource)
            };
            swapped.push(Barrier::texture(*texture, colour, before, after));
        }
    }
    host.barriers(list, &swapped).unwrap();
    for (from, to) in [(1, 0), (3, 2), (5, 4)] {
        if let (Some(from), Some(to)) = (textures[from], textures[to]) {
            host.copy_texture(list, &copy(from, to)).unwrap();
            grouped += 1;
        }
    }
    // Outside the groups: refused before anything is recorded. `R32G32Float`
    // must not move to or from the 16-bit pairs, and the 8-bit, 16-bit and
    // 32-bit groups do not mix.
    let incompatible = GpuError::InvalidArgument("copy formats are incompatible");
    for (from, to) in [
        (6, 2),
        (2, 6),
        (6, 3),
        (6, 4),
        (4, 6),
        (6, 5),
        (0, 3),
        (1, 2),
        (0, 2),
        (1, 3),
        (4, 2),
        (5, 1),
        (5, 2),
    ] {
        if let (Some(from), Some(to)) = (textures[from], textures[to]) {
            cx.refused_as(host.copy_texture(list, &copy(from, to)), incompatible);
        }
    }
    host.end_command_list(list).unwrap();
    run(list);
    println!("conformance:   {grouped} typeless-group copies accepted");
    for texture in textures.into_iter().flatten() {
        host.destroy_texture(texture);
    }

    // Integer clears: any floats (including 65535 and overflow), in all three
    // places.
    let floats = [f32::NAN, -2.0, 3.7, f32::INFINITY];
    let range = [0.0, 0.9, 65535.0, 70000.0];
    for format in [Format::R8Uint, Format::R16Uint, Format::R32Uint] {
        let desc = TextureDesc::texture_2d(4, 4, format, TextureUsage::RENDER_TARGET);
        let Some(target) = cx.supported(host.create_texture(&desc)) else {
            println!("conformance:   {format:?} is not renderable: clears skipped");
            continue;
        };
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(target, format))
            .unwrap();
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[Barrier::texture(
                target,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .unwrap();
        host.clear_render_target(list, view, floats).unwrap();
        host.clear_render_target(list, view, range).unwrap();
        let load = [ColorAttachment::load(view)];
        host.begin_render_pass(list, &RenderPassDesc::color(&load))
            .unwrap();
        host.clear_render_target(list, view, floats).unwrap();
        host.clear_render_target(list, view, range).unwrap();
        host.end_render_pass(list).unwrap();
        let clear = [ColorAttachment::clear(view, floats)];
        host.begin_render_pass(list, &RenderPassDesc::color(&clear))
            .unwrap();
        host.end_render_pass(list).unwrap();
        let clear_range = [ColorAttachment::clear(view, range)];
        host.begin_render_pass(list, &RenderPassDesc::color(&clear_range))
            .unwrap();
        host.end_render_pass(list).unwrap();
        host.end_command_list(list).unwrap();
        run(list);
        host.destroy_texture_view(view);
        host.destroy_texture(target);
    }

    // The A8 rule decides: a texture it gives a path is created, and one it
    // gives none is refused by name, never created another way.
    let a8 = host.features().a8;
    for (usage, name) in [
        (
            TextureUsage::SAMPLED,
            "texture format usage: A8Unorm sampled",
        ),
        (
            TextureUsage::RENDER_TARGET,
            "texture format usage: A8Unorm render target",
        ),
    ] {
        let desc = TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage);
        match a8.path(&desc) {
            Some(path) => {
                println!("conformance:   A8Unorm {usage:?} takes the {path:?} path");
                host.destroy_texture(host.create_texture(&desc).unwrap());
            }
            None => cx.refused(host.create_texture(&desc), GpuError::Unsupported(name)),
        }
    }
    // (F2b) The rows the fallback adds: a texture the rule gives no path is
    // refused by the first usage neither path carries, or by
    // `a8 multisampling` when only the sample count keeps it out, and one it
    // gives a path is the device's to create (so nothing asserted here).
    let storage = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    for (usage, samples, what) in [
        (storage, 1, "storage"),
        (
            TextureUsage::RENDER_TARGET,
            4,
            "a multisampled render target",
        ),
        (
            TextureUsage {
                sampled: true,
                ..TextureUsage::RENDER_TARGET
            },
            4,
            "a multisampled sampled render target",
        ),
    ] {
        let desc = TextureDesc {
            sample_count: samples,
            ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage)
        };
        if a8.path(&desc).is_some() {
            println!("conformance:   A8Unorm {what} takes a path on this host");
            continue;
        }
        // The rule's own carried usages, with the fallback's when it has one.
        let fallback = crate::device::A8Support::FALLBACK_USAGE;
        let carried =
            |native: bool, fallback_usage: bool| native || (a8.fallback && fallback_usage);
        let missing = [
            (
                usage.sampled,
                carried(a8.native.sampled, fallback.sampled),
                "sampled",
            ),
            (
                usage.render_target,
                carried(a8.native.render_target, fallback.render_target),
                "render target",
            ),
            (
                usage.depth_stencil,
                carried(a8.native.depth_stencil, fallback.depth_stencil),
                "depth stencil",
            ),
            (
                usage.unordered_access,
                carried(a8.native.unordered_access, fallback.unordered_access),
                "storage",
            ),
            (
                usage.copy_source,
                carried(a8.native.copy_source, fallback.copy_source),
                "copy source",
            ),
            (
                usage.copy_dest,
                carried(a8.native.copy_dest, fallback.copy_dest),
                "copy destination",
            ),
        ]
        .into_iter()
        .find(|(asked, carried, _)| *asked && !*carried)
        .map(|(_, _, name)| name);
        let expected = match missing {
            Some("sampled") => "texture format usage: A8Unorm sampled",
            Some("render target") => "texture format usage: A8Unorm render target",
            Some("depth stencil") => "texture format usage: A8Unorm depth stencil",
            Some("storage") => "texture format usage: A8Unorm storage",
            Some("copy source") => "texture format usage: A8Unorm copy source",
            Some("copy destination") => "texture format usage: A8Unorm copy destination",
            _ => "a8 multisampling",
        };
        println!("conformance:   A8Unorm {what} has no path: refused as {expected:?}");
        cx.refused(host.create_texture(&desc), GpuError::Unsupported(expected));
    }

    // (#328) A texture created in an sRGB format may carry the unordered-access
    // usage, as on D3D12: its UAV is the linear partner's view. The sRGB view
    // of it stays a shader resource, and an sRGB view as a storage record is
    // refused by name whichever way it is written.
    let storage = TextureUsage {
        sampled: true,
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let texture = match host.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8UnormSrgb,
        storage,
    )) {
        Ok(texture) => texture,
        // A device with no storage on the pair, or one that will not extend
        // the usage, names the usage it lacks; the mock never refuses it.
        Err(GpuError::Unsupported("texture format usage: R8G8B8A8UnormSrgb storage")) => {
            println!("conformance:   R8G8B8A8UnormSrgb storage: refused by name on this host");
            host.destroy_fence(fence);
            return;
        }
        Err(error) => panic!("sRGB texture with storage: {error:?}"),
    };
    let linear = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    let srgb = host
        .create_texture_view(&TextureViewDesc::level_zero(
            texture,
            Format::R8G8B8A8UnormSrgb,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            2,
        ))
        .unwrap();
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    let srgb_storage = GpuError::InvalidArgument("storage view in an sRGB format");
    cx.refused(
        host.write_descriptors(uav, 0, &[Descriptor::Texture(srgb)]),
        srgb_storage,
    );
    cx.refused(
        host.write_descriptors(srv, 0, &[Descriptor::StorageTexture(srgb)]),
        srgb_storage,
    );
    // A device without the RFC 0005 texture set, or without storage writes
    // that name no format, answers the accepted records `Unsupported`; that
    // is a named skip of this half, not a failure.
    let accepted = host
        .write_descriptors(uav, 0, &[Descriptor::Texture(linear)])
        .and_then(|()| host.write_descriptors(srv, 0, &[Descriptor::Texture(srgb)]));
    match accepted {
        Ok(()) => println!(
            "conformance:   R8G8B8A8UnormSrgb storage: created, linear UAV and sRGB SRV accepted, sRGB UAV refused"
        ),
        Err(GpuError::Unsupported(what)) => println!(
            "conformance:   R8G8B8A8UnormSrgb storage: created, sRGB UAV refused; linear UAV and sRGB SRV records skipped ({what})"
        ),
        Err(error) => panic!("linear UAV and sRGB SRV records: {error:?}"),
    }
    host.destroy_descriptor_heap(srv);
    host.destroy_descriptor_heap(uav);
    host.destroy_texture_view(srgb);
    host.destroy_texture_view(linear);
    host.destroy_texture(texture);
    host.destroy_fence(fence);
}

fn separate_alpha_blending_is_accepted_on_render_targets(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );

    let blends = [
        BlendState::replace(),
        BlendState::alpha(),
        BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::One,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
        ),
        BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::Zero,
            BlendFactor::One,
            BlendOp::Subtract,
        ),
        BlendState::separate(
            BlendFactor::DstColor,
            BlendFactor::OneMinusDstColor,
            BlendOp::ReverseSubtract,
            BlendFactor::SrcColor,
            BlendFactor::DstColor,
            BlendOp::Min,
        ),
        BlendState::separate(
            BlendFactor::One,
            BlendFactor::Zero,
            BlendOp::Max,
            BlendFactor::OneMinusSrcColor,
            BlendFactor::OneMinusDstColor,
            BlendOp::Max,
        ),
    ];

    let mut pipelines = Vec::with_capacity(blends.len());
    for blend in blends {
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(blend)];
        if let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })) {
            pipelines.push(pipeline);
        }
    }

    // Independent colour and alpha equations across two colour attachments.
    let independent = [
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::alpha()),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(blends[2]),
    ];
    if let Some(two_targets) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: signature,
        vertex: vertex.desc(),
        fragment: fragment.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &independent,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })) {
        host.destroy_graphics_pipeline(two_targets);
    }

    // A colour write mask is pipeline state like the blend: a partial mask, a
    // single channel, an empty mask (a draw that writes nothing) and a mask
    // beside a blend are all accepted.
    let masked = [
        RenderTargetState::new(Format::R8G8B8A8Unorm)
            .with_write_mask(ColorWriteMask::RED | ColorWriteMask::BLUE),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(ColorWriteMask::NONE),
        RenderTargetState::new(Format::R8G8B8A8Unorm)
            .with_blend(blends[2])
            .with_write_mask(ColorWriteMask::ALPHA),
    ];
    for target in masked {
        let targets = [target];
        if let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })) {
            host.destroy_graphics_pipeline(pipeline);
        }
    }

    // Integer targets never blend, even with separate alpha fields.
    let integer_targets = [RenderTargetState::new(Format::R32Uint).with_blend(blends[2])];
    cx.refused(
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &integer_targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        }),
        GpuError::Unsupported("render target blend"),
    );

    if let Some(&first_separate) = pipelines.get(2) {
        let target = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage::RENDER_TARGET,
            ))
            .unwrap();
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
            .unwrap();
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .unwrap();
        let attachments = [ColorAttachment::clear(view, [0.0, 0.0, 0.0, 1.0])];
        host.begin_render_pass(list, &RenderPassDesc::color(&attachments))
            .unwrap();
        host.bind_graphics_pipeline(list, first_separate).unwrap();
        host.end_render_pass(list).unwrap();
        host.end_command_list(list).unwrap();
        host.submit(&SubmitDesc::new(&[list])).unwrap();
        host.wait_idle().unwrap();
        host.destroy_command_list(list);
        host.destroy_texture_view(view);
        host.destroy_texture(target);
    }

    for pipeline in pipelines {
        host.destroy_graphics_pipeline(pipeline);
    }
    host.destroy_root_signature(signature);
}

fn standard_vertex_formats_are_accepted_in_graphics_pipelines(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );

    let formats = [
        (VertexFormat::Unorm8x2, 2),
        (VertexFormat::Snorm8x2, 2),
        (VertexFormat::Uint8x2, 2),
        (VertexFormat::Sint8x2, 2),
        (VertexFormat::Unorm8x4, 4),
        (VertexFormat::Snorm8x4, 4),
        (VertexFormat::Uint8x4, 4),
        (VertexFormat::Sint8x4, 4),
        (VertexFormat::Float16, 2),
        (VertexFormat::Unorm16, 2),
        (VertexFormat::Snorm16, 2),
        (VertexFormat::Uint16, 2),
        (VertexFormat::Sint16, 2),
        (VertexFormat::Float16x2, 4),
        (VertexFormat::Unorm16x2, 4),
        (VertexFormat::Snorm16x2, 4),
        (VertexFormat::Uint16x2, 4),
        (VertexFormat::Sint16x2, 4),
        (VertexFormat::Float16x4, 8),
        (VertexFormat::Unorm16x4, 8),
        (VertexFormat::Snorm16x4, 8),
        (VertexFormat::Uint16x4, 8),
        (VertexFormat::Sint16x4, 8),
        (VertexFormat::Float32, 4),
        (VertexFormat::Float32x2, 8),
        (VertexFormat::Float32x3, 12),
        (VertexFormat::Float32x4, 16),
        (VertexFormat::Uint32, 4),
        (VertexFormat::Uint32x2, 8),
        (VertexFormat::Uint32x3, 12),
        (VertexFormat::Uint32x4, 16),
        (VertexFormat::Sint32, 4),
        (VertexFormat::Sint32x2, 8),
        (VertexFormat::Sint32x3, 12),
        (VertexFormat::Sint32x4, 16),
        (VertexFormat::Unorm10_10_10_2, 4),
    ];
    for (format, size) in formats {
        assert_eq!(format.size(), size, "{format:?} size");
    }

    // Group in batches of 4 so even minimal devices (4 vertex buffer slots)
    // and 16-attribute limits accept every format.
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let mut pipelines = Vec::new();
    for chunk in formats.chunks(4) {
        let mut offset = 0u32;
        let elements: Vec<VertexElement> = chunk
            .iter()
            .enumerate()
            .map(|(index, &(format, size))| {
                // Keep each attribute aligned to 4 bytes in this portable check.
                let aligned = offset.next_multiple_of(4);
                let element = VertexElement::new(index as u32, 0, aligned, format);
                offset = aligned + size;
                element
            })
            .collect();
        if let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &elements,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })) {
            pipelines.push((pipeline, offset.next_multiple_of(4)));
        }
    }

    // Duplicate vertex location is refused.
    let duplicate = [
        VertexElement::new(0, 0, 0, VertexFormat::Unorm8x4),
        VertexElement::new(0, 0, 4, VertexFormat::Float16x2),
    ];
    cx.refused(
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &duplicate,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        }),
        GpuError::InvalidArgument("duplicate vertex location"),
    );

    if let Some(&(pipeline, stride)) = pipelines.first() {
        let vertex_buffer = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::VERTEX))
            .unwrap();
        let target = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage::RENDER_TARGET,
            ))
            .unwrap();
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
            .unwrap();
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .unwrap();
        let attachments = [ColorAttachment::clear(view, [0.0, 0.0, 0.0, 1.0])];
        host.begin_render_pass(list, &RenderPassDesc::color(&attachments))
            .unwrap();
        host.bind_graphics_pipeline(list, pipeline).unwrap();
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertex_buffer,
                offset: 0,
                stride,
                size: 256,
            }],
        )
        .unwrap();
        host.end_render_pass(list).unwrap();
        host.end_command_list(list).unwrap();
        host.submit(&SubmitDesc::new(&[list])).unwrap();
        host.wait_idle().unwrap();
        host.destroy_command_list(list);
        host.destroy_texture_view(view);
        host.destroy_texture(target);
        host.destroy_buffer(vertex_buffer);
    }

    for (pipeline, _) in pipelines {
        host.destroy_graphics_pipeline(pipeline);
    }
    host.destroy_root_signature(signature);
}

fn compute_subgroup_size_is_validated_and_optional(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let shader = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Dxil(&dxil),
        "cs",
        &signature_desc,
    );

    // Default (`None`) uses the device's default subgroup size.
    let default_pipeline = cx.supported(
        host.create_compute_pipeline(&ComputePipelineDesc::new(signature, shader.desc())),
    );
    let supports_shader = default_pipeline.is_some();
    if let Some(default_pipeline) = default_pipeline {
        host.destroy_compute_pipeline(default_pipeline);
    }

    // Invalid subgroup sizes (0 and non-power-of-two) are refused with InvalidArgument.
    for invalid_size in [0, 3] {
        let result = host.create_compute_pipeline(
            &ComputePipelineDesc::new(signature, shader.desc()).with_subgroup_size(invalid_size),
        );
        if supports_shader {
            cx.refused_as(result, GpuError::InvalidArgument("subgroup size"));
        } else {
            cx.refused(result, GpuError::InvalidArgument("subgroup size"));
        }
    }

    // Supported power-of-two sizes succeed or are refused with a named Unsupported.
    for size in [8, 32, 64] {
        if let Some(pipeline) = cx.supported(host.create_compute_pipeline(
            &ComputePipelineDesc::new(signature, shader.desc()).with_subgroup_size(size),
        )) {
            host.destroy_compute_pipeline(pipeline);
        }
    }

    host.destroy_root_signature(signature);
}

fn graphics_subgroup_size_is_validated_and_optional(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = GraphicsPipelineDesc {
        root_signature: signature,
        vertex: vertex.desc(),
        fragment: fragment.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    let base_supported = if let Some(pipeline) = cx.supported(host.create_graphics_pipeline(&base))
    {
        host.destroy_graphics_pipeline(pipeline);
        true
    } else {
        false
    };

    match host.create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(base)) {
        Ok(pipeline) => {
            host.destroy_graphics_pipeline(pipeline);
            for invalid_size in [0, 3] {
                cx.refused_as(
                    host.create_graphics_pipeline_ex(
                        &GraphicsPipelineDescEx::new(base).with_vertex_subgroup_size(invalid_size),
                    ),
                    GpuError::InvalidArgument("subgroup size"),
                );
                cx.refused_as(
                    host.create_graphics_pipeline_ex(
                        &GraphicsPipelineDescEx::new(base)
                            .with_fragment_subgroup_size(invalid_size),
                    ),
                    GpuError::InvalidArgument("subgroup size"),
                );
            }
            for size in [8, 32, 64, 1024] {
                if let Some(pipeline) = cx.supported(host.create_graphics_pipeline_ex(
                    &GraphicsPipelineDescEx::new(base).with_vertex_subgroup_size(size),
                )) {
                    host.destroy_graphics_pipeline(pipeline);
                }
                if let Some(pipeline) = cx.supported(host.create_graphics_pipeline_ex(
                    &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(size),
                )) {
                    host.destroy_graphics_pipeline(pipeline);
                }
            }
        }
        Err(error) => {
            let expected = GpuError::Unsupported("subgroup size");
            if base_supported {
                cx.refused_as(Err::<crate::GraphicsPipelineId, _>(error), expected.clone());
            } else {
                cx.refused(Err::<crate::GraphicsPipelineId, _>(error), expected.clone());
            }
            for size in [0, 3, 32, 64] {
                for desc in [
                    GraphicsPipelineDescEx::new(base).with_vertex_subgroup_size(size),
                    GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(size),
                ] {
                    let result = host.create_graphics_pipeline_ex(&desc);
                    if base_supported {
                        cx.refused_as(result, expected.clone());
                    } else {
                        cx.refused(result, expected.clone());
                    }
                }
            }
        }
    }

    host.destroy_root_signature(signature);
}

fn structured_buffer_views_are_validated(cx: &Cx<'_>) {
    let host = cx.host;
    let buffer = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            2,
        ))
        .unwrap();

    // Valid raw and structured views (including size 0) succeed across hosts.
    host.write_descriptors(
        srv,
        0,
        &[
            Descriptor::Buffer(BufferView::raw(address, 64)),
            Descriptor::Buffer(BufferView::structured(address, 64, 16)),
            Descriptor::Buffer(BufferView::structured(address, 0, 16)),
        ],
    )
    .unwrap();
    host.write_descriptors(
        uav,
        0,
        &[Descriptor::Buffer(BufferView::structured(address, 128, 16))],
    )
    .unwrap();

    // Invalid arguments are refused with InvalidArgument on both MockHost and VkHost.
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(address, 65, 16))],
        ),
        GpuError::InvalidArgument("structured buffer view size"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::raw(address + 2, 64))],
        ),
        GpuError::InvalidArgument("buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(
                address + 2,
                64,
                16,
            ))],
        ),
        GpuError::InvalidArgument("buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::structured(address, 64, 16)
            })],
        ),
        GpuError::InvalidArgument("structured buffer view cannot have a format"),
    );

    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(srv);
    host.destroy_buffer(buffer);
}

fn extended_uncompressed_and_bc_formats_round_trip(cx: &Cx<'_>) {
    let host = cx.host;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let fence = host.create_fence(0).unwrap();
    let mut signalled = 0u64;
    let mut run = |list: crate::handle::CommandListId| {
        signalled += 1;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, signalled))
            .unwrap();
        host.wait_fence(fence, signalled, Some(10_000_000_000))
            .unwrap();
        host.destroy_command_list(list);
    };

    let upload = host
        .create_buffer(&BufferDesc::new(8192, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let readback = host
        .create_buffer(
            &BufferDesc::new(8192, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();

    // 1. All 27 new uncompressed formats: sizing, upload/readback transfers, and
    // row-pitch validation.
    let uncompressed = [
        (Format::R8Snorm, 1u32),
        (Format::R8Sint, 1),
        (Format::R8G8Unorm, 2),
        (Format::R8G8Snorm, 2),
        (Format::R8G8Uint, 2),
        (Format::R8G8Sint, 2),
        (Format::R8G8B8A8Snorm, 4),
        (Format::R8G8B8A8Uint, 4),
        (Format::R8G8B8A8Sint, 4),
        (Format::R16Unorm, 2),
        (Format::R16Snorm, 2),
        (Format::R16Sint, 2),
        (Format::R16G16Snorm, 4),
        (Format::R16G16Uint, 4),
        (Format::R16G16Sint, 4),
        (Format::R16G16B16A16Unorm, 8),
        (Format::R16G16B16A16Snorm, 8),
        (Format::R16G16B16A16Uint, 8),
        (Format::R16G16B16A16Sint, 8),
        (Format::R32Sint, 4),
        (Format::R32G32Uint, 8),
        (Format::R32G32Sint, 8),
        (Format::R32G32B32A32Uint, 16),
        (Format::R32G32B32A32Sint, 16),
        (Format::R10G10B10A2Unorm, 4),
        (Format::R10G10B10A2Uint, 4),
        (Format::R9G9B9E5Ufloat, 4),
    ];
    let transfer_sampled = TextureUsage {
        sampled: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    for (format, bpp) in uncompressed {
        assert_eq!(format.bytes_per_pixel(), Some(bpp), "{format:?}");
        assert_eq!(format.block_bytes(), Some(bpp), "{format:?}");
        assert_eq!(format.block_extent(), (1, 1), "{format:?}");
        let desc = TextureDesc::texture_2d(7, 5, format, transfer_sampled);
        let Some(tex) = cx.supported(host.create_texture(&desc)) else {
            continue;
        };
        let row = 7 * bpp;
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[
                Barrier::texture(tex, colour, ResourceState::Common, ResourceState::CopyDest),
                Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )
        .unwrap();
        let copy_to = BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch: row,
            slice_pitch: 0,
            texture: TextureSubresource::whole(tex, TextureAspect::Color),
            extent: Extent3::texture_2d(7, 5),
        };
        host.copy_buffer_to_texture(list, &copy_to).unwrap();
        cx.refused_as(
            host.copy_buffer_to_texture(
                list,
                &BufferTextureCopy {
                    row_pitch: row - bpp,
                    ..copy_to
                },
            ),
            GpuError::InvalidArgument("row pitch is too small"),
        );
        host.barriers(
            list,
            &[Barrier::texture(
                tex,
                colour,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        )
        .unwrap();
        host.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                row_pitch: 256,
                ..copy_to
            },
        )
        .unwrap();
        host.end_command_list(list).unwrap();
        run(list);
        host.destroy_texture(tex);
    }

    // 2. Integer and normalized render-target clears (Sint, packed Uint, 16-bit Unorm).
    for (format, clear_val) in [
        (Format::R8Sint, [-12.7, 5.2, 0.0, 1.0]),
        (Format::R32Sint, [-42.9, 1.0, 2.0, 3.0]),
        (Format::R10G10B10A2Uint, [900.0, 12.0, 1023.0, 3.0]),
        (Format::R16Unorm, [0.5, 0.0, 0.0, 1.0]),
        (Format::R16G16B16A16Unorm, [0.25, 0.5, 0.75, 1.0]),
    ] {
        let rt_desc = TextureDesc::texture_2d(4, 4, format, TextureUsage::RENDER_TARGET);
        let Some(tex) = cx.supported(host.create_texture(&rt_desc)) else {
            continue;
        };
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, format))
            .unwrap();
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[Barrier::texture(
                tex,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .unwrap();
        let clear = [ColorAttachment::clear(view, clear_val)];
        host.begin_render_pass(list, &RenderPassDesc::color(&clear))
            .unwrap();
        host.end_render_pass(list).unwrap();
        host.end_command_list(list).unwrap();
        run(list);
        host.destroy_texture_view(view);
        host.destroy_texture(tex);
    }

    // 3. Expanded typeless copy compatibility & incompatibilities.
    for (src_fmt, dst_fmt, ok) in [
        (Format::R10G10B10A2Unorm, Format::R10G10B10A2Uint, true),
        (Format::R8Unorm, Format::R8Sint, true),
        (Format::R32Float, Format::R32Sint, true),
        (Format::R9G9B9E5Ufloat, Format::R32Uint, true),
        (Format::R32Uint, Format::R9G9B9E5Ufloat, true),
    ] {
        let Some(src) = cx.supported(host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            src_fmt,
            TextureUsage {
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))) else {
            continue;
        };
        let Some(dst) = cx.supported(host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            dst_fmt,
            TextureUsage {
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))) else {
            host.destroy_texture(src);
            continue;
        };
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[
                Barrier::texture(
                    src,
                    colour,
                    ResourceState::Common,
                    ResourceState::CopySource,
                ),
                Barrier::texture(dst, colour, ResourceState::Common, ResourceState::CopyDest),
            ],
        )
        .unwrap();
        let copy = TextureCopy {
            src: TextureSubresource::whole(src, TextureAspect::Color),
            dst: TextureSubresource::whole(dst, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        };
        if ok {
            host.copy_texture(list, &copy).unwrap();
        } else {
            cx.refused_as(
                host.copy_texture(list, &copy),
                GpuError::InvalidArgument("copy formats are incompatible"),
            );
        }
        host.end_command_list(list).unwrap();
        run(list);
        host.destroy_texture(dst);
        host.destroy_texture(src);
    }

    // 4. BC1-BC7 compressed textures: gating, validation, 6x6 -> 3x3 -> 1x1 mip
    // tail upload/readback, sRGB view aliasing, and BC typeless copy groups.
    let bc_formats = [
        (Format::Bc1Unorm, 8u32),
        (Format::Bc1UnormSrgb, 8),
        (Format::Bc2Unorm, 16),
        (Format::Bc2UnormSrgb, 16),
        (Format::Bc3Unorm, 16),
        (Format::Bc3UnormSrgb, 16),
        (Format::Bc4Unorm, 8),
        (Format::Bc4Snorm, 8),
        (Format::Bc5Unorm, 16),
        (Format::Bc5Snorm, 16),
        (Format::Bc6hUfloat, 16),
        (Format::Bc6hSfloat, 16),
        (Format::Bc7Unorm, 16),
        (Format::Bc7UnormSrgb, 16),
    ];
    if !host.features().texture_compression_bc {
        for (format, _) in bc_formats {
            cx.refused_as(
                host.create_texture(&TextureDesc::texture_2d(4, 4, format, transfer_sampled)),
                GpuError::Unsupported("texture compression bc"),
            );
        }
    } else {
        cx.refused_as(
            host.create_texture(&TextureDesc::texture_1d(
                4,
                Format::Bc1Unorm,
                transfer_sampled,
            )),
            GpuError::Unsupported("1D compressed texture"),
        );
        cx.refused_as(
            host.create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::Bc1Unorm,
                TextureUsage::RENDER_TARGET,
            )),
            GpuError::Unsupported("compressed texture usage"),
        );
        for (format, block_bytes) in bc_formats {
            assert_eq!(format.bytes_per_pixel(), None, "{format:?}");
            assert_eq!(format.block_bytes(), Some(block_bytes), "{format:?}");
            assert_eq!(format.block_extent(), (4, 4), "{format:?}");

            let desc = TextureDesc::texture_2d(6, 6, format, transfer_sampled).with_mips(3);
            let Some(tex) = cx.supported(host.create_texture(&desc)) else {
                continue;
            };
            let list = host.create_command_list(CommandListKind::Graphics).unwrap();
            host.begin_command_list(list).unwrap();
            let all_mips = SubresourceRange::whole(TextureAspect::Color, 3, 1);
            host.barriers(
                list,
                &[
                    Barrier::texture(
                        tex,
                        all_mips,
                        ResourceState::Common,
                        ResourceState::CopyDest,
                    ),
                    Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
                    Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
                ],
            )
            .unwrap();
            for (mip, ext, blocks) in [
                (0u32, Extent3::texture_2d(6, 6), 2u32),
                (1, Extent3::texture_2d(3, 3), 1),
                (2, Extent3::texture_2d(1, 1), 1),
            ] {
                let mip_range = SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                };
                host.copy_buffer_to_texture(
                    list,
                    &BufferTextureCopy {
                        buffer: upload,
                        buffer_offset: 0,
                        row_pitch: blocks * block_bytes,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: tex,
                            subresource: mip_range,
                            offset: Offset3::ZERO,
                        },
                        extent: ext,
                    },
                )
                .unwrap();
            }
            host.barriers(
                list,
                &[Barrier::texture(
                    tex,
                    all_mips,
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                )],
            )
            .unwrap();
            // Read back mip 0 (6x6) and mip 1 (3x3).
            for (mip, ext, blocks, buf_off) in [
                (0u32, Extent3::texture_2d(6, 6), 2u32, 0u64),
                (1, Extent3::texture_2d(3, 3), 1, 256),
            ] {
                let mip_range = SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                };
                host.copy_texture_to_buffer(
                    list,
                    &BufferTextureCopy {
                        buffer: readback,
                        buffer_offset: buf_off,
                        row_pitch: blocks * block_bytes,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: tex,
                            subresource: mip_range,
                            offset: Offset3::ZERO,
                        },
                        extent: ext,
                    },
                )
                .unwrap();
            }
            host.end_command_list(list).unwrap();
            run(list);
            host.destroy_texture(tex);
        }

        // BC sRGB view aliasing in both directions, and unaligned sub-block refusal.
        for (lin, srgb) in [
            (Format::Bc1Unorm, Format::Bc1UnormSrgb),
            (Format::Bc2Unorm, Format::Bc2UnormSrgb),
            (Format::Bc3Unorm, Format::Bc3UnormSrgb),
            (Format::Bc7Unorm, Format::Bc7UnormSrgb),
        ] {
            if let Some(tex) = cx.supported(host.create_texture(&TextureDesc::texture_2d(
                8,
                8,
                lin,
                transfer_sampled,
            ))) {
                let v_lin = host
                    .create_texture_view(&TextureViewDesc::level_zero(tex, lin))
                    .unwrap();
                let v_srgb = host
                    .create_texture_view(&TextureViewDesc::level_zero(tex, srgb))
                    .unwrap();
                host.destroy_texture_view(v_srgb);
                host.destroy_texture_view(v_lin);
                let list = host.create_command_list(CommandListKind::Graphics).unwrap();
                host.begin_command_list(list).unwrap();
                cx.refused_as(
                    host.copy_buffer_to_texture(
                        list,
                        &BufferTextureCopy {
                            buffer: upload,
                            buffer_offset: 0,
                            row_pitch: 16,
                            slice_pitch: 0,
                            texture: TextureSubresource::whole(tex, TextureAspect::Color),
                            extent: Extent3::texture_2d(2, 2),
                        },
                    ),
                    GpuError::InvalidArgument("block-compressed copy extent is not block-aligned"),
                );
                host.end_command_list(list).unwrap();
                host.destroy_command_list(list);
                host.destroy_texture(tex);
            }
        }
    }

    host.destroy_buffer(readback);
    host.destroy_buffer(upload);
    host.destroy_fence(fence);
}

/// Size-compatible compressed <-> uncompressed `copy_texture` works for both
/// direct block-aligned mips and partial-block tail mips, while mismatched-width
/// copies, unaligned offsets/extents, OOB destinations, and cross-compression
/// texture views stay refused.
fn compressed_uncompressed_copies_follow_size_compatibility(cx: &Cx<'_>) {
    let host = cx.host;
    if !host.features().texture_compression_bc {
        println!(
            "conformance:   device lacks texture_compression_bc; skipping compressed <-> uncompressed copy case"
        );
        return;
    }

    let transfer = TextureUsage {
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let u128_2x2 = host
        .create_texture(
            &TextureDesc::texture_2d(2, 2, Format::R32G32B32A32Uint, transfer).with_mips(2),
        )
        .unwrap();
    let bc3_8x8 = host
        .create_texture(&TextureDesc::texture_2d(8, 8, Format::Bc3Unorm, transfer).with_mips(4))
        .unwrap();
    let u64_2x2 = host
        .create_texture(&TextureDesc::texture_2d(2, 2, Format::R32G32Uint, transfer))
        .unwrap();
    let bc1_8x8 = host
        .create_texture(&TextureDesc::texture_2d(8, 8, Format::Bc1Unorm, transfer))
        .unwrap();
    let u128_2x1 = host
        .create_texture(&TextureDesc::texture_2d(
            2,
            1,
            Format::R32G32B32A32Uint,
            transfer,
        ))
        .unwrap();
    let bc3_2x2 = host
        .create_texture(&TextureDesc::texture_2d(2, 2, Format::Bc3Unorm, transfer))
        .unwrap();

    let sub = |texture, mip, offset| TextureSubresource {
        texture,
        subresource: SubresourceRange {
            aspect: TextureAspect::Color,
            base_mip: mip,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        },
        offset,
    };

    let fence = host.create_fence(0).unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    let mips_2 = SubresourceRange::whole(TextureAspect::Color, 2, 1);
    let mips_4 = SubresourceRange::whole(TextureAspect::Color, 4, 1);
    let mip_1 = SubresourceRange::single(TextureAspect::Color);
    host.barriers(
        list,
        &[
            Barrier::texture(
                u128_2x2,
                mips_2,
                ResourceState::Common,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                bc3_8x8,
                mips_4,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                u64_2x2,
                mip_1,
                ResourceState::Common,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                bc1_8x8,
                mip_1,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
        ],
    )
    .unwrap();
    // Uncompressed -> compressed (block-aligned mip 0 and tail mip 2).
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(u128_2x2, 0, Offset3::ZERO),
            dst: sub(bc3_8x8, 0, Offset3::ZERO),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(u128_2x2, 1, Offset3::ZERO),
            dst: sub(bc3_8x8, 2, Offset3::ZERO),
            extent: Extent3::texture_2d(1, 1),
        },
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(u64_2x2, 0, Offset3::ZERO),
            dst: sub(bc1_8x8, 0, Offset3::ZERO),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();

    // Reverse direction (compressed -> uncompressed).
    host.barriers(
        list,
        &[
            Barrier::texture(
                u128_2x2,
                mips_2,
                ResourceState::CopySource,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                bc3_8x8,
                mips_4,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                u64_2x2,
                mip_1,
                ResourceState::CopySource,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                bc1_8x8,
                mip_1,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
        ],
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(bc3_8x8, 0, Offset3::ZERO),
            dst: sub(u128_2x2, 0, Offset3::ZERO),
            extent: Extent3::texture_2d(8, 8),
        },
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(bc3_8x8, 2, Offset3::ZERO),
            dst: sub(u128_2x2, 1, Offset3::ZERO),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: sub(bc1_8x8, 0, Offset3::ZERO),
            dst: sub(u64_2x2, 0, Offset3::ZERO),
            extent: Extent3::texture_2d(8, 8),
        },
    )
    .unwrap();
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.destroy_command_list(list);

    // Refusals: mismatched byte widths, OOB destination, unaligned BC offset/extent,
    // and cross-compression texture views.
    let bad_list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(bad_list).unwrap();
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(bc1_8x8, 0, Offset3::ZERO),
                dst: sub(u128_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(8, 8),
            },
        ),
        GpuError::InvalidArgument("copy formats are incompatible"),
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(u128_2x2, 0, Offset3::ZERO),
                dst: sub(bc1_8x8, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        GpuError::InvalidArgument("copy formats are incompatible"),
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(bc3_8x8, 0, Offset3::ZERO),
                dst: sub(u64_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(8, 8),
            },
        ),
        GpuError::InvalidArgument("copy formats are incompatible"),
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(u64_2x2, 0, Offset3::ZERO),
                dst: sub(bc3_8x8, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        GpuError::InvalidArgument("copy formats are incompatible"),
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(u128_2x1, 0, Offset3::ZERO),
                dst: sub(bc3_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 1),
            },
        ),
        GpuError::OutOfRange,
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(u128_2x2, 1, Offset3::ZERO),
                dst: sub(bc3_8x8, 0, Offset3::new(2, 0, 0)),
                extent: Extent3::texture_2d(1, 1),
            },
        ),
        GpuError::InvalidArgument("block-compressed copy offset is not block-aligned"),
    );
    cx.refused_as(
        host.copy_texture(
            bad_list,
            &TextureCopy {
                src: sub(bc3_8x8, 0, Offset3::ZERO),
                dst: sub(u128_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        GpuError::InvalidArgument("block-compressed copy extent is not block-aligned"),
    );
    host.end_command_list(bad_list).unwrap();
    host.destroy_command_list(bad_list);

    cx.refused_as(
        host.create_texture_view(&TextureViewDesc::level_zero(u128_2x2, Format::Bc3Unorm)),
        GpuError::InvalidArgument("view format is incompatible with the texture"),
    );
    cx.refused_as(
        host.create_texture_view(&TextureViewDesc::level_zero(
            bc3_8x8,
            Format::R32G32B32A32Uint,
        )),
        GpuError::InvalidArgument("view format is incompatible with the texture"),
    );

    host.destroy_fence(fence);
    for texture in [bc3_2x2, u128_2x1, bc1_8x8, u64_2x2, bc3_8x8, u128_2x2] {
        host.destroy_texture(texture);
    }
}

/// Indirect draws, indexed indirect draws, and indirect dispatches follow
/// `Features::indirect_draws`: unsupported hosts refuse with `"indirect draws"`,
/// and supporting hosts validate alignment, usage, bounds, and pipeline state.
fn indirect_draws_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let indirect = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                indirect: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let indirect_addr = host.buffer_address(indirect).unwrap();
    let gfx = host.create_command_list(CommandListKind::Graphics).unwrap();
    let cmp = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(gfx).unwrap();
    host.begin_command_list(cmp).unwrap();

    if !host.features().indirect_draws {
        assert_eq!(
            host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr, 1)),
            Err(GpuError::Unsupported("indirect draws"))
        );
        assert_eq!(
            host.draw_indexed_indirect(gfx, IndirectArgs::indexed_draws(indirect_addr, 1)),
            Err(GpuError::Unsupported("indirect draws"))
        );
        assert_eq!(
            host.dispatch_indirect(cmp, indirect_addr),
            Err(GpuError::Unsupported("indirect draws"))
        );
        host.end_command_list(gfx).unwrap();
        host.end_command_list(cmp).unwrap();
        host.destroy_command_list(cmp);
        host.destroy_command_list(gfx);
        host.destroy_buffer(indirect);
        return;
    }

    let upload = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    {
        let mut map = host.map_buffer(upload, 0, 256).unwrap();
        // Offset 0: DrawArgs(vertex_count=3, instance_count=1, first_vertex=0, first_instance=0)
        for (i, w) in [3u32, 1, 0, 0].into_iter().enumerate() {
            map.write((i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        // Offset 32: DrawIndexedArgs(index_count=3, instance_count=1, first_index=0, base_vertex=0, first_instance=0)
        for (i, w) in [3u32, 1, 0, 0, 0].into_iter().enumerate() {
            map.write(32 + (i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        // Offset 64: DispatchArgs(1, 1, 1)
        for (i, w) in [1u32, 1, 1].into_iter().enumerate() {
            map.write(64 + (i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        // Offset 96: draw count = 1
        map.write(96, &1u32.to_le_bytes()).unwrap();
        host.unmap_buffer(map);
    }

    let idx_buf = host
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                index: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let non_indirect = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::VERTEX))
        .unwrap();
    let non_indirect_addr = host.buffer_address(non_indirect).unwrap();

    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "vs",
        &sig_desc,
    );
    let ps = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "ps",
        &sig_desc,
    );
    let cs = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "cs",
        &sig_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let gpipe = host
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: vs.desc(),
            fragment: ps.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let Some(cpipe) =
        cx.supported(host.create_compute_pipeline(&ComputePipelineDesc::new(sig, cs.desc())))
    else {
        host.destroy_root_signature(sig);
        return;
    };
    let rt = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();

    // Initialize indirect + index buffers and dispatch indirect on compute list.
    host.barriers(
        cmp,
        &[
            Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(indirect, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(idx_buf, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    host.copy_buffer(
        cmp,
        &BufferCopy::new(BufferRange::new(upload, 0, 128), indirect, 0),
    )
    .unwrap();
    host.copy_buffer(
        cmp,
        &BufferCopy::new(BufferRange::new(upload, 128, 64), idx_buf, 0),
    )
    .unwrap();
    host.barriers(
        cmp,
        &[
            Barrier::buffer(
                indirect,
                ResourceState::CopyDest,
                ResourceState::IndirectArgument,
            ),
            Barrier::buffer(idx_buf, ResourceState::CopyDest, ResourceState::IndexBuffer),
        ],
    )
    .unwrap();
    host.bind_compute_pipeline(cmp, cpipe).unwrap();
    cx.refused(
        host.dispatch_indirect(cmp, indirect_addr + 2),
        GpuError::InvalidArgument("indirect dispatch address alignment"),
    );
    cx.refused(
        host.dispatch_indirect(cmp, non_indirect_addr),
        GpuError::InvalidArgument("indirect dispatch buffer lacks INDIRECT usage"),
    );
    cx.refused(
        host.dispatch_indirect(cmp, indirect_addr + 252),
        GpuError::OutOfRange,
    );
    host.dispatch_indirect(cmp, indirect_addr + 64).unwrap();
    host.end_command_list(cmp).unwrap();

    // Submit compute setup first so indirect + index buffers are ready for graphics.
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[cmp]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    // Graphics indirect and indexed-indirect draws + refusals.
    host.barriers(
        gfx,
        &[Barrier::texture(
            rt,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    host.begin_render_pass(
        gfx,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [0.0; 4])]),
    )
    .unwrap();
    host.bind_graphics_pipeline(gfx, gpipe).unwrap();
    host.set_viewports(gfx, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(gfx, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();

    cx.refused(
        host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr + 2, 1)),
        GpuError::InvalidArgument("indirect draw address alignment"),
    );
    cx.refused(
        host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr, 1).with_stride(12)),
        GpuError::InvalidArgument("indirect draw stride smaller than record"),
    );
    cx.refused(
        host.draw_indirect(gfx, IndirectArgs::draws(non_indirect_addr, 1)),
        GpuError::InvalidArgument("indirect draw buffer lacks INDIRECT usage"),
    );
    cx.refused(
        host.draw_indexed_indirect(gfx, IndirectArgs::indexed_draws(indirect_addr + 32, 1)),
        GpuError::InvalidArgument("no index buffer bound"),
    );
    host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr, 0))
        .unwrap();
    host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr, 1))
        .unwrap();
    host.set_index_buffer(
        gfx,
        IndexBufferView::whole(idx_buf, 64, IndexFormat::Uint16),
    )
    .unwrap();
    host.draw_indexed_indirect(gfx, IndirectArgs::indexed_draws(indirect_addr + 32, 1))
        .unwrap();
    // Counted draw if supported by the device.
    let counted = host.draw_indirect(
        gfx,
        IndirectArgs::draws(indirect_addr, 1).counted_by(indirect_addr + 96),
    );
    if !cx.refuses_capability(&counted) {
        counted.unwrap();
    }
    host.end_render_pass(gfx).unwrap();
    host.end_command_list(gfx).unwrap();
    host.submit(&SubmitDesc::new(&[gfx]).signalling(fence, 2))
        .unwrap();
    host.wait_fence(fence, 2, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_texture_view(rt_view);
    host.destroy_texture(rt);
    host.destroy_compute_pipeline(cpipe);
    host.destroy_graphics_pipeline(gpipe);
    host.destroy_root_signature(sig);
    host.destroy_buffer(non_indirect);
    host.destroy_buffer(idx_buf);
    host.destroy_buffer(upload);
    host.destroy_command_list(cmp);
    host.destroy_command_list(gfx);
    host.destroy_buffer(indirect);
}

/// Occlusion queries and timestamps follow `Features::queries` and
/// `Features::timestamps`, enforcing heap kind, pass scope, and 8-byte aligned
/// resolve targets.
fn queries_and_timestamps_follow_their_flags(cx: &Cx<'_>) {
    let host = cx.host;
    let features = host.features();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                copy_dest: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let dst_addr = host.buffer_address(dst).unwrap();

    if !features.queries {
        assert_eq!(
            host.create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 2)),
            Err(GpuError::Unsupported("queries"))
        );
        let dummy = QueryHeapId::new(0, 0);
        assert_eq!(
            host.begin_query(list, dummy, 0),
            Err(GpuError::Unsupported("queries"))
        );
        assert_eq!(
            host.end_query(list, dummy, 0),
            Err(GpuError::Unsupported("queries"))
        );
    }
    if !features.timestamps {
        assert_eq!(features.timestamp_frequency, 0);
        assert_eq!(
            host.create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 2)),
            Err(GpuError::Unsupported("timestamps"))
        );
        assert_eq!(
            host.write_timestamp(list, QueryHeapId::new(0, 0), 0),
            Err(GpuError::Unsupported("timestamps"))
        );
    }

    let rt = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();
    host.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::buffer(dst, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();

    let occ = if features.queries {
        cx.refused(
            host.create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 0)),
            GpuError::InvalidArgument("empty query heap"),
        );
        let occ = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 4))
            .unwrap();
        host.reset_queries(list, QueryRange::new(occ, 0, 4))
            .unwrap();
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [0.0; 4])]),
        )
        .unwrap();
        cx.refused(
            host.reset_queries(list, QueryRange::new(occ, 0, 1)),
            GpuError::InvalidArgument("query reset inside a render pass"),
        );
        host.begin_query(list, occ, 0).unwrap();
        cx.refused(
            host.begin_query(list, occ, 1),
            GpuError::InvalidArgument("query is already active"),
        );
        cx.refused(
            host.end_render_pass(list),
            GpuError::InvalidArgument("query is still active inside render pass"),
        );
        host.end_query(list, occ, 0).unwrap();
        host.end_render_pass(list).unwrap();
        cx.refused(
            host.resolve_queries(list, QueryRange::new(occ, 0, 1), dst_addr + 4),
            GpuError::InvalidArgument("query resolve destination alignment"),
        );
        host.resolve_queries(list, QueryRange::new(occ, 0, 1), dst_addr)
            .unwrap();
        // Outside a pass, reset and resolve ranges containing a still-active
        // query are refused, and ending the list with an open query is refused.
        host.begin_query(list, occ, 2).unwrap();
        cx.refused(
            host.reset_queries(list, QueryRange::new(occ, 1, 2)),
            GpuError::InvalidArgument("query reset covers an active query"),
        );
        cx.refused(
            host.resolve_queries(list, QueryRange::new(occ, 1, 2), dst_addr),
            GpuError::InvalidArgument("query resolve covers an active query"),
        );
        cx.refused(
            host.end_command_list(list),
            GpuError::InvalidArgument("query is still active"),
        );
        host.end_query(list, occ, 2).unwrap();
        Some(occ)
    } else {
        None
    };

    let ts = if features.timestamps {
        assert!(features.timestamp_frequency > 0);
        let ts = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 4))
            .unwrap();
        host.reset_queries(list, QueryRange::new(ts, 0, 4)).unwrap();
        host.write_timestamp(list, ts, 0).unwrap();
        host.write_timestamp(list, ts, 1).unwrap();
        host.resolve_queries(list, QueryRange::new(ts, 0, 2), dst_addr + 16)
            .unwrap();
        Some(ts)
    } else {
        None
    };

    host.end_command_list(list).unwrap();
    if occ.is_some() || ts.is_some() {
        let fence = host.create_fence(0).unwrap();
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
            .unwrap();
        host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
        host.destroy_fence(fence);
    }

    if let Some(occ) = occ {
        host.destroy_query_heap(occ);
    }
    if let Some(ts) = ts {
        host.destroy_query_heap(ts);
    }
    host.destroy_texture_view(rt_view);
    host.destroy_texture(rt);
    host.destroy_command_list(list);
    host.destroy_buffer(dst);
}

/// `Features::sampler_mirror_once` (#274, RFC 0009 section 2.3): a flag with
/// no method of its own, gating [`AddressMode::MirrorOnce`] in the two places
/// a sampler description enters a host, a descriptor write and a static
/// sampler.
///
/// With the flag false, every sampler that uses the mode on U, V or W is
/// refused whole with `Unsupported("sampler mirror once")` in both places,
/// stores nothing, and leaves the host usable: the same sampler with a
/// different mode still writes and still creates a signature. With it true
/// the same descriptions are accepted, the other rows still apply around
/// them (a run that leaves the heap is `OutOfRange`), and a host that has the
/// flag false skips the behaviour half by name.
fn sampler_mirror_once_follows_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let plain = SamplerDesc::linear_wrap();
    let mirrored = [
        SamplerDesc {
            address_u: AddressMode::MirrorOnce,
            ..plain
        },
        SamplerDesc {
            address_v: AddressMode::MirrorOnce,
            ..plain
        },
        SamplerDesc {
            address_w: AddressMode::MirrorOnce,
            ..plain
        },
        SamplerDesc {
            address_u: AddressMode::MirrorOnce,
            address_v: AddressMode::MirrorOnce,
            address_w: AddressMode::MirrorOnce,
            ..plain
        },
    ];
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))
        .unwrap();
    let parameters = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let signature_with = |desc: SamplerDesc| {
        host.create_root_signature(&RootSignatureDesc::new(&parameters).with_static_samplers(&[
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc,
            },
        ]))
    };

    if !host.features().sampler_mirror_once {
        println!("conformance:   sampler mirror once not supported: refusal branch only");
        // The mock names the flag exactly; a portable host may name the
        // capability it lacks (a device without the sampler set refuses every
        // sampler), so the portable profile requires only a named
        // `Unsupported`.
        let refusal = GpuError::Unsupported("sampler mirror once");
        for desc in mirrored {
            cx.refused_as(
                host.write_descriptors(heap, 0, &[Descriptor::Sampler(desc)]),
                refusal.clone(),
            );
            // A batch is refused whole, whichever slot carries the sampler.
            cx.refused_as(
                host.write_descriptors(
                    heap,
                    0,
                    &[Descriptor::Sampler(plain), Descriptor::Sampler(desc)],
                ),
                refusal.clone(),
            );
            cx.refused_as(signature_with(desc), refusal.clone());
        }
        // The refusals left the host usable: a sampler without the mode
        // still writes and still creates a signature.
        host.write_descriptors(heap, 0, &[Descriptor::Sampler(plain)])
            .unwrap();
        host.descriptors_written(DescriptorRange::new(heap, 0, 1));
        if let Some(signature) = cx.supported(signature_with(SamplerDesc {
            address_u: AddressMode::Mirror,
            ..plain
        })) {
            host.destroy_root_signature(signature);
        }
        host.destroy_descriptor_heap(heap);
        return;
    }

    // Every axis, alone and together, in a write and in a static sampler.
    for desc in mirrored {
        host.write_descriptors(heap, 0, &[Descriptor::Sampler(desc)])
            .unwrap();
        if let Some(signature) = cx.supported(signature_with(desc)) {
            host.destroy_root_signature(signature);
        }
    }
    // A whole run of them, the plain sampler among them.
    let run = [
        Descriptor::Sampler(mirrored[0]),
        Descriptor::Sampler(plain),
        Descriptor::Sampler(mirrored[1]),
        Descriptor::Sampler(mirrored[3]),
    ];
    host.write_descriptors(heap, 0, &run).unwrap();
    host.descriptors_written(DescriptorRange::new(heap, 0, 4));
    // The other rows still apply: a run that leaves the heap, and a kind
    // mismatch, are refused for their own reasons, not as a mirror-once one.
    assert_eq!(
        host.write_descriptors(heap, 3, &[run[0], run[3]]),
        Err(GpuError::OutOfRange)
    );
    let views = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            1,
        ))
        .unwrap();
    cx.refused_as(
        host.write_descriptors(views, 0, &[run[0]]),
        GpuError::InvalidArgument("descriptor kind mismatch"),
    );
    host.destroy_descriptor_heap(views);
    host.destroy_descriptor_heap(heap);
}

/// Selective depth/stencil clears follow
/// `Features::selective_depth_stencil_clears`.
fn selective_depth_stencil_clears_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let ds_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let ds_view = host
        .create_texture_view(&TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint))
        .unwrap();
    let d_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let d_view = host
        .create_texture_view(&TextureViewDesc::level_zero(d_tex, Format::D32Float))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();

    if !host.features().selective_depth_stencil_clears {
        assert_eq!(
            host.clear_depth_stencil_planes(list, ds_view, Some(1.0), None),
            Err(GpuError::Unsupported("selective depth/stencil clears"))
        );
        assert_eq!(
            host.clear_depth_stencil_planes(list, ds_view, None, Some(0)),
            Err(GpuError::Unsupported("selective depth/stencil clears"))
        );
        assert_eq!(
            host.clear_depth_stencil_planes(list, ds_view, None, None),
            Err(GpuError::Unsupported("selective depth/stencil clears"))
        );
        host.end_command_list(list).unwrap();
        host.destroy_command_list(list);
        host.destroy_texture_view(d_view);
        host.destroy_texture(d_tex);
        host.destroy_texture_view(ds_view);
        host.destroy_texture(ds_tex);
        return;
    }

    host.barriers(
        list,
        &[
            Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
            Barrier::texture(
                d_tex,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
        ],
    )
    .unwrap();
    host.clear_depth_stencil_planes(list, ds_view, Some(0.5), None)
        .unwrap();
    host.clear_depth_stencil_planes(list, ds_view, None, Some(7))
        .unwrap();
    host.clear_depth_stencil_planes(list, ds_view, Some(1.0), Some(0))
        .unwrap();
    host.clear_depth_stencil_planes(list, ds_view, None, None)
        .unwrap();
    host.clear_depth_stencil_planes(list, d_view, Some(0.25), None)
        .unwrap();
    cx.refused(
        host.clear_depth_stencil_planes(list, d_view, None, Some(1)),
        GpuError::InvalidArgument("depth format has no stencil plane"),
    );

    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[]).with_depth(DepthAttachment::clear(ds_view, 1.0)),
    )
    .unwrap();
    cx.refused(
        host.clear_depth_stencil_planes(list, ds_view, Some(0.0), None),
        GpuError::InvalidArgument("clear inside a render pass"),
    );
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_texture_view(d_view);
    host.destroy_texture(d_tex);
    host.destroy_texture_view(ds_view);
    host.destroy_texture(ds_tex);
}

/// Mesh pipelines and mesh draws follow `Features::mesh_shaders` (RFC 0014
/// section 7.1): the two landed entry points and the two RFC 0014 adds,
/// `create_mesh_pipeline_ex` and `draw_mesh_tasks_indirect`, are one group.
///
/// With the flag false, every pipeline shape (with and without a task stage,
/// with and without a pinned subgroup size) and every draw shape (direct and
/// indirect, counted and padded) is refused with `Unsupported("mesh shaders")`
/// on a list that is otherwise valid for the call, and the host stays usable:
/// the pass and the list still end and submit. With it true, the behaviour the
/// trait and RFC 0014 sections 7.3 to 7.5 document for every host holds: a task
/// stage is `Unsupported`, a stage in the wrong slot `InvalidArgument`, a valid
/// pipeline is created through both entry points (a pinned size is created or
/// refused by name) and is drawn directly and from a record, and a misaligned
/// record address is refused. No host sets the flag before RFC 0014's H3, so
/// the second half first runs on a host with the group implemented.
fn mesh_shaders_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let task = cx.shader(
        ShaderStage::Task,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "ts",
        &signature_desc,
    );
    let mesh = cx.shader(
        ShaderStage::Mesh,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "ms",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Spirv(PLACEHOLDER_SPIRV),
        "ps",
        &signature_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    // One description over the case's signature, fragment stage and target.
    fn mesh_pipeline<'a>(
        root_signature: RootSignatureId,
        task: Option<ShaderDesc<'a>>,
        mesh: ShaderDesc<'a>,
        fragment: ShaderDesc<'a>,
        render_targets: &'a [RenderTargetState],
    ) -> MeshPipelineDesc<'a> {
        MeshPipelineDesc {
            root_signature,
            task,
            mesh,
            fragment,
            render_targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        }
    }
    let pipeline = |task, mesh| mesh_pipeline(signature, task, mesh, fragment.desc(), &targets);

    // A list with a render pass open and a record buffer to read: every
    // draw below is otherwise valid for the call.
    let records = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                indirect: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let address = host.buffer_address(records).unwrap();
    let rt = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[Barrier::texture(
            rt,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(view, [0.0; 4])]),
    )
    .unwrap();
    host.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();

    let mut pipelines = Vec::new();
    if !host.features().mesh_shaders {
        println!("conformance:   mesh shaders not supported: refusal branch only");
        let capability = GpuError::Unsupported("mesh shaders");
        for task in [Some(task.desc()), None] {
            let desc = pipeline(task, mesh.desc());
            cx.refused_as(host.create_mesh_pipeline(&desc), capability.clone());
            for size in [None, Some(32), Some(64), Some(0)] {
                let ex = match size {
                    Some(size) => MeshPipelineDescEx::new(desc).with_subgroup_size(size),
                    None => MeshPipelineDescEx::new(desc),
                };
                cx.refused_as(host.create_mesh_pipeline_ex(&ex), capability.clone());
            }
        }
        cx.refused_as(
            host.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1)),
            capability.clone(),
        );
        for args in [
            IndirectArgs::mesh_draws(address, 1),
            IndirectArgs::mesh_draws(address, 4).with_stride(16),
            IndirectArgs::mesh_draws(address, 4).counted_by(address + 64),
        ] {
            cx.refused_as(
                host.draw_mesh_tasks_indirect(list, args),
                capability.clone(),
            );
        }
    } else {
        let desc = pipeline(None, mesh.desc());
        // A task stage is deferred (RFC 0014 section 9).
        cx.refused_as(
            host.create_mesh_pipeline(&pipeline(Some(task.desc()), mesh.desc())),
            GpuError::Unsupported("task shaders"),
        );
        // A stage in the wrong slot is an invalid description.
        let misplaced = pipeline(None, fragment.desc());
        cx.refused_as(
            host.create_mesh_pipeline(&misplaced),
            GpuError::InvalidArgument("mesh pipeline stages"),
        );
        cx.refused_as(
            host.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(misplaced)),
            GpuError::InvalidArgument("mesh pipeline stages"),
        );
        // A valid pipeline through both entry points, drawn directly and from
        // a record; a pinned size is created or refused by name.
        if let Some(created) = cx.supported(host.create_mesh_pipeline(&desc)) {
            host.bind_graphics_pipeline(list, created).unwrap();
            host.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))
                .unwrap();
            if host.features().indirect_draws {
                cx.refused_as(
                    host.draw_mesh_tasks_indirect(list, IndirectArgs::mesh_draws(address + 2, 1)),
                    GpuError::InvalidArgument("indirect draw address alignment"),
                );
            } else {
                cx.refused_as(
                    host.draw_mesh_tasks_indirect(list, IndirectArgs::mesh_draws(address, 1)),
                    GpuError::Unsupported("indirect draws"),
                );
            }
            pipelines.push(created);
        }
        for size in [None, Some(32), Some(64)] {
            let ex = match size {
                Some(size) => MeshPipelineDescEx::new(desc).with_subgroup_size(size),
                None => MeshPipelineDescEx::new(desc),
            };
            if let Some(created) = cx.supported(host.create_mesh_pipeline_ex(&ex)) {
                pipelines.push(created);
            }
        }
        for invalid_size in [0, 3] {
            cx.refused_as(
                host.create_mesh_pipeline_ex(
                    &MeshPipelineDescEx::new(desc).with_fragment_subgroup_size(invalid_size),
                ),
                GpuError::InvalidArgument("subgroup size"),
            );
        }
        for size in [8, 32, 64, 1024] {
            if let Some(created) = cx.supported(host.create_mesh_pipeline_ex(
                &MeshPipelineDescEx::new(desc).with_fragment_subgroup_size(size),
            )) {
                pipelines.push(created);
            }
        }
    }

    // The refusals left the host usable: the pass and the list still end, and
    // the list submits.
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    for created in pipelines {
        host.destroy_graphics_pipeline(created);
    }
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_texture_view(view);
    host.destroy_texture(rt);
    host.destroy_buffer(records);
    host.destroy_root_signature(signature);
}

/// `DepthState::stencil` and `Features::stencil_reference` (RFC 0009 section
/// 2.3): the stencil state is part of pipeline creation on every host, the
/// per-draw reference is a growth method gated by the flag.
///
/// On every host: a stencil state on a pipeline with no stencil plane (no
/// depth attachment, or a depth-only format) is refused as `InvalidArgument`
/// naming the rule; a stencil state with a stencil format is created, with
/// the two faces different and with both masks partial, or refused by a named
/// `Unsupported` where the device lacks the format. With the flag false the
/// reference answers `Unsupported("stencil reference")` and the list stays
/// usable; with it true it is accepted on a graphics list for every value
/// (only the low eight bits matter), outside a render pass, repeatedly.
fn stencil_reference_follows_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipeline = |depth_format: Option<Format>, depth: DepthState| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format,
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let state = StencilState::new(
        StencilFaceState::keep()
            .with_compare(CompareOp::Equal)
            .with_fail(StencilOp::Zero)
            .with_pass(StencilOp::Replace)
            .with_depth_fail(StencilOp::Invert),
    )
    .with_faces(
        StencilFaceState::keep()
            .with_compare(CompareOp::Always)
            .with_pass(StencilOp::IncrementWrap),
        StencilFaceState::keep()
            .with_compare(CompareOp::NotEqual)
            .with_depth_fail(StencilOp::DecrementClamp),
    )
    .with_masks(0x0f, 0xf0);
    let stenciled = DepthState::default().with_stencil(state);

    // No stencil plane, no stencil state.
    for depth_format in [None, Some(Format::D32Float)] {
        let result = pipeline(depth_format, stenciled);
        // A host that refuses the pipeline's shaders or depth format by a
        // named `Unsupported` before it reads the stencil state has nothing
        // to say here.
        if !cx.refuses_capability(&result) {
            cx.refused_as(
                result,
                GpuError::InvalidArgument("stencil state without a stencil format"),
            );
        }
    }
    // With one, and with the test or the whole depth state off.
    let mut created = Vec::new();
    for depth_format in [Format::D32FloatS8Uint, Format::D24UnormS8Uint] {
        for depth in [stenciled, DepthState::disabled().with_stencil(state)] {
            if let Some(id) = cx.supported(pipeline(Some(depth_format), depth)) {
                created.push(id);
            }
        }
    }
    for id in created {
        host.destroy_graphics_pipeline(id);
    }

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    if host.features().stencil_reference {
        for reference in [0, 1, 0x7f, 0xff, 0x1ff, u32::MAX, 0] {
            host.set_stencil_reference(list, reference).unwrap();
        }
    } else {
        println!("conformance:   stencil reference not supported: refusal branch only");
        for reference in [0, 1, u32::MAX] {
            cx.refused(
                host.set_stencil_reference(list, reference),
                GpuError::Unsupported("stencil reference"),
            );
        }
    }
    // Either way the list records on and submits.
    host.end_command_list(list).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_root_signature(signature);
}

/// `DepthState::depth_bounds_test` and `Features::depth_bounds` (RFC 0009
/// section 2.5): the bounds-test enable is part of pipeline creation on
/// every host, the per-draw range is a growth method gated by the flag,
/// like the stencil reference.
///
/// On every host: a bounds test on a pipeline with no depth attachment is
/// refused as `InvalidArgument` naming the rule; one with a depth format
/// (depth-only included) is created, or refused by a named `Unsupported`
/// where the device lacks the feature. With the flag false the range
/// answers `Unsupported("depth bounds")` and the list stays usable; with
/// it true every in-range range is accepted repeatedly on a graphics
/// list, and a range outside `[0, 1]` or inverted is refused as
/// `InvalidArgument` naming the range.
fn depth_bounds_follow_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipeline = |depth_format: Option<Format>, depth: DepthState| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format,
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let bounded = DepthState::default().with_depth_bounds_test(true);

    // No depth attachment, no bounds test.
    let result = pipeline(None, bounded);
    if !cx.refuses_capability(&result) {
        cx.refused_as(
            result,
            GpuError::InvalidArgument("depth bounds without a depth format"),
        );
    }
    // With one, depth-only and combined, and beside a disabled depth test.
    let mut created = Vec::new();
    for depth_format in [Format::D32Float, Format::D32FloatS8Uint, Format::D16Unorm] {
        for depth in [bounded, DepthState::disabled().with_depth_bounds_test(true)] {
            if let Some(id) = cx.supported(pipeline(Some(depth_format), depth)) {
                created.push(id);
            }
        }
    }
    // The same pipeline without the bounds test is created either way.
    if let Some(id) = cx.supported(pipeline(Some(Format::D32Float), DepthState::default())) {
        created.push(id);
    }
    for id in created {
        host.destroy_graphics_pipeline(id);
    }

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    if host.features().depth_bounds {
        for (min_depth, max_depth) in [(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.25, 0.75), (0.5, 0.5)]
        {
            host.set_depth_bounds(list, min_depth, max_depth).unwrap();
        }
        for (min_depth, max_depth) in [(-0.25, 0.5), (0.0, 1.5), (0.75, 0.25)] {
            cx.refused_as(
                host.set_depth_bounds(list, min_depth, max_depth),
                GpuError::InvalidArgument("depth bounds range"),
            );
        }
    } else {
        println!("conformance:   depth bounds not supported: refusal branch only");
        for (min_depth, max_depth) in [(0.0, 1.0), (0.25, 0.75), (0.5, 0.5)] {
            cx.refused(
                host.set_depth_bounds(list, min_depth, max_depth),
                GpuError::Unsupported("depth bounds"),
            );
        }
    }
    // Either way the list records on and submits.
    host.end_command_list(list).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_root_signature(signature);
}

/// `RasterState::conservative_raster` and
/// `Features::conservative_rasterization` (RFC 0009 section 2.3): a flag
/// with no method, gating a pipeline value like the sampler mirror-once
/// flag.
///
/// With the flag false a pipeline that asks for
/// [`ConservativeRaster::Overestimate`] is refused by a named
/// `Unsupported` and nothing is recorded; with it true such a pipeline is
/// created, or refused by a named `Unsupported` where the device lacks
/// the extension the flag reports. The off pipeline is created either
/// way, or refused by a named `Unsupported` for its shaders or formats.
fn conservative_rasterization_follows_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let signature_desc = RootSignatureDesc::new(&[]);
    let signature = host.create_root_signature(&signature_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vertex = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &signature_desc,
    );
    let fragment = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &signature_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipeline = |mode: ConservativeRaster| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: vertex.desc(),
            fragment: fragment.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::default(),
            raster: RasterState::default().with_conservative_raster(mode),
            sample_count: 1,
        })
    };

    // Conservative rasterization on: created where the flag holds, refused
    // by name where it does not.
    let overestimate = pipeline(ConservativeRaster::Overestimate);
    if host.features().conservative_rasterization {
        if let Some(id) = cx.supported(overestimate) {
            host.destroy_graphics_pipeline(id);
        }
    } else {
        println!("conformance:   conservative rasterization not supported: refusal branch only");
        cx.refused(
            overestimate,
            GpuError::Unsupported("conservative rasterization"),
        );
    }
    // Off is every pipeline's behaviour until now: created, whatever the
    // flag, or skipped by a named `Unsupported` for shader or format.
    if let Some(id) = cx.supported(pipeline(ConservativeRaster::Off)) {
        host.destroy_graphics_pipeline(id);
    }

    host.destroy_root_signature(signature);
}

/// `Features::typed_buffer_views` (RFC 0012 section 8): rows 1-2 and untyped
/// row 3 apply on every host, row 4 refuses as `Unsupported("typed buffer view")`
/// when the flag is `false`, and when `true` all 39 buffer-capable formats are
/// accepted in SRV and UAV heaps (including element-aligned 1- and 2-byte
/// formats) while rows 5-9 enforce the exact refusal order.
fn typed_buffer_views_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let buffer = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    let aligned = address.next_multiple_of(16);
    let cbv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ConstantBufferView,
            2,
        ))
        .unwrap();
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            4,
        ))
        .unwrap();

    // Rows 1-3 (untyped alignment for row 3) apply before row 4 on every host.
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::structured(aligned, 64, 16)
            })],
        ),
        GpuError::InvalidArgument("structured buffer view cannot have a format"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(aligned, 65, 16))],
        ),
        GpuError::InvalidArgument("structured buffer view size"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::raw(aligned + 2, 64))],
        ),
        GpuError::InvalidArgument("buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(
                aligned + 2,
                64,
                16,
            ))],
        ),
        GpuError::InvalidArgument("buffer view alignment"),
    );

    if !host.features().typed_buffer_views {
        println!("conformance:   typed buffer views not supported: refusal branch only");
        cx.refused_as(
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32Float),
                    ..BufferView::raw(aligned, 64)
                })],
            ),
            GpuError::Unsupported("typed buffer view"),
        );
        host.destroy_descriptor_heap(uav);
        host.destroy_descriptor_heap(srv);
        host.destroy_descriptor_heap(cbv);
        host.destroy_buffer(buffer);
        return;
    }

    let buffer_formats = [
        Format::R8Unorm,
        Format::R8Snorm,
        Format::R8Uint,
        Format::R8Sint,
        Format::R16Unorm,
        Format::R16Snorm,
        Format::R16Uint,
        Format::R16Sint,
        Format::R16Float,
        Format::R8G8Unorm,
        Format::R8G8Snorm,
        Format::R8G8Uint,
        Format::R8G8Sint,
        Format::R32Uint,
        Format::R32Sint,
        Format::R32Float,
        Format::R16G16Unorm,
        Format::R16G16Snorm,
        Format::R16G16Uint,
        Format::R16G16Sint,
        Format::R16G16Float,
        Format::R11G11B10Float,
        Format::R10G10B10A2Unorm,
        Format::R10G10B10A2Uint,
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8Snorm,
        Format::R8G8B8A8Uint,
        Format::R8G8B8A8Sint,
        Format::R32G32Uint,
        Format::R32G32Sint,
        Format::R32G32Float,
        Format::R16G16B16A16Unorm,
        Format::R16G16B16A16Snorm,
        Format::R16G16B16A16Uint,
        Format::R16G16B16A16Sint,
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Uint,
        Format::R32G32B32A32Sint,
        Format::R32G32B32A32Float,
    ];
    for format in buffer_formats {
        let texel = format.buffer_texel_bytes().unwrap();
        let view = BufferView {
            format: Some(format),
            ..BufferView::raw(aligned, u64::from(texel) * 2)
        };
        let empty = BufferView {
            format: Some(format),
            ..BufferView::raw(aligned, 0)
        };
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(view), Descriptor::Buffer(empty)],
        )
        .unwrap();
        host.write_descriptors(
            uav,
            0,
            &[Descriptor::Buffer(view), Descriptor::Buffer(empty)],
        )
        .unwrap();
    }

    // Element-aligned sub-4-byte typed views succeed in both SRV and UAV heaps.
    let sub4_aligned = [
        Descriptor::Buffer(BufferView {
            format: Some(Format::R8Uint),
            ..BufferView::raw(aligned + 1, 1)
        }),
        Descriptor::Buffer(BufferView {
            format: Some(Format::R16Uint),
            ..BufferView::raw(aligned + 2, 2)
        }),
        Descriptor::Buffer(BufferView {
            format: Some(Format::R8G8Uint),
            ..BufferView::raw(aligned + 2, 2)
        }),
    ];
    host.write_descriptors(srv, 0, &sub4_aligned).unwrap();
    host.write_descriptors(uav, 0, &sub4_aligned).unwrap();

    // Row 5: typed view in a CBV heap (even with a non-buffer format).
    cx.refused_as(
        host.write_descriptors(
            cbv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::Bc1Unorm),
                ..BufferView::raw(aligned, 64)
            })],
        ),
        GpuError::InvalidArgument("typed constant buffer view"),
    );

    // Row 6: the 25 non-buffer formats.
    let refused_formats = [
        Format::R8G8B8A8UnormSrgb,
        Format::B8G8R8A8Unorm,
        Format::B8G8R8A8UnormSrgb,
        Format::A8Unorm,
        Format::R9G9B9E5Ufloat,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
        Format::Bc1Unorm,
        Format::Bc1UnormSrgb,
        Format::Bc2Unorm,
        Format::Bc2UnormSrgb,
        Format::Bc3Unorm,
        Format::Bc3UnormSrgb,
        Format::Bc4Unorm,
        Format::Bc4Snorm,
        Format::Bc5Unorm,
        Format::Bc5Snorm,
        Format::Bc6hUfloat,
        Format::Bc6hSfloat,
        Format::Bc7Unorm,
        Format::Bc7UnormSrgb,
        Format::D16Unorm,
        Format::D24UnormS8Uint,
        Format::D32Float,
        Format::D32FloatS8Uint,
    ];
    for format in refused_formats {
        cx.refused_as(
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(format),
                    ..BufferView::raw(aligned, 64)
                })],
            ),
            GpuError::Unsupported("typed buffer view format"),
        );
    }

    // Row 7: size % texel_bytes != 0 (beats row 8).
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(aligned, 6)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view size"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(aligned + 4, 12)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view size"),
    );

    // Row 8: address % texel_bytes != 0 across 2-, 4-, 8-, and 16-byte texels.
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(aligned + 1, 2)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(aligned + 3, 2)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(aligned + 1, 2)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(aligned + 2, 64)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(aligned + 4, 16)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );
    cx.refused_as(
        host.write_descriptors(
            uav,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32B32A32Float),
                ..BufferView::raw(aligned + 8, 16)
            })],
        ),
        GpuError::InvalidArgument("typed buffer view alignment"),
    );

    // Row 9: size / texel_bytes > u32::MAX (beats 48-bit address), then address >= 2^48.
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(1u64 << 48, (u64::from(u32::MAX) + 1) * 4)
            })],
        ),
        GpuError::Unsupported("buffer view size"),
    );
    cx.refused_as(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(1u64 << 48, 16)
            })],
        ),
        GpuError::Unsupported("buffer address above 48 bits"),
    );

    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(srv);
    host.destroy_descriptor_heap(cbv);
    host.destroy_buffer(buffer);
}

/// `HostGpu::set_blend_factor`, constant [`BlendFactor`] variants, and
/// `Features::blend_factor`.
fn blend_factor_follows_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &sig_desc,
    );
    let const_targets =
        [
            RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
                BlendFactor::ConstantColor,
                BlendFactor::OneMinusConstantColor,
                BlendOp::Add,
                BlendFactor::ConstantAlpha,
                BlendFactor::OneMinusConstantAlpha,
                BlendOp::Add,
            )),
        ];
    let const_pipe = host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: vs.desc(),
        fragment: fs.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &const_targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    });
    let gfx = host.create_command_list(CommandListKind::Graphics).unwrap();
    let cmp = host.create_command_list(CommandListKind::Compute).unwrap();
    let cpy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(gfx).unwrap();
    host.begin_command_list(cmp).unwrap();
    host.begin_command_list(cpy).unwrap();

    if !host.features().blend_factor {
        println!("conformance:   blend factor not supported: refusal branch only");
        cx.refused(const_pipe, GpuError::Unsupported("blend factor"));
        for list in [gfx, cmp, cpy] {
            cx.refused(
                host.set_blend_factor(list, [0.25, 0.5, 0.75, 1.0]),
                GpuError::Unsupported("blend factor"),
            );
        }
    } else {
        if let Some(id) = cx.supported(const_pipe) {
            host.destroy_graphics_pipeline(id);
        }
        let extra_targets =
            [
                RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
                    BlendFactor::DstAlpha,
                    BlendFactor::OneMinusDstAlpha,
                    BlendOp::Add,
                    BlendFactor::SrcAlphaSaturate,
                    BlendFactor::Zero,
                    BlendOp::Add,
                )),
            ];
        if let Some(id) = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: vs.desc(),
            fragment: fs.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &extra_targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })) {
            host.destroy_graphics_pipeline(id);
        }
        host.set_blend_factor(gfx, [0.25, 0.5, 0.75, 1.0]).unwrap();
        host.set_blend_factor(gfx, [1.5, -0.25, 0.0, 2.0]).unwrap();
        for list in [cmp, cpy] {
            cx.refused_as(
                host.set_blend_factor(list, [1.0; 4]),
                GpuError::InvalidArgument("command list kind does not allow this"),
            );
        }
    }

    host.end_command_list(cpy).unwrap();
    host.end_command_list(cmp).unwrap();
    host.end_command_list(gfx).unwrap();
    host.destroy_command_list(cpy);
    host.destroy_command_list(cmp);
    host.destroy_command_list(gfx);
    host.destroy_root_signature(sig);
}

/// Dual-source [`BlendFactor`] variants follow `Features::dual_source_blend`.
fn dual_source_blend_follows_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &sig_desc,
    );
    let targets = [
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
            BlendFactor::One,
            BlendFactor::Src1Color,
            BlendOp::Add,
            BlendFactor::Src1Alpha,
            BlendFactor::OneMinusSrc1Alpha,
            BlendOp::Add,
        )),
    ];
    let res = host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: vs.desc(),
        fragment: fs.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    });
    if !host.features().dual_source_blend {
        println!("conformance:   dual source blend not supported: refusal branch only");
        cx.refused(res, GpuError::Unsupported("dual source blend"));
    } else if let Some(id) = cx.supported(res) {
        host.destroy_graphics_pipeline(id);
    }
    host.destroy_root_signature(sig);
}

/// `HostGpu::dispatch_indirect_ex` follows `Features::indirect_dispatch_multi`
/// and `Features::indirect_dispatch_count`.
fn indirect_dispatch_ex_follows_its_flags(cx: &Cx<'_>) {
    let host = cx.host;
    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let cs = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Dxil(&dxil),
        "cs",
        &sig_desc,
    );
    let Some(cpipe) =
        cx.supported(host.create_compute_pipeline(&ComputePipelineDesc::new(sig, cs.desc())))
    else {
        host.destroy_root_signature(sig);
        return;
    };
    let indirect = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                indirect: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let non_indirect = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
        .unwrap();
    let upload = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    {
        let mut map = host.map_buffer(upload, 0, 256).unwrap();
        let mut bytes = vec![0u8; 256];
        // Two 16-byte strided records (1,1,1) and (0,1,1), and count = 1 at offset 128.
        bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[24..28].copy_from_slice(&1u32.to_le_bytes());
        bytes[128..132].copy_from_slice(&1u32.to_le_bytes());
        map.write(0, &bytes).unwrap();
        host.unmap_buffer(map);
    }
    let addr = host.buffer_address(indirect).unwrap();
    let bad_addr = host.buffer_address(non_indirect).unwrap();

    let cmp = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmp).unwrap();
    host.barriers(
        cmp,
        &[
            Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(indirect, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    host.copy_buffer(
        cmp,
        &BufferCopy::new(BufferRange::new(upload, 0, 256), indirect, 0),
    )
    .unwrap();
    host.barriers(
        cmp,
        &[Barrier::buffer(
            indirect,
            ResourceState::CopyDest,
            ResourceState::IndirectArgument,
        )],
    )
    .unwrap();
    host.bind_compute_pipeline(cmp, cpipe).unwrap();

    if !host.features().indirect_dispatch_multi {
        println!("conformance:   indirect dispatch multi not supported: refusal branch only");
        cx.refused(
            host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr, 2, 16)),
            GpuError::Unsupported("indirect dispatch multi"),
        );
        host.end_command_list(cmp).unwrap();
        host.destroy_command_list(cmp);
        host.destroy_buffer(upload);
        host.destroy_buffer(non_indirect);
        host.destroy_buffer(indirect);
        host.destroy_compute_pipeline(cpipe);
        host.destroy_root_signature(sig);
        return;
    }

    cx.refused_as(
        host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr + 2, 1, 12)),
        GpuError::InvalidArgument("indirect dispatch address alignment"),
    );
    cx.refused_as(
        host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr, 1, 8)),
        GpuError::InvalidArgument("indirect dispatch stride smaller than record"),
    );
    cx.refused_as(
        host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr, 1, 14)),
        GpuError::InvalidArgument("indirect dispatch stride alignment"),
    );
    cx.refused_as(
        host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(bad_addr, 1, 12)),
        GpuError::InvalidArgument("indirect dispatch buffer lacks INDIRECT usage"),
    );
    cx.refused_as(
        host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr + 252, 1, 12)),
        GpuError::OutOfRange,
    );
    host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr, 0, 12))
        .unwrap();
    host.dispatch_indirect_ex(cmp, IndirectArgs::dispatches(addr, 2, 16))
        .unwrap();

    let counted = IndirectArgs::dispatches(addr, 2, 16).counted_by(addr + 128);
    if !host.features().indirect_dispatch_count {
        cx.refused(
            host.dispatch_indirect_ex(cmp, counted),
            GpuError::Unsupported("indirect dispatch count"),
        );
    } else {
        cx.refused_as(
            host.dispatch_indirect_ex(
                cmp,
                IndirectArgs::dispatches(addr, 1, 12).counted_by(addr + 2),
            ),
            GpuError::InvalidArgument("indirect count address alignment"),
        );
        cx.refused_as(
            host.dispatch_indirect_ex(
                cmp,
                IndirectArgs::dispatches(addr, 1, 12).counted_by(bad_addr),
            ),
            GpuError::InvalidArgument("indirect count buffer lacks INDIRECT usage"),
        );
        let short_indirect = host
            .create_buffer(&BufferDesc::new(
                6,
                BufferUsage {
                    indirect: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        let short_addr = host.buffer_address(short_indirect).unwrap();
        cx.refused_as(
            host.dispatch_indirect_ex(
                cmp,
                IndirectArgs::dispatches(addr, 1, 12).counted_by(short_addr + 4),
            ),
            GpuError::OutOfRange,
        );
        host.destroy_buffer(short_indirect);
        host.dispatch_indirect_ex(cmp, counted).unwrap();
    }

    host.end_command_list(cmp).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[cmp]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_command_list(cmp);
    host.destroy_buffer(upload);
    host.destroy_buffer(non_indirect);
    host.destroy_buffer(indirect);
    host.destroy_compute_pipeline(cpipe);
    host.destroy_root_signature(sig);
}

/// Read-only depth attachment validation rules shared by `MockHost` and
/// `VkHost`.
fn read_only_depth_attachment_rules(cx: &Cx<'_>) {
    let host = cx.host;
    let rt = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();
    let depth_usage = TextureUsage {
        depth_stencil: true,
        ..TextureUsage::NONE
    };
    let d_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            depth_usage,
        ))
        .unwrap();
    let d_view = host
        .create_texture_view(&TextureViewDesc::level_zero(d_tex, Format::D32Float))
        .unwrap();
    let ds_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            depth_usage,
        ))
        .unwrap();
    let ds_view = host
        .create_texture_view(&TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint))
        .unwrap();

    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &sig_desc,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let make_pipe = |depth: DepthState| {
        cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: vs.desc(),
            fragment: fs.desc(),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32FloatS8Uint),
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        }))
    };
    let pipe_depth_write = make_pipe(DepthState::default());
    let pipe_stencil_write = make_pipe(
        DepthState {
            write: false,
            ..DepthState::default()
        }
        .with_stencil(StencilState::new(
            StencilFaceState::keep().with_pass(StencilOp::Replace),
        )),
    );
    let pipe_stencil_read = make_pipe(
        DepthState {
            write: false,
            ..DepthState::default()
        }
        .with_stencil(StencilState::new(
            StencilFaceState::keep().with_compare(CompareOp::Equal),
        )),
    );
    let pipe_depth_read = make_pipe(DepthState {
        write: false,
        ..DepthState::default()
    });

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                d_tex,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
            Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
        ],
    )
    .unwrap();
    host.clear_depth_stencil(list, d_view, 1.0, 0).unwrap();
    host.clear_depth_stencil(list, ds_view, 1.0, 0).unwrap();
    host.barriers(
        list,
        &[
            Barrier::texture(
                d_tex,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::DepthStencilWrite,
                ResourceState::DepthStencilRead,
            ),
            Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                ResourceState::DepthStencilWrite,
                ResourceState::DepthStencilRead,
            ),
        ],
    )
    .unwrap();

    // Clears on read-only depth attachments are refused.
    cx.refused_as(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).with_depth(DepthAttachment {
                depth_load: LoadOp::Clear,
                ..DepthAttachment::read_only(d_view)
            }),
        ),
        GpuError::InvalidArgument("read-only depth attachment cannot clear"),
    );
    cx.refused_as(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).with_depth(DepthAttachment {
                stencil_load: LoadOp::Clear,
                ..DepthAttachment::read_only(ds_view)
            }),
        ),
        GpuError::InvalidArgument("read-only depth attachment cannot clear"),
    );

    // Open a read-only depth/stencil pass and verify in-pass clear & write refusals.
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [0.0; 4])])
            .with_depth(DepthAttachment::read_only(ds_view)),
    )
    .unwrap();
    host.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();

    cx.refused_as(
        host.clear_depth_stencil(list, ds_view, 0.5, 0),
        GpuError::InvalidArgument("depth clear in a read-only depth pass"),
    );
    if let Some(pipe_depth_write) = pipe_depth_write {
        host.bind_graphics_pipeline(list, pipe_depth_write).unwrap();
        cx.refused_as(
            host.draw(list, DrawArgs::new(3)),
            GpuError::InvalidArgument("depth write in a read-only depth pass"),
        );
    }
    if let Some(pipe_stencil_write) = pipe_stencil_write {
        host.bind_graphics_pipeline(list, pipe_stencil_write)
            .unwrap();
        cx.refused_as(
            host.draw(list, DrawArgs::new(3)),
            GpuError::InvalidArgument("stencil write in a read-only depth pass"),
        );
    }
    if let Some(pipe_stencil_read) = pipe_stencil_read {
        host.bind_graphics_pipeline(list, pipe_stencil_read)
            .unwrap();
        host.draw(list, DrawArgs::new(3)).unwrap();
    }
    if let Some(pipe_depth_read) = pipe_depth_read {
        host.bind_graphics_pipeline(list, pipe_depth_read).unwrap();
        host.draw(list, DrawArgs::new(3)).unwrap();
    }

    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_command_list(list);
    for pipe in [
        pipe_depth_read,
        pipe_stencil_read,
        pipe_stencil_write,
        pipe_depth_write,
    ]
    .into_iter()
    .flatten()
    {
        host.destroy_graphics_pipeline(pipe);
    }
    host.destroy_root_signature(sig);
    host.destroy_texture_view(ds_view);
    host.destroy_texture(ds_tex);
    host.destroy_texture_view(d_view);
    host.destroy_texture(d_tex);
    host.destroy_texture_view(rt_view);
    host.destroy_texture(rt);
}

/// Placed resources and aliased heaps follow `Features::placed_resources` (RFC 0021).
fn placed_resources_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let buf_desc = BufferDesc::new(256, BufferUsage::STAGING);
    let tex_desc =
        TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET);
    let heap_desc = crate::resource::MemoryHeapDesc::new(64 * 1024, MemoryClass::Device);

    if !host.features().placed_resources {
        println!("conformance:   placed resources not supported: refusal branch only");
        cx.refused(
            host.buffer_memory_requirements(&buf_desc),
            GpuError::Unsupported("placed resources"),
        );
        cx.refused(
            host.texture_memory_requirements(&tex_desc),
            GpuError::Unsupported("placed resources"),
        );
        cx.refused(
            host.create_heap(&heap_desc),
            GpuError::Unsupported("placed resources"),
        );
        let stale = crate::handle::HeapId::new(0, 0);
        host.destroy_heap(stale);
        cx.refused(
            host.create_placed_buffer(stale, 0, &buf_desc),
            GpuError::Unsupported("placed resources"),
        );
        cx.refused(
            host.create_placed_texture(stale, 0, &tex_desc),
            GpuError::Unsupported("placed resources"),
        );
        return;
    }

    let buf_req = host.buffer_memory_requirements(&buf_desc).unwrap();
    assert!(buf_req.size >= buf_desc.size);
    assert!(buf_req.alignment.is_power_of_two());

    let tex_req = host.texture_memory_requirements(&tex_desc).unwrap();
    assert!(tex_req.size > 0);
    assert!(tex_req.alignment.is_power_of_two());

    cx.refused_as(
        host.create_heap(&crate::resource::MemoryHeapDesc::new(
            0,
            MemoryClass::Device,
        )),
        GpuError::InvalidArgument("heap size must be non-zero"),
    );
    cx.refused_as(
        host.create_heap(&heap_desc.with_alignment(0)),
        GpuError::InvalidArgument("heap alignment must be a non-zero power of two"),
    );
    cx.refused_as(
        host.create_heap(&heap_desc.with_alignment(3)),
        GpuError::InvalidArgument("heap alignment must be a non-zero power of two"),
    );

    let heap_size = buf_req.size.max(tex_req.size).max(64 * 1024);
    let heap_align = buf_req.alignment.max(tex_req.alignment);
    let heap = host
        .create_heap(
            &crate::resource::MemoryHeapDesc::new(heap_size, MemoryClass::Device)
                .with_alignment(heap_align),
        )
        .unwrap();

    // Memory class mismatch.
    cx.refused_as(
        host.create_placed_buffer(heap, 0, &buf_desc.in_memory(MemoryClass::Upload)),
        GpuError::InvalidArgument("placed buffer memory class mismatch"),
    );
    // Out-of-range offset.
    cx.refused_as(
        host.create_placed_buffer(heap, heap_size, &buf_desc),
        GpuError::OutOfRange,
    );
    // Unaligned offset (when alignment > 1).
    if buf_req.alignment > 1 {
        cx.refused_as(
            host.create_placed_buffer(heap, 1, &buf_desc),
            GpuError::InvalidArgument("placed buffer offset is not aligned"),
        );
    }

    let placed_buf = host.create_placed_buffer(heap, 0, &buf_desc).unwrap();
    let placed_tex = host.create_placed_texture(heap, 0, &tex_desc).unwrap();

    // Destroying the heap before its placed resources keeps the backing memory alive.
    host.destroy_heap(heap);
    cx.refused_as(
        host.create_placed_buffer(heap, 0, &buf_desc),
        GpuError::InvalidHandle,
    );

    host.destroy_texture(placed_tex);
    host.destroy_buffer(placed_buf);
}

/// `resolve_texture`, `fill_buffer`, and `clear_color_texture` follow
/// `Features::transfer_clears_and_resolve` (RFC 0025).
fn transfer_clears_and_resolve_follow_their_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let buf = host
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let tex_usage = TextureUsage {
        copy_source: true,
        copy_dest: true,
        render_target: true,
        ..TextureUsage::NONE
    };
    let color_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            tex_usage,
        ))
        .unwrap();
    let graphics = host.create_command_list(CommandListKind::Graphics).unwrap();
    let compute = host.create_command_list(CommandListKind::Compute).unwrap();
    let copy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(graphics).unwrap();
    host.begin_command_list(compute).unwrap();
    host.begin_command_list(copy).unwrap();

    let color_range = SubresourceRange::single(TextureAspect::Color);
    let resolve_src = TextureSubresource::whole(color_tex, TextureAspect::Color);
    let resolve_dst = TextureSubresource::whole(color_tex, TextureAspect::Color);
    let dummy_resolve = TextureResolve::new(resolve_src, resolve_dst, Extent3::texture_2d(4, 4));
    let valid_fill = BufferFill::new(buf, 16, 32, 0xDEAD_BEEF);
    let valid_clear = ClearColor::Float([0.0, 0.5, 1.0, 1.0]);

    if !host.features().transfer_clears_and_resolve {
        println!("conformance:   transfer clears and resolve not supported: refusal branch only");
        for list in [graphics, compute, copy] {
            cx.refused(
                host.resolve_texture(list, &dummy_resolve),
                GpuError::Unsupported("transfer clears and resolve"),
            );
            cx.refused(
                host.fill_buffer(list, &valid_fill),
                GpuError::Unsupported("transfer clears and resolve"),
            );
            cx.refused(
                host.clear_color_texture(list, color_tex, color_range, valid_clear),
                GpuError::Unsupported("transfer clears and resolve"),
            );
        }
        // Refused calls leave every list recording.
        host.end_command_list(graphics).unwrap();
        host.end_command_list(compute).unwrap();
        host.end_command_list(copy).unwrap();
        host.destroy_command_list(copy);
        host.destroy_command_list(compute);
        host.destroy_command_list(graphics);
        host.destroy_texture(color_tex);
        host.destroy_buffer(buf);
        return;
    }

    let srgb_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8UnormSrgb,
            tex_usage,
        ))
        .unwrap();
    let depth_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                copy_dest: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let msaa_tex = host
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, tex_usage)
        })
        .ok();
    let uint_tex = host
        .create_texture(&TextureDesc::texture_2d(4, 4, Format::R32Uint, tex_usage))
        .ok();
    let sint_tex = host
        .create_texture(&TextureDesc::texture_2d(4, 4, Format::R32Sint, tex_usage))
        .ok();

    // Key validation refusals (leave lists recording).
    cx.refused_as(
        host.fill_buffer(graphics, &BufferFill::new(buf, 2, 16, 1)),
        GpuError::InvalidArgument("fill offset must be 4-byte aligned"),
    );
    cx.refused_as(
        host.fill_buffer(graphics, &BufferFill::new(buf, 0, 0, 1)),
        GpuError::InvalidArgument("fill size must be non-zero and 4-byte aligned"),
    );
    cx.refused_as(
        host.fill_buffer(graphics, &BufferFill::new(buf, 0, 6, 1)),
        GpuError::InvalidArgument("fill size must be non-zero and 4-byte aligned"),
    );
    cx.refused_as(
        host.fill_buffer(graphics, &BufferFill::new(buf, 48, 32, 1)),
        GpuError::OutOfRange,
    );
    cx.refused_as(
        host.clear_color_texture(copy, color_tex, color_range, valid_clear),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    cx.refused_as(
        host.clear_color_texture(
            graphics,
            color_tex,
            SubresourceRange::single(TextureAspect::Depth),
            valid_clear,
        ),
        GpuError::InvalidArgument("clear color texture requires color aspect"),
    );
    cx.refused_as(
        host.clear_color_texture(
            graphics,
            depth_tex,
            SubresourceRange::single(TextureAspect::Depth),
            valid_clear,
        ),
        GpuError::InvalidArgument("clear color texture requires uncompressed color format"),
    );
    cx.refused_as(
        host.clear_color_texture(graphics, color_tex, color_range, ClearColor::Uint([1; 4])),
        GpuError::InvalidArgument("clear color type does not match texture format"),
    );
    if let Some(u) = uint_tex {
        cx.refused_as(
            host.clear_color_texture(graphics, u, color_range, valid_clear),
            GpuError::InvalidArgument("clear color type does not match texture format"),
        );
    }
    if let Some(s) = sint_tex {
        cx.refused_as(
            host.clear_color_texture(graphics, s, color_range, ClearColor::Uint([1; 4])),
            GpuError::InvalidArgument("clear color type does not match texture format"),
        );
    }
    cx.refused_as(
        host.resolve_texture(copy, &dummy_resolve),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    cx.refused_as(
        host.resolve_texture(compute, &dummy_resolve),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    cx.refused_as(
        host.resolve_texture(
            graphics,
            &TextureResolve::new(
                TextureSubresource::whole(color_tex, TextureAspect::Depth),
                resolve_dst,
                Extent3::texture_2d(4, 4),
            ),
        ),
        GpuError::InvalidArgument("resolve requires color aspect"),
    );
    cx.refused_as(
        host.resolve_texture(
            graphics,
            &TextureResolve::new(
                TextureSubresource::whole(color_tex, TextureAspect::Color),
                TextureSubresource::whole(srgb_tex, TextureAspect::Color),
                Extent3::texture_2d(4, 4),
            ),
        ),
        GpuError::InvalidArgument("resolve source must be multisampled"),
    );
    if let Some(msaa) = msaa_tex {
        let msaa_src = TextureSubresource::whole(msaa, TextureAspect::Color);
        cx.refused_as(
            host.resolve_texture(
                graphics,
                &TextureResolve::new(msaa_src, msaa_src, Extent3::texture_2d(4, 4)),
            ),
            GpuError::InvalidArgument("resolve destination must be single-sampled"),
        );
        cx.refused_as(
            host.resolve_texture(
                graphics,
                &TextureResolve::new(
                    msaa_src,
                    TextureSubresource::whole(srgb_tex, TextureAspect::Color),
                    Extent3::texture_2d(4, 4),
                ),
            ),
            GpuError::InvalidArgument("resolve formats must match"),
        );
    }

    // Valid recordings.
    host.barriers(
        graphics,
        &[
            Barrier::buffer(buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::texture(
                color_tex,
                color_range,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
        ],
    )
    .unwrap();
    host.fill_buffer(graphics, &valid_fill).unwrap();
    host.clear_color_texture(graphics, color_tex, color_range, valid_clear)
        .unwrap();
    if let Some(u) = uint_tex {
        host.barriers(
            graphics,
            &[Barrier::texture(
                u,
                color_range,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )
        .unwrap();
        host.clear_color_texture(graphics, u, color_range, ClearColor::Uint([16_777_217; 4]))
            .unwrap();
    }
    if let Some(s) = sint_tex {
        host.barriers(
            graphics,
            &[Barrier::texture(
                s,
                color_range,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )
        .unwrap();
        host.clear_color_texture(graphics, s, color_range, ClearColor::Int([-16_777_217; 4]))
            .unwrap();
    }
    if let Some(msaa) = msaa_tex {
        host.barriers(
            graphics,
            &[Barrier::texture(
                msaa,
                color_range,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )
        .unwrap();
        host.clear_color_texture(graphics, msaa, color_range, valid_clear)
            .unwrap();
        host.barriers(
            graphics,
            &[Barrier::texture(
                msaa,
                color_range,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        )
        .unwrap();
        host.resolve_texture(
            graphics,
            &TextureResolve::new(
                TextureSubresource::whole(msaa, TextureAspect::Color),
                TextureSubresource::whole(color_tex, TextureAspect::Color),
                Extent3::texture_2d(4, 4),
            ),
        )
        .unwrap();
    }

    // Open render pass refuses all three.
    let color_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            color_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    host.barriers(
        graphics,
        &[Barrier::texture(
            color_tex,
            color_range,
            ResourceState::CopyDest,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    host.begin_render_pass(
        graphics,
        &RenderPassDesc::color(&[ColorAttachment::load(color_view)]),
    )
    .unwrap();
    cx.refused_as(
        host.fill_buffer(graphics, &valid_fill),
        GpuError::InvalidArgument("transfer inside a render pass"),
    );
    cx.refused_as(
        host.clear_color_texture(graphics, color_tex, color_range, valid_clear),
        GpuError::InvalidArgument("transfer inside a render pass"),
    );
    cx.refused_as(
        host.resolve_texture(graphics, &dummy_resolve),
        GpuError::InvalidArgument("transfer inside a render pass"),
    );
    host.end_render_pass(graphics).unwrap();

    // `fill_buffer` is also allowed on `Copy`.
    host.fill_buffer(copy, &valid_fill).unwrap();

    host.end_command_list(graphics).unwrap();
    host.end_command_list(compute).unwrap();
    host.end_command_list(copy).unwrap();

    host.destroy_texture_view(color_view);
    if let Some(s) = sint_tex {
        host.destroy_texture(s);
    }
    if let Some(u) = uint_tex {
        host.destroy_texture(u);
    }
    if let Some(msaa) = msaa_tex {
        host.destroy_texture(msaa);
    }
    host.destroy_texture(depth_tex);
    host.destroy_texture(srgb_tex);
    host.destroy_command_list(copy);
    host.destroy_command_list(compute);
    host.destroy_command_list(graphics);
    host.destroy_texture(color_tex);
    host.destroy_buffer(buf);
}

/// Attachment-less graphics pipelines and render passes (#163): a pipeline
/// with no colour or depth attachments is accepted, an attachment-less render
/// pass requires a non-empty explicit render area and defaults to 1 sample,
/// and mismatched sample counts or attachments are refused at draw time.
fn attachmentless_pipelines_and_passes_require_an_explicit_area(cx: &Cx<'_>) {
    let host = cx.host;
    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &sig_desc,
    );
    let base = GraphicsPipelineDesc {
        root_signature: sig,
        vertex: vs.desc(),
        fragment: fs.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    // Sample count validation still runs first even without attachments.
    cx.refused(
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            sample_count: 3,
            ..base
        }),
        GpuError::InvalidArgument("unsupported sample count"),
    );

    let pipe1 = cx.supported(host.create_graphics_pipeline(&base));
    let pipe4 = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        sample_count: 4,
        ..base
    }));
    let color_targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipe_color = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        render_targets: &color_targets,
        ..base
    }));

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();

    // No attachments without an explicit area stays refused.
    cx.refused_as(
        host.begin_render_pass(list, &RenderPassDesc::color(&[])),
        GpuError::InvalidArgument("render pass has no attachments"),
    );
    // Zero-width or zero-height explicit areas stay refused.
    cx.refused_as(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 0, 64)),
        ),
        GpuError::InvalidArgument("empty render area"),
    );
    cx.refused_as(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 64, 0)),
        ),
        GpuError::InvalidArgument("empty render area"),
    );

    // An explicit non-empty render area starts a 1-sample attachment-less pass.
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 64, 64)),
    )
    .unwrap();
    host.set_viewports(list, &[Viewport::new(0.0, 0.0, 64.0, 64.0)])
        .unwrap();
    host.set_scissors(list, &[ScissorRect::new(0, 0, 64, 64)])
        .unwrap();

    if let Some(pipe4) = pipe4 {
        host.bind_graphics_pipeline(list, pipe4).unwrap();
        cx.refused_as(
            host.draw(list, DrawArgs::new(3)),
            GpuError::InvalidArgument("draw sample count does not match the pass"),
        );
    }
    if let Some(pipe_color) = pipe_color {
        host.bind_graphics_pipeline(list, pipe_color).unwrap();
        cx.refused_as(
            host.draw(list, DrawArgs::new(3)),
            GpuError::InvalidArgument("draw attachments do not match the pipeline"),
        );
    }
    if let Some(pipe1) = pipe1 {
        host.bind_graphics_pipeline(list, pipe1).unwrap();
        host.draw(list, DrawArgs::new(3)).unwrap();
    }

    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_command_list(list);
    if let Some(pipe_color) = pipe_color {
        host.destroy_graphics_pipeline(pipe_color);
    }
    if let Some(pipe4) = pipe4 {
        host.destroy_graphics_pipeline(pipe4);
    }
    if let Some(pipe1) = pipe1 {
        host.destroy_graphics_pipeline(pipe1);
    }
    host.destroy_root_signature(sig);
}

fn direct_command_list_interleaves_graphics_and_compute(cx: &Cx<'_>) {
    let host = cx.host;
    let gfx_params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let cmp_params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let gfx_sig_desc = RootSignatureDesc::new(&gfx_params);
    let cmp_sig_desc = RootSignatureDesc::new(&cmp_params);
    let gfx_sig = host.create_root_signature(&gfx_sig_desc).unwrap();
    let cmp_sig = host.create_root_signature(&cmp_sig_desc).unwrap();
    let words = [0x0723_0203u32, 0x0001_0000];
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Spirv(&words),
        "vs",
        &gfx_sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Spirv(&words),
        "fs",
        &gfx_sig_desc,
    );
    let cs = cx.shader(
        ShaderStage::Compute,
        ShaderCode::Spirv(&words),
        "cs",
        &cmp_sig_desc,
    );
    let gfx_pipe = cx.supported(host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: gfx_sig,
        vertex: vs.desc(),
        fragment: fs.desc(),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }));
    let cmp_pipe =
        cx.supported(host.create_compute_pipeline(&ComputePipelineDesc::new(cmp_sig, cs.desc())));

    let target = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .unwrap();

    // Preserved WRONG_KIND refusals on specialized lists.
    let gfx_list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(gfx_list).unwrap();
    cx.refused_as(
        host.dispatch(gfx_list, DispatchArgs::new(1, 1, 1)),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    host.end_command_list(gfx_list).unwrap();
    host.destroy_command_list(gfx_list);

    let cmp_list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmp_list).unwrap();
    cx.refused_as(
        host.draw(cmp_list, DrawArgs::new(3)),
        GpuError::InvalidArgument("command list kind does not allow this"),
    );
    host.end_command_list(cmp_list).unwrap();
    host.destroy_command_list(cmp_list);

    let list = host.create_command_list(CommandListKind::Direct).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[Barrier::texture(
            target,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();

    // Dispatch inside an open render pass is rejected even on Direct.
    host.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(view, [0.0; 4])]),
    )
    .unwrap();
    host.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();
    cx.refused_as(
        host.dispatch(list, DispatchArgs::new(1, 1, 1)),
        GpuError::InvalidArgument("dispatch inside a render pass"),
    );
    host.end_render_pass(list).unwrap();

    if let (Some(gfx_pipe), Some(cmp_pipe)) = (gfx_pipe, cmp_pipe) {
        // Bind graphics only -> draw succeeds, dispatch rejected.
        host.bind_graphics_pipeline(list, gfx_pipe).unwrap();
        host.set_root_constants(list, crate::command::RootConstants::new(0, &[0x11, 0x22]))
            .unwrap();
        cx.refused_as(
            host.dispatch(list, DispatchArgs::new(1, 1, 1)),
            GpuError::InvalidArgument("dispatch needs a bound pipeline"),
        );

        // Bind compute -> active root switches to compute (1 dword max).
        host.bind_compute_pipeline(list, cmp_pipe).unwrap();
        cx.refused_as(
            host.set_root_constants(list, crate::command::RootConstants::new(0, &[1, 2])),
            GpuError::InvalidArgument("root constants exceed the signature"),
        );
        host.set_root_constants(list, crate::command::RootConstants::new(0, &[0x33]))
            .unwrap();
        host.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();

        // Graphics draw works without rebinding or re-setting graphics root args.
        host.begin_render_pass(list, &RenderPassDesc::color(&[ColorAttachment::load(view)]))
            .unwrap();
        host.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
            .unwrap();
        host.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
            .unwrap();
        cx.refused_as(
            host.dispatch(list, DispatchArgs::new(1, 1, 1)),
            GpuError::InvalidArgument("dispatch inside a render pass"),
        );
        host.draw(list, DrawArgs::new(3)).unwrap();
        host.end_render_pass(list).unwrap();

        // Compute dispatch works again without rebinding or re-setting compute root args.
        host.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    }
    host.end_command_list(list).unwrap();

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
    if let Some(cmp_pipe) = cmp_pipe {
        host.destroy_compute_pipeline(cmp_pipe);
    }
    if let Some(gfx_pipe) = gfx_pipe {
        host.destroy_graphics_pipeline(gfx_pipe);
    }
    host.destroy_root_signature(cmp_sig);
    host.destroy_root_signature(gfx_sig);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::fixture::{
        FixtureShader, Fixtures, MinimalSpirv, PLACEHOLDER_SURFACE, SPIRV_COMPUTE,
        SPIRV_ENTRY_POINT, ShaderRequest,
    };
    use super::{CASES, Cx, Fresh, PLACEHOLDER_SPIRV, Profile, Scope};
    use crate::mock::MockHost;
    use crate::pipeline::{RootSignatureDesc, ShaderCode, ShaderDesc, ShaderFormat, ShaderStage};
    use crate::swapchain::SurfaceTarget;
    use crate::{GpuError, GpuResult, HostGpu};

    /// Run `check` with a one-host context in `profile` and the placeholders.
    fn with_cx(profile: Profile, check: impl FnOnce(&Cx<'_>)) {
        with_fixtures(profile, &Fixtures::placeholders(), check);
    }

    /// Run `check` with a one-host context in `profile` and `fixtures`.
    fn with_fixtures(profile: Profile, fixtures: &Fixtures<'_>, check: impl FnOnce(&Cx<'_>)) {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let make = || -> Fresh { unreachable!("these checks need one host") };
        check(&Cx {
            host: &*host,
            shared: &host,
            counters: None,
            make: &make,
            profile,
            fixtures,
        });
    }

    #[test]
    fn only_the_portable_profile_accepts_a_named_unsupported() {
        let refused = || -> GpuResult<u32> { Err(GpuError::Unsupported("shader format")) };
        with_cx(Profile::Portable, |cx| {
            assert!(cx.refuses_capability(&refused()));
            assert_eq!(cx.supported(refused()), None);
            // Any other error is a failure, never a skip.
            assert!(!cx.refuses_capability(&Err::<u32, _>(GpuError::InvalidArgument("x"))));
            assert_eq!(cx.supported(Ok(7)), Some(7));
        });
        with_cx(Profile::MockExact, |cx| {
            assert!(!cx.refuses_capability(&refused()));
            assert_eq!(cx.supported(Ok(7)), Some(7));
        });
    }

    #[test]
    fn a_refusal_is_exact_for_the_mock_and_documented_only_when_portable() {
        let reworded = || -> GpuResult<u32> { Err(GpuError::InvalidArgument("another wording")) };
        with_cx(Profile::MockExact, |cx| {
            cx.refused(reworded(), GpuError::InvalidArgument("another wording"));
            cx.refused_as(reworded(), GpuError::InvalidArgument("another wording"));
        });
        with_cx(Profile::Portable, |cx| {
            // A documented category: any wording, the same category.
            cx.refused_as(reworded(), GpuError::InvalidArgument("the mock's wording"));
            cx.refused_as(Err::<u32, _>(GpuError::OutOfRange), GpuError::OutOfRange);
            // An undocumented category: any named refusal.
            cx.refused(reworded(), GpuError::OutOfRange);
            cx.refused(
                Err::<u32, _>(GpuError::Unsupported("a capability")),
                GpuError::InvalidArgument("a rule"),
            );
        });
    }

    #[test]
    #[should_panic(expected = "the mock's wording")]
    fn the_exact_profile_checks_the_wording() {
        with_cx(Profile::MockExact, |cx| {
            cx.refused(
                Err::<u32, _>(GpuError::InvalidArgument("another wording")),
                GpuError::InvalidArgument("the mock's wording"),
            );
        });
    }

    #[test]
    #[should_panic(expected = "the mock's wording")]
    fn the_exact_profile_checks_the_wording_of_a_documented_category() {
        with_cx(Profile::MockExact, |cx| {
            cx.refused_as(
                Err::<u32, _>(GpuError::InvalidArgument("another wording")),
                GpuError::InvalidArgument("the mock's wording"),
            );
        });
    }

    #[test]
    #[should_panic(expected = "expected the documented category of")]
    fn the_portable_profile_checks_a_documented_category() {
        with_cx(Profile::Portable, |cx| {
            cx.refused_as(
                Err::<u32, _>(GpuError::Unsupported("a capability")),
                GpuError::InvalidArgument("a rule"),
            );
        });
    }

    #[test]
    #[should_panic(expected = "a refusal must name its rule")]
    fn the_portable_profile_requires_a_reason() {
        with_cx(Profile::Portable, |cx| {
            cx.refused(
                Err::<u32, _>(GpuError::InvalidArgument("")),
                GpuError::InvalidArgument("a rule"),
            );
        });
    }

    #[test]
    #[should_panic(expected = "expected a refusal")]
    fn the_portable_profile_requires_a_refusal() {
        with_cx(Profile::Portable, |cx| {
            cx.refused(Ok(1u32), GpuError::InvalidArgument("a rule"));
        });
    }

    #[test]
    #[should_panic(expected = "Unsupported(\"shader format\")")]
    fn the_exact_profile_fails_on_an_unsupported_refusal() {
        with_cx(Profile::MockExact, |cx| {
            cx.supported(Err::<u32, _>(GpuError::Unsupported("shader format")));
        });
    }

    #[test]
    #[should_panic(expected = "must name the capability")]
    fn the_portable_profile_requires_the_refusal_to_name_its_capability() {
        with_cx(Profile::Portable, |cx| {
            cx.supported(Err::<u32, _>(GpuError::Unsupported("")));
        });
    }

    /// What `cx` hands a pipeline for a compute stage the case wrote as `code`
    /// with entry point `cs`.
    fn stage_for(cx: &Cx<'_>, code: ShaderCode<'_>) -> FixtureShader {
        let empty = RootSignatureDesc::new(&[]);
        let stage = cx.shader(ShaderStage::Compute, code, "cs", &empty);
        let ShaderDesc {
            code, entry_point, ..
        } = stage.desc();
        match code {
            ShaderCode::Dxil(bytes) => FixtureShader::dxil(bytes, entry_point),
            ShaderCode::Spirv(words) => FixtureShader::spirv(words, entry_point),
        }
    }

    #[test]
    fn the_exact_profile_keeps_the_case_format_and_the_portable_one_goes_native() {
        let dxil = ShaderCode::Dxil(&[0u8]);
        let spirv = ShaderCode::Spirv(&[1u32]);
        with_cx(Profile::MockExact, |cx| {
            assert_eq!(stage_for(cx, dxil), FixtureShader::dxil([0u8], "cs"));
            assert_eq!(stage_for(cx, spirv), FixtureShader::spirv([1u32], "cs"));
        });
        // The mock reports the Vulkan identity, whose native format is SPIR-V:
        // a native stage keeps its bytes, a DXIL stage becomes the placeholder.
        // The D3D12 direction is covered by `tests/forwarding_host.rs`.
        with_cx(Profile::Portable, |cx| {
            assert_eq!(stage_for(cx, spirv), FixtureShader::spirv([1u32], "cs"));
            assert_eq!(
                stage_for(cx, dxil),
                FixtureShader::spirv(PLACEHOLDER_SPIRV, "cs")
            );
        });
    }

    #[test]
    fn the_portable_profile_takes_each_stage_from_the_provider() {
        // Both case formats become the provider's native module and entry
        // point; the exact profile never asks the provider.
        let fixtures = Fixtures::new(&MinimalSpirv);
        let fixture = FixtureShader::spirv(SPIRV_COMPUTE, SPIRV_ENTRY_POINT);
        with_fixtures(Profile::Portable, &fixtures, |cx| {
            assert_eq!(stage_for(cx, ShaderCode::Dxil(&[0u8])), fixture);
            assert_eq!(stage_for(cx, ShaderCode::Spirv(&[1u32])), fixture);
        });
        with_fixtures(Profile::MockExact, &fixtures, |cx| {
            let dxil = ShaderCode::Dxil(&[0u8]);
            assert_eq!(stage_for(cx, dxil), FixtureShader::dxil([0u8], "cs"));
        });

        // The provider is told the stage, the native format and the signature.
        let parameters = [crate::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }];
        let signature = RootSignatureDesc::new(&parameters);
        let asked = std::sync::Mutex::new(Vec::new());
        let recording = |request: &ShaderRequest<'_>| {
            asked.lock().unwrap().push((
                request.stage,
                request.format,
                request.root_signature.parameters.len(),
            ));
            None
        };
        with_fixtures(Profile::Portable, &Fixtures::new(&recording), |cx| {
            let stage = cx.shader(
                ShaderStage::Fragment,
                ShaderCode::Dxil(&[0u8]),
                "ps",
                &signature,
            );
            // `None` keeps the placeholder in the native format.
            assert_eq!(stage.desc().code, ShaderCode::Spirv(PLACEHOLDER_SPIRV));
        });
        assert_eq!(
            *asked.lock().unwrap(),
            [(ShaderStage::Fragment, ShaderFormat::Spirv, 1)]
        );
    }

    #[test]
    #[should_panic(expected = "a shader provider must answer Compute in the requested format")]
    fn a_provider_answering_in_another_format_fails_the_case() {
        // The mock is a Vulkan host; a DXIL answer would hand it both formats.
        let dxil = |_: &ShaderRequest<'_>| Some(FixtureShader::dxil(*b"DXBC", "main"));
        with_fixtures(Profile::Portable, &Fixtures::new(&dxil), |cx| {
            stage_for(cx, ShaderCode::Spirv(&[1u32]));
        });
    }

    #[test]
    fn the_swapchain_case_presents_to_the_fixtures_surface() {
        with_cx(Profile::MockExact, |cx| {
            assert_eq!(cx.surface(), Some(PLACEHOLDER_SURFACE));
        });
        let window = SurfaceTarget::win32(0x40, 0x80);
        let fixtures = Fixtures::new(&MinimalSpirv);
        with_fixtures(Profile::Portable, &fixtures, |cx| {
            assert_eq!(cx.surface(), None);
            // With no surface the case returns before it creates anything.
            super::a_swapchain_acquires_alternates_presents_and_resizes(cx);
        });
        with_fixtures(Profile::Portable, &fixtures.with_surface(window), |cx| {
            assert_eq!(cx.surface(), Some(window));
            super::a_swapchain_acquires_alternates_presents_and_resizes(cx);
        });
    }

    /// The 24 cases the suite had as `#[test]` functions in
    /// `tests/mock_host.rs`, in their original order, and the cases added
    /// since (RFC 0010's `global_barriers_follow_their_flag`, #189, RFC
    /// 0011's `neutral_formats_follow_rfc_0011`, #193, separate alpha
    /// blending, #227, standard vertex formats, #229, and optional compute
    /// subgroup size, #238, the sampler mirror-once flag, #274, and the
    /// mesh-shader group, RFC 0014 H1).
    const EVERY_CASE: [&str; 53] = [
        "a_boxed_host_runs_map_fill_copy_submit_wait_compare",
        "the_boot_path_records_every_v0_object",
        "stale_handles_are_rejected_instead_of_aliasing_a_reused_slot",
        "submission_refuses_open_lists_and_unsignalled_waits",
        "a_swapchain_acquires_alternates_presents_and_resizes",
        "mip_chains_are_bounded_by_the_texture",
        "view_dimensions_follow_the_texture",
        "index_and_copy_layouts_are_aligned",
        "barriers_validate_their_targets",
        "a_wait_blocks_until_another_thread_signals",
        "descriptor_tables_reject_a_destroyed_texture",
        "root_bindings_match_the_signature",
        "bindings_require_their_usage_flags",
        "copies_require_transfer_usage",
        "shader_work_needs_a_bound_pipeline",
        "draws_match_the_bound_pipeline_sample_count",
        "render_areas_and_view_aspects_are_validated",
        "copies_are_validated_against_buffers_and_textures",
        "a_refused_submission_keeps_its_recorded_copies",
        "views_are_registry_checked_and_keep_their_slots",
        "texture_view_slots_follow_the_view",
        "a_mapping_is_owned_by_the_host_that_minted_it",
        "texture_views_must_have_a_compatible_format",
        "indexed_draws_are_bounded_by_the_bound_index_view",
        "descriptor_writes_and_tables_are_validated",
        "global_barriers_follow_their_flag",
        "neutral_formats_follow_rfc_0011",
        "separate_alpha_blending_is_accepted_on_render_targets",
        "standard_vertex_formats_are_accepted_in_graphics_pipelines",
        "compute_subgroup_size_is_validated_and_optional",
        "graphics_subgroup_size_is_validated_and_optional",
        "structured_buffer_views_are_validated",
        "extended_uncompressed_and_bc_formats_round_trip",
        "indirect_draws_follow_their_flag",
        "queries_and_timestamps_follow_their_flags",
        "selective_depth_stencil_clears_follow_their_flag",
        "sampler_mirror_once_follows_its_flag",
        "mesh_shaders_follow_their_flag",
        "stencil_reference_follows_its_flag",
        "depth_bounds_follow_its_flag",
        "conservative_rasterization_follows_its_flag",
        "typed_buffer_views_follow_their_flag",
        "compressed_uncompressed_copies_follow_size_compatibility",
        "blend_factor_follows_its_flag",
        "dual_source_blend_follows_its_flag",
        "sparse_render_targets_follow_its_flag",
        "sparse_textures_follow_its_flag",
        "indirect_dispatch_ex_follows_its_flags",
        "read_only_depth_attachment_rules",
        "placed_resources_follow_their_flag",
        "transfer_clears_and_resolve_follow_their_flag",
        "attachmentless_pipelines_and_passes_require_an_explicit_area",
        "direct_command_list_interleaves_graphics_and_compute",
    ];

    /// The cases the portable profile runs: the documented contract.
    /// Lifecycle and stale handles, map/fill/copy/submit/wait, the boot path,
    /// fences across threads, the swapchain rules, the documented root-binding
    /// (RFC 0008), sample-count, mapping-ownership, indexed-draw and
    /// descriptor kind/range rules, RFC 0010's global barriers, RFC 0011's
    /// neutral formats, separate alpha blending, standard vertex formats,
    /// optional compute subgroup size, optional graphics subgroup size,
    /// structured buffer views, extended uncompressed and BC1-BC7 formats,
    /// and RFC 0014's mesh-shader group.
    const PORTABLE: [&str; 41] = [
        "a_boxed_host_runs_map_fill_copy_submit_wait_compare",
        "the_boot_path_records_every_v0_object",
        "stale_handles_are_rejected_instead_of_aliasing_a_reused_slot",
        "submission_refuses_open_lists_and_unsignalled_waits",
        "a_swapchain_acquires_alternates_presents_and_resizes",
        "a_wait_blocks_until_another_thread_signals",
        "root_bindings_match_the_signature",
        "draws_match_the_bound_pipeline_sample_count",
        "views_are_registry_checked_and_keep_their_slots",
        "texture_view_slots_follow_the_view",
        "a_mapping_is_owned_by_the_host_that_minted_it",
        "indexed_draws_are_bounded_by_the_bound_index_view",
        "descriptor_writes_and_tables_are_validated",
        "global_barriers_follow_their_flag",
        "neutral_formats_follow_rfc_0011",
        "separate_alpha_blending_is_accepted_on_render_targets",
        "standard_vertex_formats_are_accepted_in_graphics_pipelines",
        "compute_subgroup_size_is_validated_and_optional",
        "graphics_subgroup_size_is_validated_and_optional",
        "structured_buffer_views_are_validated",
        "extended_uncompressed_and_bc_formats_round_trip",
        "indirect_draws_follow_their_flag",
        "queries_and_timestamps_follow_their_flags",
        "selective_depth_stencil_clears_follow_their_flag",
        "sampler_mirror_once_follows_its_flag",
        "mesh_shaders_follow_their_flag",
        "stencil_reference_follows_its_flag",
        "depth_bounds_follow_its_flag",
        "conservative_rasterization_follows_its_flag",
        "typed_buffer_views_follow_their_flag",
        "compressed_uncompressed_copies_follow_size_compatibility",
        "blend_factor_follows_its_flag",
        "dual_source_blend_follows_its_flag",
        "sparse_render_targets_follow_its_flag",
        "sparse_textures_follow_its_flag",
        "indirect_dispatch_ex_follows_its_flags",
        "read_only_depth_attachment_rules",
        "placed_resources_follow_their_flag",
        "transfer_clears_and_resolve_follow_their_flag",
        "attachmentless_pipelines_and_passes_require_an_explicit_area",
        "direct_command_list_interleaves_graphics_and_compute",
    ];

    #[test]
    fn every_case_is_in_the_table_once() {
        // The table runs exactly these cases: dropping, renaming, duplicating
        // or adding one fails here. A case function left out of the table does
        // not compile, because the module denies dead code.
        let table: Vec<&str> = CASES.iter().map(|entry| entry.name).collect();
        assert_eq!(table, EVERY_CASE);
        for (index, name) in EVERY_CASE.iter().enumerate() {
            assert!(
                !EVERY_CASE[..index].contains(name),
                "{name} is listed twice"
            );
        }
        // The portable subset is exactly the intended contract cases, in table
        // order; every other case is MockHost policy and runs only in the
        // exact profile.
        let portable: Vec<&str> = CASES
            .iter()
            .filter(|entry| entry.scope == Scope::Contract)
            .map(|entry| entry.name)
            .collect();
        assert_eq!(portable, PORTABLE);
        assert_eq!(
            CASES
                .iter()
                .filter(|entry| entry.scope == Scope::MockPolicy)
                .count(),
            EVERY_CASE.len() - PORTABLE.len()
        );
    }
}
