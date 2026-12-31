//! The neutral GPU host API between Gantry and an external GPU runtime.
//!
//! This crate is the seam, not an implementation. It defines one object-safe
//! trait, [`HostGpu`], over opaque handles and plain-old-data descriptions, so
//! two very different adapters can present the same device to the same caller:
//!
//! - a D3D12-family adapter in an external host runtime;
//! - `VkHost`, in `crates/gantry-host`, over Vulkan 1.3.
//!
//! # The one-way rule
//!
//! The dependency points one way and only one way:
//!
//! ```text
//! external runtime + D3D12 adapter  ──►  gantry-host-api  ◄──  VkHost
//! ```
//!
//! An external runtime depends on this crate. This crate depends on nothing but
//! `std` — no `ash`, no `windows`, no `thiserror`, no `gfx10-spv`, no
//! `gantry-host`, and no runtime crate. Gantry never depends on any external
//! runtime, and nothing in this repository may add a dependency back to one.
//! The shipping Vulkan adapter lives in `crates/gantry-host` and is
//! written against this trait.
//!
//! # Why it exists
//!
//! A D3D12-family runtime GPU layer has no neutral trait; `VkHost` in
//! `crates/gantry-host` speaks `ash::vk`. Neither can depend on the other. This
//! crate is the only place they can meet: it names no API type, so both sides
//! can implement it without importing each other.
//!
//! # Neutrality
//!
//! The public surface obeys these rules, and a review must keep them:
//!
//! - No API types. No `ID3D12*`, `Vk*`, `HWND`, `CAMetalLayer` or surface
//!   handles appear in any signature.
//!   [`SurfaceTarget::Win32`](crate::swapchain::SurfaceTarget::Win32) carries
//!   two `usize` fields and
//!   [`SurfaceTarget::MetalLayer`](crate::swapchain::SurfaceTarget::MetalLayer)
//!   carries one, not platform handle types.
//! - No associated types. Object handles are generic
//!   [`Id`]`<Tag>` values with an index and a generation; the tag is
//!   a marker in this crate, so `Box<dyn HostGpu>` can own every object kind.
//! - Descriptors are memory, not bindings. Translated shaders receive device
//!   addresses, so [`BufferView`](crate::descriptor::BufferView) carries a
//!   [`GpuAddress`] and the neutral descriptor heaps are
//!   flat arrays rather than set/binding layouts.
//! - Descriptions are POD. They own no allocation except
//!   [`AdapterInfo::name`](crate::device::AdapterInfo::name), are `Copy` where they can
//!   be, and borrow caller slices only for the duration of a call.
//!
//! # Threading and object safety
//!
//! [`HostGpu`] is `Send + Sync`, every method takes `&self`, and no method is
//! generic. Implementations synchronise internally: a caller may create
//! resources on one thread while another waits on a fence, without an external
//! lock. The trait object is the intended form:
//!
//! ```
//! use gantry_host_api::mock::MockHost;
//! use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
//! use gantry_host_api::HostGpu;
//!
//! let host: Box<dyn HostGpu> = Box::new(MockHost::new());
//! assert_eq!(host.features().max_texture_2d, 8192);
//!
//! let staging = host
//!     .create_buffer(
//!         &BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
//!     )
//!     .unwrap();
//! let mut range = host.map_buffer(staging, 0, 4).unwrap();
//! range.write(0, b"boot").unwrap();
//! host.unmap_buffer(range);
//! host.destroy_buffer(staging);
//! ```
//!
//! # What v0 covers
//!
//! The boot/menu path, and nothing beyond it:
//!
//! | Area | v0 |
//! |---|---|
//! | Device | adapter identity, device info, features and limits |
//! | Memory | buffers with a memory class and initial state; textures (1D/2D/3D, cube, array, mips, depth) and views |
//! | Descriptors | homogeneous heaps of CBV/SRV/UAV/sampler, writes, copies, one `descriptors_written` notification |
//! | Pipelines | root signatures with `Constants`/`Cbv`/`Srv`/`Uav`/`Table` and static samplers; graphics and compute pipelines over `ShaderFormat::{Dxil, Spirv}` |
//! | Recording | command lists, barriers, buffer/texture copies, clears, render passes, vertex/index buffers, draws, dispatches |
//! | Synchronisation | timeline fences, submit, wait, wait-idle |
//! | Presentation | one single-plane swapchain: create, acquire, present, resize |
//!
//! Those are the required methods. Out of scope for v0, and therefore not
//! expressible here: texture detiling, upscaling and frame pacing.
//!
//! # Growth
//!
//! The required methods are frozen, so the trait grows without breaking an
//! adapter ([RFC 0009], `docs/rfc/0009-hostgpu-api-growth.md`):
//!
//! - no required method is added, removed or re-typed;
//! - a new capability is a set of default methods whose bodies return
//!   [`GpuError::Unsupported`] naming the capability (a destroy defaults to a
//!   no-op);
//! - each capability has a [`Features`](crate::device::Features) flag that
//!   defaults to `false`, and a host sets it only when it overrides the
//!   methods;
//! - a capability that needs a different signature adds a new default method
//!   under a new name, and a change to the required set is a new trait.
//!
//! Optional extensions grow the trait via default methods ([`mock::MockHost`]
//! leaves them unimplemented so each call answers its named `Unsupported`, while
//! `VkHost` in `crates/gantry-host` implements indirect draws, queries,
//! timestamps, mesh shaders, global barriers, memory commands, selective clears,
//! extended samplers, descriptor heap roots, stencil/depth-bounds/blend/dual-source
//! state, sparse render targets, and counted indirect dispatch). RFC 0010
//! (`docs/rfc/0010-hostgpu-execution.md`) adds the execution primitives with
//! their argument types in [`execution`].
//!
//! | Capability | Default methods | `Unsupported` | Flag |
//! |---|---|---|---|
//! | Indirect draws | `draw_indirect`, `draw_indexed_indirect`, `dispatch_indirect` | `"indirect draws"` | `indirect_draws` |
//! | Queries | `create_query_heap` (occlusion), `destroy_query_heap`, `reset_queries`, `begin_query`, `end_query`, `resolve_queries` | `"queries"` | `queries` |
//! | Timestamps | `create_query_heap` (timestamp), `write_timestamp` | `"timestamps"` | `timestamps` |
//! | Mesh shaders | `create_mesh_pipeline`, `create_mesh_pipeline_ex`, `draw_mesh_tasks`, `draw_mesh_tasks_indirect` | `"mesh shaders"` | `mesh_shaders` |
//! | Sparse resources | `create_reserved_buffer` | `"sparse resources"` | `sparse_resources` |
//! | Sparse textures | `create_reserved_texture`, `texture_tiling`, `create_tile_pool`, `destroy_tile_pool`, `update_tile_mappings`, `update_tile_mappings_fenced`, `sparse_memory_stats`, `sparse_timing_stats` | `"sparse textures"` | `sparse_textures` |
//! | Pipeline binaries | `set_pipeline_binary_store` | `"pipeline binaries"` | `pipeline_binaries` |
//! | Global barriers | `global_barriers` | `"global barriers"` | `global_barriers` |
//! | Memory commands | `copy_memory`, `write_value` | `"memory commands"` | `memory_commands` |
//! | Value waits | `wait_value` | `"value waits"` | `value_waits` |
//! | Selective depth/stencil clears | `clear_depth_stencil_planes` | `"selective depth/stencil clears"` | `selective_depth_stencil_clears` |
//! | Extended samplers (RFC 0012) | `create_root_signature_ex` (and `Descriptor::SamplerEx` in `write_descriptors`) | `"extended samplers"` | `extended_samplers` |
//! | Descriptor heap roots (RFC 0013) | `set_descriptor_heaps` (and `RootParameter::{ResourceHeap, SamplerHeap}` in `create_root_signature`) | `"descriptor heap roots"` | `descriptor_heap_roots` |
//! | Stencil reference | `set_stencil_reference` (the stencil test itself is `DepthState::stencil`, part of `create_graphics_pipeline` and `create_mesh_pipeline`) | `"stencil reference"` | `stencil_reference` |
//! | Depth bounds | `set_depth_bounds` (the bounds test itself is `DepthState::depth_bounds_test`, part of `create_graphics_pipeline` and `create_mesh_pipeline`) | `"depth bounds"` | `depth_bounds` |
//! | Conservative rasterization | — (the mode is `RasterState::conservative_raster`, part of `create_graphics_pipeline` and `create_mesh_pipeline`) | `"conservative rasterization"` | `conservative_rasterization` |
//! | Fragment shader barycentric | — (fragment shaders declaring `FragmentBarycentricKHR` / `BaryCoordKHR`) | `"fragment shader barycentric"` | `fragment_shader_barycentric` |
//! | Typed buffer views (RFC 0012) | — (`Descriptor::Buffer` with `format: Some(..)`) | `"typed buffer view"` | `typed_buffer_views` |
//! | Buffer counters | — (`Descriptor::CountedBuffer`) | `"buffer counter"` | `buffer_counters` |
//! | Blend factor | `set_blend_factor` | `"blend factor"` | `blend_factor` |
//! | Dual-source blend | — (`BlendFactor::Src1*`) | `"dual source blend"` | `dual_source_blend` |
//! | Sparse render targets | `begin_render_pass_ex` (`render_target_slots` with `None` holes) | `"sparse render targets"` | `sparse_render_targets` |
//! | Multi / counted indirect dispatch | `dispatch_indirect_ex` | `"indirect dispatch multi"` / `"indirect dispatch count"` | `indirect_dispatch_multi` / `indirect_dispatch_count` |
//! | Transfer clears and resolve | `resolve_texture`, `fill_buffer`, `clear_color_texture` | `"transfer clears and resolve"` | `transfer_clears_and_resolve` |
//! | Float32 signed-zero / Inf / NaN preserve | — (shaders declaring `ExecutionMode SignedZeroInfNanPreserve <entry> 32`, RFC 0017 D7) | `"signed zero inf nan preserve float32"` | `shader_signed_zero_inf_nan_preserve_float32` |
//! | Float32 denorm flush-to-zero | — (shaders declaring `ExecutionMode DenormFlushToZero <entry> 32`) | `"denorm flush to zero float32"` | `shader_denorm_flush_to_zero_float32` |
//! | Rect list topology | — (`PrimitiveTopology::RectList` in `create_graphics_pipeline` / `create_graphics_pipeline_ex`) | `"rect list"` | `rect_list` |
//!
//! [RFC 0009]: https://github.com/jdominick05/gantry/blob/main/docs/rfc/0009-hostgpu-api-growth.md
//!
//! # Errors
//!
//! Every fallible call returns [`GpuResult`], whose error is [`GpuError`] — a
//! plain enum with static reasons. A host that cannot express a request answers
//! [`GpuError::Unsupported`] rather than
//! approximating it; a caller that ignores the difference will see a frame
//! render differently on the two adapters.
//!
//! # Testing
//!
//! [`conformance()`] is the contract's test suite as a library function: give it
//! a factory for any `Box<dyn HostGpu>` and it runs the documented-contract
//! cases, each on a fresh host, so an adapter in another crate is held to the
//! same documented rules as the mock. [`mock::MockHost`] is a CPU
//! implementation of the whole trait; `cargo test -p gantry-host-api` runs
//! all 30 cases against it through [`conformance_with_counters`], the MockHost
//! policy oracle, which also checks the mock's [`Counters`]. Both use
//! placeholder shaders and surface handles; a real host runs the contract
//! cases with valid shaders and its own window through
//! [`conformance_with_fixtures`] and a
//! [`conformance::Fixtures`].
//!
//! [`trace`] is the cross-host oracle: a [`RecordingHost`](trace::RecordingHost)
//! records a synthetic script of `HostGpu` calls with their outcomes and
//! readbacks as versioned JSONL, and a [`TracePlayer`](trace::TracePlayer)
//! replays it on another host with logical ids and names the first
//! divergence. A trace is test support written by a script, never a capture
//! of a title.

#![deny(missing_docs)]

pub mod command;
pub mod conformance;
pub mod descriptor;
pub mod device;
pub mod error;
pub mod execution;
pub mod handle;
pub mod host;
pub mod loss;
pub mod mock;
pub mod pipeline;
pub mod pipeline_binary;
pub mod query;
pub mod resource;
pub mod sparse;
pub mod swapchain;
pub mod trace;

pub use command::{BufferFill, ClearColor, RenderPassDescEx, TextureResolve};
pub use conformance::{
    Counters, conformance, conformance_with_counters, conformance_with_fixtures,
};
pub use descriptor::TextureViewSlots;
pub use device::{HostImportBudget, HostMemoryStats, MemoryBudgetUsage, MemoryKindStats};
pub use error::{GpuError, GpuResult};
pub use handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, Id, QueryHeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId, TilePoolId,
};
pub use host::HostGpu;
pub use loss::{
    BufferAddressRange, BufferAddressRanges, CallEntry, CallKind, CallMarkStatus,
    DestroyedImageAddress, ImageAddress, ImageAddressLookup, ImageAddressRanges,
    ImageAddressVerification, ImageLookupEntry, ImageLookupHit, ImageLookupNeighbour,
    ImageSparseInfo, ImageStartCaveat, LiveImageAddress, LostDeviceReport,
    MAX_DESTROYED_IMAGE_ADDRESSES, OpenListCalls, OpenSubmission,
};
pub use pipeline::{DepthBias, VertexBindingDesc, VertexInputRate};
pub use pipeline_binary::{PipelineBinary, PipelineBinaryStore, PipelineContent};
pub use resource::{GpuAddress, HostToken, MappedRange, MemoryHeapDesc, MemoryRequirements};
pub use swapchain::SwapchainInfo;
