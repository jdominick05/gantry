# RFC 0009 - Growing `HostGpu` without breaking implementors

Status: decided. Lands with issue #139: the `# Growth` contract on `HostGpu`
and in the `gantry-host-api` crate docs, the V6 entry points as default
methods, their `Features` flags, and the tests that pin both. `VkHost` now
implements indirect draws/dispatches, occlusion queries, timestamps, and
selective depth/stencil clears (#272) alongside RFC 0010's `global_barriers`
(#189) and RFC 0011's formats/A8 (#193–#198), while `mesh_shaders` and
`sparse_resources` keep their `Unsupported` defaults; `VkHost` does implement
reserved 2D textures (`sparse_textures`, section 4.5). The V6 slice itself is
[RFC 0002](0002-vulkan-host-backend.md) section 6.

## 1. The problem

`HostGpu` v0 has 63 required methods: the device, buffer, texture,
descriptor, pipeline, command-list, fence and swapchain groups. Every adapter
implements all of them: `MockHost`, the test-only `Probe` in
`tests/forwarding_host.rs`, the future `VkHost` in `crates/gantry-host`,
and `D3d12Host` in an external host runtime.

V6 adds indirect draws, queries and timestamps, mesh shaders and
sparse/tiled resources. If each of those arrived as a required method, every
implementor would stop compiling at once, including `D3d12Host`, which lives
in another repository and cannot change in the same commit. The trait needs a
way to grow that leaves an existing implementor compiling and behaving
exactly as before.

## 2. The rule

### 2.1 The required methods are frozen

The 63 required methods are the ones without a default body. Each keeps its
name and signature. No required method is added or removed. An adapter that
compiles against this version keeps compiling against every later one.

`tests/growth.rs` pins this. `the_required_methods_are_frozen` reads the
trait's source and compares its required methods, in declaration order, with
a fixed list of the 63 names. Adding a required method fails the test, and
the failure names this RFC.

### 2.2 A new capability is a set of default methods

A capability the trait gains after v0 is a set of methods. Each has a default
body:

- A fallible method returns `GpuError::Unsupported(capability)`. The
  capability is a short, stable, lower-case name that does not change once it
  lands. This version has five: `"indirect draws"`, `"queries"`,
  `"timestamps"`, `"mesh shaders"` and `"sparse resources"`.
- A destroy method defaults to a no-op, like every other destroy for an
  unknown id. A host that cannot create the object never minted an id, so
  every id it receives is unknown.

A default body records nothing and changes no state. A refused call leaves
the command list recording, so the caller can fall back and keep going.

### 2.3 Each capability has a `Features` flag that defaults to `false`

`Features` gains one `bool` per capability, after `max_vertex_buffers`. The
flags are `false` in `Features::default()` and `Features::minimal()`, so a
host that builds its report with `..Features::default()` or
`..Features::minimal()` reports every new capability as absent without a code
change. `Features` stays a plain struct, not `#[non_exhaustive]`, so the
`..Features::default()` pattern keeps working for hosts in other crates.

A host sets a flag only when it overrides that capability's methods. A caller
checks the flag before calling the methods instead of probing for the error.
A host that reports `false` must answer every method in the group with the
group's named `Unsupported`, which is exactly what the default bodies do.

A capability may also need a number, not just a flag. The timestamp group
adds `timestamp_frequency: u64` (ticks per second). As with the other limits
(device.rs: "a zero limit means not available"), it is 0 when the capability
is absent.

### 2.4 A signature change needs a new method or a new trait

No method, required or defaulted, changes type in place. This covers a
parameter, a return type, or a field added to a struct that a method takes.
Each of those breaks a host that overrides the method, or a caller that
builds the struct.

- A capability that needs different arguments adds another default method
  under a new name. The old method stays, and its default keeps answering
  `Unsupported`.
- A change to the required set is a new trait version, `HostGpu2` or a
  successor. That is out of scope here.

The argument types introduced here follow the crate's existing convention:
enums that are expected to grow are `#[non_exhaustive]` (`QueryKind`, and
`ShaderStage`, which gains `Task` and `Mesh`). Structs have public fields and
`const` constructors, so a field addition is a signature change under this
rule.

### 2.5 Opting in

A host that implements a capability:

1. overrides every method of the group (a group's methods only make sense
   together; a heap that can be created but not resolved is not a query
   capability);
2. sets the `Features` flag, and any number the group needs;
3. keeps refusing, with the group's name, any part it does not support.
   Example: a host with occlusion queries but no timestamps refuses
   `create_query_heap` for `QueryKind::Timestamp` with `"timestamps"`. That
   is what `QueryKind::capability()` returns.

`MockHost` opts in to nothing. Its `Features` literal sets every growth flag
to `false` explicitly, and its `impl HostGpu` has no growth method.

> ([RFC 0012](0012-typed-buffer-views-extended-samplers.md) section 18, TV3 #410) `Features::typed_buffer_views` is an exception alongside `texture_compression_bc` and `a8`: `BufferView::format` is a field of a required method's argument (`write_descriptors`), not a default-method group, so `MockHost` sets `typed_buffer_views: true` and enforces RFC 0012 section 8 rows 1–9 as the device-free policy host. The extended-sampler flags remain `false` on `MockHost` (RFC 0012 section 17).

> [RFC 0013](0013-bindless-descriptor-heap-roots.md) adds one more default-method group (`set_descriptor_heaps`, `Features::descriptor_heap_roots`, capability name `"descriptor heap roots"`) under this section's rules. HR1 (#291) landed it: the default method answers `Unsupported("descriptor heap roots")`, the flag is `false` in both presets and on `MockHost`, and `tests/growth.rs` pins 24 default methods (the count at HR1; the #344 note below brings it to 27).

> (#344) D3D12-style stencil test state follows the same rules. The state is a field, not a method: `DepthState::stencil: Option<StencilState>` (two faces of compare, fail, pass and depth-fail ops, one read mask and one write mask, the `DEPTH_STENCIL_DESC` shape), on `DepthState`, the nested state both descriptions already carry, so no method signature changes and every existing description keeps its meaning; `None` is every pipeline's behaviour until now. The per-draw reference (`OMSetStencilRef`) is the one new default method, `set_stencil_reference`, answering `Unsupported("stencil reference")`, with the flag `Features::stencil_reference` `false` in both presets and on `MockHost`, which records the state and refuses the reference. `VkHost` records `VK_DYNAMIC_STATE_STENCIL_REFERENCE` for a stencil pipeline and sets the list's reference (0 until set, as D3D12) right before every draw of one. `tests/growth.rs` pins 27 default methods and the conformance table 37 cases, 25 of them contract cases (`stencil_reference_follows_its_flag`).

> (#360) The depth bounds test and conservative rasterization follow the same rules, one as a state with a per-draw range and one as a flag-gated value. `DepthState::depth_bounds_test: bool` (off by default, every existing description unchanged) is the enable, on the same nested `DepthState`; the range (`OMSetDepthBounds`) is the one new default method, `set_depth_bounds`, answering `Unsupported("depth bounds")`, with the flag `Features::depth_bounds` `false` in both presets and on `MockHost`, which records the enable and refuses the range. `VkHost` records `VK_DYNAMIC_STATE_DEPTH_BOUNDS` for a bounds pipeline and sets the list's range (`[0, 1]` until set, as D3D12) right before every draw of one, and refuses a bounds pipeline by name where the device lacks the core `depthBounds` feature. Conservative rasterization is a pipeline value with no method: `RasterState::conservative_raster: ConservativeRaster` (`Off` by default, `Overestimate` the only other mode this API names), gated by `Features::conservative_rasterization` `false` in both presets and on `MockHost`, which refuses the pipeline; `VkHost` maps it to `VK_EXT_conservative_rasterization`'s overestimate mode with no extra size where the device offers the extension, and refuses point and line topologies where the device does not report `conservativePointAndLineRasterization`. `tests/growth.rs` pins 28 default methods and the conformance table 39 cases, 27 of them contract cases (`depth_bounds_follow_its_flag`, `conservative_rasterization_follows_its_flag`).

## 3. The V6 groups

| Capability | Default methods | `Unsupported` | Flag |
|---|---|---|---|
| Indirect draws | `draw_indirect`, `draw_indexed_indirect`, `dispatch_indirect` | `"indirect draws"` | `indirect_draws` |
| Queries | `create_query_heap` (occlusion), `destroy_query_heap`, `reset_queries`, `begin_query`, `end_query`, `resolve_queries` | `"queries"` | `queries` |
| Timestamps | `create_query_heap` (timestamp), `write_timestamp` | `"timestamps"` | `timestamps`, `timestamp_frequency` |
| Mesh shaders | `create_mesh_pipeline`, `draw_mesh_tasks` | `"mesh shaders"` | `mesh_shaders` |
| Sparse resources | `create_reserved_buffer`, `create_tile_pool`, `destroy_tile_pool`, `update_tile_mappings` | `"sparse resources"` | `sparse_resources` |
| Sparse textures | `create_reserved_texture`, `texture_tiling`, `update_tile_mappings_fenced`, `sparse_memory_stats`, and the pool and mapping methods above | `"sparse textures"` | `sparse_textures` |
| Selective depth/stencil clears | `clear_depth_stencil_planes` | `"selective depth/stencil clears"` | `selective_depth_stencil_clears` |
| Stencil reference | `set_stencil_reference` | `"stencil reference"` | `stencil_reference` |
| Depth bounds | `set_depth_bounds` | `"depth bounds"` | `depth_bounds` |
| Conservative rasterization (a pipeline value, no method) | — | `"conservative rasterization"` | `conservative_rasterization` |
| Blend factor & dual-source blend | `set_blend_factor` | `"blend factor"` / `"dual source blend"` | `blend_factor`, `dual_source_blend` |
| Depth bias clamp & vertex step rate | `create_graphics_pipeline_ex`, `create_mesh_pipeline_ex` | `"depth bias clamp"` | `depth_bias_clamp` |
| Sparse render targets | `begin_render_pass_ex`, `render_target_slots` | `"sparse render targets"` | `sparse_render_targets` |
| Extended indirect compute dispatch | `dispatch_indirect_ex` | `"indirect dispatch multi"` / `"indirect dispatch count"` | `indirect_dispatch_multi`, `indirect_dispatch_count` |
| Transfer clears and resolve | `resolve_texture`, `fill_buffer`, `clear_color_texture` | `"transfer clears and resolve"` | `transfer_clears_and_resolve` |

A flag may also gate a value instead of a method, as `texture_compression_bc`
does for formats. (#274) `sampler_mirror_once` gates `AddressMode::MirrorOnce`
in the two places a `SamplerDesc` enters a host, a descriptor write and a
static sampler (Vulkan's `samplerMirrorClampToEdge`; D3D12 has no gate). A
host with the flag `false`, `MockHost` included, refuses the whole call with
`Unsupported("sampler mirror once")` and records nothing; the conformance case
`sampler_mirror_once_follows_its_flag` asserts that half when the flag is
`false` and the accepted descriptions when it is `true`.

The signatures, as they appear in `crates/gantry-host-api/src/host.rs`:

```rust
// indirect draws
fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()>;
fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()>;
fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()>;

// queries and timestamps
fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId>;
fn destroy_query_heap(&self, heap: QueryHeapId);
fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()>;
fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()>;
fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()>;
fn resolve_queries(&self, list: CommandListId, range: QueryRange, destination: GpuAddress)
    -> GpuResult<()>;
fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()>;

// mesh shaders
fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId>;
fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()>;

// sparse resources
fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId>;
fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId>;
fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId>;
fn destroy_tile_pool(&self, pool: TilePoolId);
fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()>;

// sparse textures (section 4.5), added after V6
fn texture_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling>;
fn update_tile_mappings_fenced(&self, mappings: &[TileMapping], wait: Option<FenceWait>,
    signal: Option<FenceSignal>) -> GpuResult<()>;
fn sparse_memory_stats(&self) -> GpuResult<SparseMemoryStats>;
```

The 17 V6 methods and the later three are default methods. The trait stays object-safe and `Send + Sync`:
every method takes `&self`, none is generic, and the two new handles are
ordinary generational `Id`s (`QueryHeapId`, `TilePoolId`).

## 4. The data model

The goal is the smallest model that can carry each capability on both a
D3D12-family device and Vulkan 1.3, with no API type in a signature.

### 4.1 Indirect draws: addresses and the direct-call record layout

Every V6 buffer operand is a `GpuAddress`, not a `BufferId` and offset. That
is the console model RFC 0004 already uses for descriptors and root
descriptors (RFC 0008): a translated command stream holds addresses. A host
already knows every buffer's address range (`buffer_address`), so mapping an
address back to the buffer and offset that D3D12's `ExecuteIndirect` or
Vulkan's `vkCmdDrawIndirect*` needs is a host-internal lookup.

`IndirectArgs` is `{ address, count, stride, count_address }`:

- A record has the field order of the matching direct call's arguments:
  `DrawArgs` (16 bytes) for `draw_indirect`, `DrawIndexedArgs` (20 bytes) for
  `draw_indexed_indirect`. Both D3D12-family and Vulkan devices read exactly
  this layout. `IndirectArgs::draws` and `::indexed_draws` set a packed
  stride, and `DRAW_RECORD_BYTES`/`DRAW_INDEXED_RECORD_BYTES` are pinned to
  the structs' sizes by a unit test.
- Without `count_address` the call executes exactly `count` records. With
  it, the GPU reads a `u32` count and executes at most `count`. That covers
  D3D12's count buffer and Vulkan's `vkCmdDraw*IndirectCount`.
- Addresses are 4-byte aligned, and the stride is a multiple of 4 no smaller
  than the record. These are the shared alignment rules of both APIs; a host
  checks them.

`dispatch_indirect` takes one address and reads one `DispatchArgs` record
(12 bytes). Vulkan has no counted indirect dispatch, so a count is not part
of the shared model.

### 4.2 Queries and timestamps: a heap, a range and packed `u64` results

A query heap is `QueryHeapDesc { kind, count }` with `QueryKind::{Occlusion,
Timestamp}`, matching a D3D12 query heap and a Vulkan query pool. Calls name
slots by `(heap, index)` or a `QueryRange { heap, first, count }`.

- `reset_queries` exists because Vulkan requires a reset before a slot is
  reused. A D3D12 host records nothing for it.
- `begin_query`/`end_query` bracket draws for an occlusion slot. The heap's
  kind decides what is counted, so the calls do not repeat it.
- `write_timestamp` writes the GPU clock after earlier work on the list. The
  tick rate is `Features::timestamp_frequency`, the D3D12-style unit. A
  Vulkan host derives it from `timestampPeriod`.
- `resolve_queries` writes one little-endian `u64` per slot, packed, to an
  8-byte-aligned `GpuAddress`, so the write is
  `QueryRange::resolved_bytes()` long. That is D3D12's resolve layout and
  Vulkan's `vkCmdCopyQueryPoolResults` with 64-bit results, wait, and an
  8-byte stride.

The two capabilities share the heap methods. `create_query_heap`'s default
names the kind's capability (`QueryKind::capability`). The range methods
answer `"queries"`, because on a host with neither capability no heap
exists, and `write_timestamp` answers `"timestamps"`.

### 4.3 Mesh shaders: two stages and a graphics pipeline

`ShaderStage` gains `Task` (D3D12: amplification) and `Mesh`. It was already
`#[non_exhaustive]`, so this is not a break for code outside the crate. The
required `create_graphics_pipeline` and `create_compute_pipeline` keep their
stage rules: `MockHost` still refuses a mesh stage in the vertex slot
("graphics pipeline stages") or the compute slot ("compute pipeline stage"),
and `tests/growth.rs` checks both.

`MeshPipelineDesc` is `GraphicsPipelineDesc` with the geometry replaced: an
optional task stage and a mesh stage instead of a vertex stage, vertex
elements and a topology. `create_mesh_pipeline` returns a
`GraphicsPipelineId`, so the required `bind_graphics_pipeline` and
`destroy_graphics_pipeline` cover it and no new handle or bind call is
needed. `draw_mesh_tasks` takes `DispatchArgs`: task workgroups, or mesh
workgroups without a task stage. That matches D3D12's `DispatchMesh` and
`vkCmdDrawMeshTasksEXT`. [RFC 0014](0014-mesh-shaders.md) adds the
indirect form `draw_mesh_tasks_indirect` and, because `MeshPipelineDesc` has
public fields (section 2.4), `create_mesh_pipeline_ex` over a
`MeshPipelineDescEx` that carries a subgroup size.

### 4.4 Sparse resources: reserved resources, tile pools and mappings

- `create_reserved_buffer`/`create_reserved_texture` take the ordinary
  descriptions and return ordinary `BufferId`/`TextureId`s. Those are bound,
  copied and destroyed through the required methods. A reserved buffer is
  never mappable.
- A tile is `TILE_BYTES` = 64 KiB. That is D3D12's tile size and the
  standard Vulkan sparse block size, and it is the page size titles commit
  (RFC 0002 section 5.5). `create_tile_pool(&TilePoolDesc { tile_count })`
  allocates backing memory: a D3D12 heap, or `VkDeviceMemory`.
- `update_tile_mappings(&[TileMapping])` applies mappings in order. Each one
  is a `TileRegion` and a `TileBacking { pool, first_tile }`, or `None` to
  unmap. A region is a box of tiles in a `TiledResource::Buffer`, or in one
  mip and layer of a `TiledResource::Texture`. A buffer region uses `x` and
  `width` only. Pool tiles follow the region's tiles in `x`, `y`, `z` order.
- The call is a queue operation ordered with `submit`: work submitted earlier
  sees the old mappings, work submitted later the new ones. That is D3D12's
  queue-ordered `UpdateTileMappings`. A Vulkan host orders
  `vkQueueBindSparse` with timeline semaphores (section 4.5).

### 4.5 Reserved 2D textures

`sparse_textures` is its own flag: a host may have reserved textures without
reserved buffers. `VkHost` sets it where the device has `sparseBinding`,
`sparseResidencyImage2D`, `residencyNonResidentStrict` (an unbound texel
reads zero and a write to it is dropped) and a queue family that binds sparse
memory. With the flag alone, the tile pool and mapping methods work for
textures, and a buffer region is `Unsupported("sparse resources")`.

- `create_reserved_texture` takes a 2D, single-sample colour `TextureDesc` in
  `Device` memory. Depth, stencil, multisampled, 1D and 3D textures, and a
  format or usage the device cannot make sparse, are
  `Unsupported("sparse textures")`.
- `texture_tiling(texture)` answers `TextureTiling`: the tile's shape in
  texels, the first mip of the mip tail (the mip count when there is none),
  the tiles of one tail, and the number of tails (one per layer, or one).
- A tail is mapped as `TiledResource::Texture` with `mip` = the first tail mip
  and `layer` = the tail's index; `x` counts tiles of the tail and the height
  and depth are 1. No new variant is needed.
- Each mapping replaces its whole region. A call applies all of its mappings
  or none.
- One mapping takes its pool tiles as a whole, and they can be mapped again
  once none of its tiles is still mapped by it. Which tile of its rectangle
  holds which pool tile is the device's choice: Vulkan states no memory order
  for a bind of several blocks. Mappings of one call that stack into a
  rectangle over consecutive pool tiles count as one. `plan_binds` turns the
  changes into as few rectangles as that allows, and every host uses it, so
  `SparseMemoryStats::binds` means the same on each.
- A newly mapped tile is undefined until written. Destroying a texture frees
  its pool tiles for new mappings at once; `VkHost` first takes the texture
  off the memory, in a bind that only later binds wait for, because without
  sparse aliasing two resources may not be bound to one range. A destroyed pool keeps its memory
  until nothing maps into it and earlier work and binds have completed.
- `sparse_memory_stats` reports reserved, bound and pool bytes, the binds
  made and the binds refused.
- `MockHost::with_sparse_textures` models the same rules.

There are two kinds of mapping.

- `update_tile_mappings` is ordered with `submit`: later submissions wait for
  it.
- `update_tile_mappings_fenced` with a `signal` is not. It takes the `wait`
  and `signal` of a submission, and the mappings are in effect from the
  signal's value: until `fence_value` reaches it, no work may access a tile
  the call maps or unmaps unless its submission waits for the value. A caller
  that streams keeps its view on the old levels until then. `MockHost` can
  hold the value back (`hold_tile_binds`), so that a test sees a caller that
  does not wait. Without a `signal` the call is ordered like the first kind.

`VkHost` makes every bind on a thread of its own, because `vkQueueBindSparse`
may block for as long as the driver takes, and a sparse bind is not ordered by
its queue. The jobs carry a timeline semaphore of their own: each waits for the
one before it and for the work submitted before the call that made it, so no
tile loses its memory under that work. No job reaches a submission's wait
before the queue has taken it. The queue is, in this order: a second queue of
the family the host submits to (reserved images stay exclusive to it), a queue
of another family with sparse binding (they are created concurrent over the two,
so that no ownership has to move), or the submission queue itself. On the last,
work submitted after a bind waits behind it whether or not it names the fence;
`VkHost::set_tile_bind_budget` spreads the binds of fenced mappings over
submissions, a number of them each. A second queue changes when work waits,
never what a mapping does.

An unfenced mapping is recorded and issued with everything else recorded before
the next submission, fenced mapping, `wait_idle` or destruction of a texture or
pool. A refused bind is kept and tried again before anything behind it,
returned by whatever needed it in order or waited for its fence, and counted in
`SparseMemoryStats::failed_binds`.

### 4.6 Pipeline binaries: a store the application owns

`set_pipeline_binary_store` (`"pipeline binaries"`, flag `pipeline_binaries`)
hands a host a `PipelineBinaryStore` once, before pipelines are created. From
then on each pipeline is looked up by two things: the driver's pipeline key and
the host's hash of what the create info says. A stored one is created from its
binaries with no pipeline cache and, where the host has the SPIR-V, no shader
module; any other is compiled with capture and saved.

The driver's key should be enough on its own. It is not under the Khronos
validation layer (seen in SDK 1.4.363.0): for `vkGetPipelineKeyKHR` the layer's
copy of a graphics create info drops the colour blend and depth stencil states,
so a plain and a blended pipeline get one key, and a hit by key alone would give
one of them the other's binaries.

A pipeline the store does not give is looked for in three further places, in
order (`vkhost/binary_route.rs`), and the store is told which one gave it
(`PipelineBinaryStore::made`):

1. The binaries the driver's own cache holds, asked by create info. Only where
   the device reports `pipelineBinaryInternalCache` and no validation layer is
   active, since under one the answer could be another pipeline's.
2. The application's old driver cache (`PipelineBinaryStore::old_cache`), with
   creation told to fail instead of compiling. It is read at the first pipeline
   that gets this far and never twice; other creators wait for that load. What it
   gives is stored where step 1 can then answer.
3. A compile. A normal one, whose binaries the driver is then asked for, while
   step 1 may be taken and the driver has held every one so far; else one with
   capture. Only the pipeline that first finds the driver holding nothing is
   compiled twice.

The bytes of binaries the driver held are read and given to the store by a
thread of the host's own; `VkHost::wait_for_pipeline_binaries` waits for it.

A record stays valid while the driver key passed to `open` is unchanged and the
two names above are. No build or revision of the host is in any of them. A host
change gives a pipeline a new name only when it changes that pipeline's create
info, or the content hash itself (`CONTENT_VERSION` in
`vkhost/pipeline_content.rs`, pinned by a test), which costs every stored record
once.

A record the driver refuses is compiled, replaced once and not tried again by
that host; a failed capture leaves the pipeline as usable as before. A create
info the host cannot hash is made without the store and reported through
`PipelineBinaryStore::unreadable`. `VkHost` sets the flag where the device has
`VK_KHR_pipeline_binary` with maintenance5 and does not report
`pipelineBinaryPrefersInternalCache`; its driver's internal cache is left on.
Without a store nothing changes.

## 5. Not modelled yet

Each item below would be a new default method under its own name, or a new
`Features` field. None of them changes a signature in section 3.

- **ExecuteIndirect command signatures** that change root arguments or vertex
  buffers between records (RFC 0002 section 5.4 prefers
  `VK_EXT_device_generated_commands`). They need a command-signature object.
- **Indirect mesh draws** (`DispatchMesh` through `ExecuteIndirect`,
  `vkCmdDrawMeshTasksIndirect*EXT`): designed in
  [RFC 0014](0014-mesh-shaders.md) section 7.5 as `draw_mesh_tasks_indirect`.
- **Pipeline-statistics and binary-occlusion queries**, and predication.
  `QueryKind` is `#[non_exhaustive]`, so a kind can be added; its results
  need their own layout.
- **Reserved depth, multisampled and 3D textures** (section 4.5).
- **Residency feedback** (sampler feedback, `sparseResidency` reads in
  shaders), which belongs with the shader side.

## 6. Proof

There is no device work in this change, so the proof is the crate's tests.

- `tests/growth.rs` calls every default method twice, through
  `Box<dyn HostGpu>` and statically on `MockHost`. Each call uses real
  recording lists, a real indirect-argument buffer address and a real root
  signature, and asserts the capability's exact `Unsupported` name. It then
  closes and submits both lists, which shows a refusal recorded nothing. It
  also checks that `Box<dyn HostGpu>` and `dyn HostGpu` are `Send + Sync`,
  that an `Arc<dyn HostGpu>` refuses on another thread, and that the v0
  pipelines still refuse the new stages.
- `the_required_methods_are_frozen` pins the 63 required names and the 17
  default names. `the_method_scanner_tells_required_from_defaulted` checks
  the scanner on the signature shapes rustfmt produces.
- `tests/forwarding_host.rs` compiles unchanged. Its `Probe` implements only
  the required methods, which shows that a host outside the crate does not
  have to implement the growth.
- Unit tests cover the new types: record sizes against the direct-call
  structs, query-range and tile-pool byte counts without overflow, tile
  regions, mappings, and both `Features` presets reporting no growth.

The conformance suite's 24-case table (12 contract and 12 MockHost-policy
cases at #139; since expanded to 30 cases: 18 contract and 12 mock-policy) is
unchanged here. A V6 slice that implements a capability adds that
capability's cases, and the portable oracle requires either the named
`Unsupported` (flag `false`) or the capability's behaviour (flag `true`).

## 7. Risks

- **A name typo is permanent.** A host checks the capability strings
  exactly, so `tests/growth.rs` asserts each one literally.
- **The data model may be too small.** Section 5 is the escape hatch: a
  missing piece is a new default method, never a change to one of them.
- **A host that sets a flag without overriding the methods** would claim a
  capability and refuse it. The portable conformance cases a V6 slice adds
  catch that.
