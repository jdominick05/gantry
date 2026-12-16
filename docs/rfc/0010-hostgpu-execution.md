# RFC 0010 - `HostGpu` global barriers and memory commands

Status: API types and default methods landed (#186); V6a (`global_barriers`)
landed on `VkHost` (#189), and RFC 0009 indirect execution, queries/timestamps,
and selective depth/stencil clears landed on `VkHost` (#272); V6b
(`memory_commands`) and V6c (`value_waits`) remain unimplemented defaults. It adds four default methods, three capabilities
and three `Features` flags to `HostGpu` under [RFC 0009](0009-hostgpu-api-growth.md)'s
rules, gives VkHost's Vulkan mapping for each, and orders VkHost's work on them
and on RFC 0009's queries, indirect draws and sparse resources. Section 8.1
lists the changes that implement it, one issue each; section 9 is the evidence
each one owes.

## 1. The problem

The G6-a census counted the D3D12.X calls of a real menu run on the D3D12
path, per entry point and in order of first use, and classified each one for
a `HostGpu` route (`MenuRoute` in an external host runtime). The record stays with
the runtime; this RFC keeps only the API names and what the renderer does
with them.

Before its first draw the renderer records, into newly created command lists:

- **Pipeline syncs** (`PipelineSync`): a wait at the top or the bottom of the
  pipe for earlier work, with cache flushes, described by
  `(flags, control, address, size)`. A pipeline sync is the first command the
  renderer records. The D3D12 path maps one to a UAV barrier.
- **Enhanced barrier groups** (`BarrierGroups`): global sync and access
  scopes, not per-resource state transitions.
- **Bottom-of-pipe memory commands**: 32- and 64-bit memory writes
  (`WriteValue32`, `WriteValue64`) and a 64-bit memory wait (`WaitValue64`).

Its frames keep recording barrier groups, memory writes and memory waits
every frame, and a memory copy (`CopyMemoryX`) appears as well. `WaitValue32`
is the 32-bit form of the wait; the census did not see it in the menu, and
section 6 covers it with the same method.

Before the first draw the renderer also creates query heaps
(`CreateQueryHeap`), indirect command signatures (`CreateCommandSignature`)
and a page pool (`RegisterPagePoolX`, released by `UnregisterPagePoolX`). Its
frames issue page-mapping batches (`CopyPageMappingsBatchX`). The menu never
begins, ends or resolves a query and never executes an indirect command.

Two gaps follow:

1. `HostGpu` has no neutral method for an ordering-only barrier, or for
   writing, copying or waiting on memory from a command list. A route run
   therefore stops at the first pipeline sync, before anything is drawn.
2. RFC 0009 already defines indirect draws, queries and timestamps, and
   sparse resources, but `VkHost` implements none of them: each answers its
   default `Unsupported`.

This RFC closes the first gap with new default methods, and orders the work
on the second without changing any RFC 0009 signature.

## 2. Rules

RFC 0009 is followed exactly:

- **No required method changes.** The 63 required methods keep their names
  and signatures, and none is added. `FROZEN_REQUIRED` in `tests/growth.rs`
  is unchanged.
- **A capability is a set of default methods.** Each new method has a default
  body that returns `GpuError::Unsupported` with the capability's stable
  lower-case name, records nothing and changes no state. None of the new
  methods is a destroy.
- **One `Features` flag per capability.** Each capability gets a `bool` that
  is `false` in `Features::default()` and `Features::minimal()`, appended
  after `sparse_resources`. `Features` stays a plain struct, not
  `#[non_exhaustive]`, so `..Features::default()` keeps working in hosts
  outside the crate. A host sets a flag only in the change that overrides the
  group's methods, and a host that reports `false` answers every method of the
  group with the group's name, which is what the defaults do.
- **No in-place signature change.** No RFC 0009 method changes. Where this
  RFC needs another shape it uses a new name; section 8 shows that none of
  RFC 0009's methods needs one for the census.
- **Opting in.** A host that implements a capability overrides every method of
  the group and keeps refusing, with the group's name or a named row of this
  RFC, any part it does not support.

The argument types follow the crate's conventions and add one form, the bit
set:

- `SyncStages` and `MemoryAccess` are bit sets over a private `u32`. A later
  bit is a new associated constant, not a field, so adding one is not a
  signature change. A host checks every bit against the set it maps and
  refuses one it does not map (`Unsupported("global barrier scope")`), so a
  bit added after a host was written is refused, never dropped.
- `GlobalBarrier`, `MemoryCopy`, `ValueWrite` and `ValueWait` are structs with
  public fields and `const` constructors. A field added to one later is a
  signature change, so a later need is a new type and a new method.
- `MemoryValue` (two widths) and `WaitCompare` (the six unsigned comparisons)
  are closed sets and exhaustive enums.

The types live in a new module, `gantry_host_api::execution`. Every new
method takes `&self`, none is generic, and no handle type is added, so the
trait stays object-safe and `Send + Sync`.

## 3. The new capabilities

| Capability | Default methods | `Unsupported` | Flag |
|---|---|---|---|
| Global barriers | `global_barriers` | `"global barriers"` | `global_barriers` |
| Memory commands | `copy_memory`, `write_value` | `"memory commands"` | `memory_commands` |
| Value waits | `wait_value` | `"value waits"` | `value_waits` |

The methods follow RFC 0009's sparse group in `host.rs`, in this order:

```rust
// ── global barriers (RFC 0010) ───────────────────────────────────────────

/// Order the work recorded before this call against the work recorded after
/// it, for the whole device rather than one resource. Requires
/// `Features::global_barriers`.
fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
    let _ = (list, barriers);
    Err(crate::GpuError::Unsupported("global barriers"))
}

// ── memory commands (RFC 0010) ───────────────────────────────────────────

/// Copy `copy.size` bytes between two GPU addresses once every earlier
/// command on the list has finished. Requires `Features::memory_commands`.
fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
    let _ = (list, copy);
    Err(crate::GpuError::Unsupported("memory commands"))
}

/// Write a 32- or 64-bit value to a GPU address once every earlier command
/// on the list has finished. Requires `Features::memory_commands`.
fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
    let _ = (list, write);
    Err(crate::GpuError::Unsupported("memory commands"))
}

// ── value waits (RFC 0010) ───────────────────────────────────────────────

/// Hold every command recorded after this call until the value at
/// `wait.address` compares true. Requires `Features::value_waits`.
fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
    let _ = (list, wait);
    Err(crate::GpuError::Unsupported("value waits"))
}
```

```rust
// Features, after `sparse_resources`:
/// `global_barriers` ("global barriers").
pub global_barriers: bool,
/// `copy_memory` and `write_value` ("memory commands").
pub memory_commands: bool,
/// `wait_value` ("value waits").
pub value_waits: bool,
```

Three capabilities, not one, because each costs a host something different.
A global barrier is one Vulkan call. A memory command is a barrier and a
transfer. A value wait has no device-side form on Vulkan or on a PC D3D12
device and needs a submission split (section 6). A host can carry the first
two long before the third, and the route needs the first one first.

The pipeline sync is not a fourth method: it is a `GlobalBarrier` shape
(section 4.3). A wait for a host fence is not a method at all: it is a
submission boundary (section 6.3).

## 4. Global barriers

### 4.1 Types

```rust
pub struct SyncStages(u32);
// NONE, INDIRECT, INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL,
// RENDER_TARGET, COMPUTE_SHADING, COPY, ALL

pub struct MemoryAccess(u32);
// NONE, INDIRECT_READ, INDEX_READ, VERTEX_READ, CONSTANT_READ, SHADER_READ,
// SHADER_WRITE, RENDER_TARGET_READ, RENDER_TARGET_WRITE, DEPTH_STENCIL_READ,
// DEPTH_STENCIL_WRITE, COPY_READ, COPY_WRITE, ANY_READ, ANY_WRITE

pub struct GlobalBarrier {
    pub before: SyncStages,
    pub before_access: MemoryAccess,
    pub after: SyncStages,
    pub after_access: MemoryAccess,
}

impl GlobalBarrier {
    /// Every earlier command, every write -> every later command, every access.
    pub const FULL: Self = Self {
        before: SyncStages::ALL,
        before_access: MemoryAccess::ANY_WRITE,
        after: SyncStages::ALL,
        after_access: MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
    };
    pub const fn new(
        before: SyncStages,
        before_access: MemoryAccess,
        after: SyncStages,
        after_access: MemoryAccess,
    ) -> Self;
    /// `before` or `after` is `NONE`: the barrier orders nothing.
    pub const fn is_noop(&self) -> bool;
    /// Section 4.5 rows 5 and 6, with their strings.
    pub fn check(&self, kind: CommandListKind) -> GpuResult<()>;
}
```

Both bit sets derive `Clone, Copy, Debug, Default, PartialEq, Eq, Hash`
(the default is `NONE`) and have `const fn bits`, `union`, `contains` and
`is_empty`, plus `BitOr`. `SyncStages::ALL` is its own bit and means every
command, including work no other bit names; it is not the union of the other
bits. `ANY_READ` and `ANY_WRITE` are likewise their own bits: every read and
every write. What each bit covers is the Vulkan and D3D12 columns of section
4.6.

### 4.2 Semantics

`global_barriers(list, barriers)` records each element as one dependency:

- Every command recorded on `list` before the call finishes its `before`
  stages before any command recorded after the call starts an `after` stage.
- The `before_access` writes of those earlier commands are made available,
  then visible to the `after_access` of the later commands.
- Read bits in `before_access` add nothing beyond the execution dependency (a
  write after a read needs no memory dependency) and are accepted.
- The elements of one call are independent; the call orders the union of its
  elements. An empty slice records nothing, and an element whose `before` or
  `after` is `NONE` orders nothing and records nothing once `check` accepts
  it.
- No resource changes state. A global barrier is never a layout transition;
  that stays the required `barriers`.

Ordering across lists and submissions is not this method's job; it is each
host's submission rule (VkHost ends every list with a full visibility
barrier).

### 4.3 The pipeline sync is a `GlobalBarrier` shape

**Decision:** a pipeline sync, whatever its top- or bottom-of-pipe selection,
cache-control bits and address range, is
`global_barriers(list, &[GlobalBarrier::FULL])`. There is no pipeline-sync
method.

- `FULL` waits for every earlier command to finish every stage and makes
  every write available and visible to every later access, indirect-argument
  and index reads included. Each combination of a top- or bottom-of-pipe wait
  with cache flushes or invalidations orders less than that, so `FULL` is a
  sound superset of each.
- Neither target API has the console's knobs. Vulkan has no cache-control
  call; its availability and visibility operations stand for all of them. A
  PC D3D12 device's enhanced barriers express ordering as the same sync and
  access scopes `GlobalBarrier` has. A pipeline-sync method would carry
  fields no host could use.
- The `(address, size)` range bounds a cache flush. A global memory barrier
  covers every address, so widening the range to the whole device is sound;
  only the cost grows.
- The cost is over-synchronisation: each pipeline sync drains the whole GPU
  on VkHost. If a measurement shows that matters, the route narrows the
  scopes it derives from the flags (a compute-only wait becomes
  `before: COMPUTE_SHADING`) through the same method, with no API change.

The route decodes `flags` and `control` only to refuse a bit it cannot
classify as a wait or a cache action. That refusal is the external host
runtime's, under its own name.

### 4.4 Enhanced barrier groups

The groups the census shows are global groups, and `global_barriers` takes
them directly: one global barrier is one `GlobalBarrier`, and one
`BarrierGroups` call is one `global_barriers` call whose slice holds every
global barrier of every group. The other two group kinds are route decisions,
each with a sound mapping:

- A buffer barrier (sync and access on one buffer range) widens to the same
  `GlobalBarrier`: a global memory barrier covers every range.
- A texture barrier whose layout does not change widens the same way.
- A texture barrier whose layout changes is a transition. The route maps the
  two layouts to `ResourceState`s and calls the required `barriers`, or
  refuses by name when no state matches.

The barriers of one D3D12 call are unordered among themselves, so splitting
one call into a `barriers` call and a `global_barriers` call orders at least
as much as the original.

The route's sync and access translation is the inverse of section 4.6's D3D12
columns. `DRAW`, `ALL_SHADING` and `NON_PIXEL_SHADING` are the unions of their
parts, `COMMON` access is `ANY_READ` plus `ANY_WRITE`, and `NO_ACCESS` is
`NONE`. A sync or access bit with no neutral counterpart widens to `ALL`, or
to `ANY_READ`/`ANY_WRITE`: a wider scope only ever orders more, so widening is
always sound.

### 4.5 Refusals

Checked in this order, before anything is recorded. "Every host" means every
host that implements the capability; `MockHost` implements none (section 9).

| # | Case | Error | Host |
|---|---|---|---|
| 1 | unknown or stale `list` | `InvalidHandle` | every host |
| 2 | `list` is not recording | `InvalidArgument("command list is not recording")` | every host |
| 3 | a non-empty slice inside an open render pass | `Unsupported("barrier inside a render pass")` | every host |
| 4 | a stage or access bit the host does not map | `Unsupported("global barrier scope")` | every host |
| 5 | on a `Compute` list, a stage other than `INDIRECT`, `COMPUTE_SHADING`, `COPY` or `ALL`; on a `Copy` list, a stage other than `COPY` or `ALL` | `InvalidArgument("command list kind does not allow this")` | every host |
| 6 | an access its side's stages cannot perform (table below) | `InvalidArgument("global barrier access outside its stages")` | every host |

Rows 5 and 6 are `GlobalBarrier::check`, so every host returns the same
strings. Row 3 is VkHost's existing resource-barrier row with the same words:
inside a rendering instance Vulkan allows only framebuffer-local
dependencies, and VkHost has no local-read support.

An access is allowed when the stages on its side include one of:

| Access | Stages |
|---|---|
| `INDIRECT_READ` | `INDIRECT`, `ALL` |
| `INDEX_READ` | `INDEX_INPUT`, `ALL` |
| `VERTEX_READ` | `VERTEX_SHADING`, `ALL` |
| `CONSTANT_READ`, `SHADER_READ`, `SHADER_WRITE` | `VERTEX_SHADING`, `PIXEL_SHADING`, `COMPUTE_SHADING`, `ALL` |
| `RENDER_TARGET_READ`, `RENDER_TARGET_WRITE` | `RENDER_TARGET`, `ALL` |
| `DEPTH_STENCIL_READ`, `DEPTH_STENCIL_WRITE` | `DEPTH_STENCIL`, `ALL` |
| `COPY_READ`, `COPY_WRITE` | `COPY`, `ALL` |
| `ANY_READ`, `ANY_WRITE` | any stage |

So any access with `NONE` stages is refused. This is Vulkan's rule that every
access bit must be supported by a stage in the same mask, stated on the
neutral bits, so a host never records a barrier the validation layer rejects.

### 4.6 VkHost mapping

One `vkCmdPipelineBarrier2` per call, with one `VkMemoryBarrier2` per element
that is not a no-op; nothing at all when every element is a no-op. Each mask
is the OR of its bits' rows.

| `SyncStages` | `VK_PIPELINE_STAGE_2_*` | D3D12 `D3D12_BARRIER_SYNC_*` |
|---|---|---|
| `INDIRECT` | `DRAW_INDIRECT` | `EXECUTE_INDIRECT` (= `PREDICATION`) |
| `INDEX_INPUT` | `INDEX_INPUT` | `INDEX_INPUT` |
| `VERTEX_SHADING` | `VERTEX_ATTRIBUTE_INPUT`, `PRE_RASTERIZATION_SHADERS` | `VERTEX_SHADING` |
| `PIXEL_SHADING` | `FRAGMENT_SHADER` | `PIXEL_SHADING` |
| `DEPTH_STENCIL` | `EARLY_FRAGMENT_TESTS`, `LATE_FRAGMENT_TESTS` | `DEPTH_STENCIL` |
| `RENDER_TARGET` | `COLOR_ATTACHMENT_OUTPUT` | `RENDER_TARGET` |
| `COMPUTE_SHADING` | `COMPUTE_SHADER` | `COMPUTE_SHADING` |
| `COPY` | `ALL_TRANSFER` | `COPY`, `RESOLVE` |
| `ALL` | `ALL_COMMANDS` | `ALL` |
| `NONE` | `NONE` (the element is skipped) | `NONE` |

| `MemoryAccess` | `VK_ACCESS_2_*` | D3D12 `D3D12_BARRIER_ACCESS_*` |
|---|---|---|
| `INDIRECT_READ` | `INDIRECT_COMMAND_READ` | `INDIRECT_ARGUMENT` (= `PREDICATION`) |
| `INDEX_READ` | `INDEX_READ` | `INDEX_BUFFER` |
| `VERTEX_READ` | `VERTEX_ATTRIBUTE_READ` | `VERTEX_BUFFER` |
| `CONSTANT_READ` | `UNIFORM_READ`, `SHADER_STORAGE_READ` | `CONSTANT_BUFFER` |
| `SHADER_READ` | `SHADER_SAMPLED_READ`, `SHADER_STORAGE_READ` | `SHADER_RESOURCE`; the read half of `UNORDERED_ACCESS` |
| `SHADER_WRITE` | `SHADER_STORAGE_WRITE` | the write half of `UNORDERED_ACCESS` |
| `RENDER_TARGET_READ` | `COLOR_ATTACHMENT_READ` | `RENDER_TARGET` (with `_WRITE`) |
| `RENDER_TARGET_WRITE` | `COLOR_ATTACHMENT_WRITE` | `RENDER_TARGET` (with `_READ`) |
| `DEPTH_STENCIL_READ` | `DEPTH_STENCIL_ATTACHMENT_READ` | `DEPTH_STENCIL_READ` |
| `DEPTH_STENCIL_WRITE` | `DEPTH_STENCIL_ATTACHMENT_READ`, `DEPTH_STENCIL_ATTACHMENT_WRITE` | `DEPTH_STENCIL_WRITE` |
| `COPY_READ` | `TRANSFER_READ` | `COPY_SOURCE`, `RESOLVE_SOURCE` |
| `COPY_WRITE` | `TRANSFER_WRITE` | `COPY_DEST`, `RESOLVE_DEST` |
| `ANY_READ` | `MEMORY_READ` | the read half of `COMMON` |
| `ANY_WRITE` | `MEMORY_WRITE` | the write half of `COMMON` |
| `NONE` | `NONE` | `NO_ACCESS` |

`CONSTANT_READ` and `SHADER_READ` include `SHADER_STORAGE_READ` because a
translated shader reads every buffer, constant buffers included, through a
physical storage buffer address (RFC 0004, RFC 0008), and Vulkan counts a
physical storage buffer access as a storage access. `SHADER_SAMPLED_READ` is
RFC 0005's texture set.

`GlobalBarrier::FULL` is therefore one `VkMemoryBarrier2` with
`srcStageMask = ALL_COMMANDS`, `srcAccessMask = MEMORY_WRITE`,
`dstStageMask = ALL_COMMANDS`, `dstAccessMask = MEMORY_READ | MEMORY_WRITE`:
VkHost's end-of-list barrier without the host stage. Every stage and access
above is core Vulkan 1.3 with `synchronization2`, which VkHost already
requires.

## 5. Memory commands

### 5.1 Types

```rust
pub enum MemoryValue {
    U32(u32),
    U64(u64),
}
// const fn bytes(self) -> u64 (4 or 8); stored little-endian.

pub struct MemoryCopy {
    pub src: GpuAddress,
    pub dst: GpuAddress,
    pub size: u64,
}
// const fn new(src, dst, size); const fn overlaps(&self) -> bool (the two
// address ranges intersect; saturating ends).

pub struct ValueWrite {
    pub address: GpuAddress,
    pub value: MemoryValue,
}
// const fn new(address, value).
```

Operands are `GpuAddress`es, as RFC 0009 section 4.1 decided for indirect
arguments: a translated command stream holds addresses, and a host maps an
address to the buffer that contains it plus an offset. Live buffers' address
ranges never overlap, so an address names at most one live buffer, and two
ranges that overlap are in the same buffer.

### 5.2 Semantics

- **Bottom of the pipe.** A memory command starts only after every command
  recorded before it on the list has finished, and it sees their writes. That
  is the console's bottom-of-pipe meaning, and it is what the renderer relies
  on when it writes a value after the work the value marks. Consecutive memory
  commands therefore run in record order.
- **Later work is not held.** A command recorded after a memory command is not
  ordered after it. A later reader of the destination needs a barrier whose
  first scope covers the write: `global_barriers` with `before: COPY` and
  `before_access: COPY_WRITE` (or `FULL`), or a `barriers` transition from
  `CopyDest`. This is `copy_buffer`'s rule.
- **CPU visibility.** The CPU sees the bytes after a fence wait on a signal of
  the same or a later submission, as for every other write. Reading a mapped
  range while the submission runs gives no guarantee.
- **Width.** `write_value` writes exactly 4 or 8 little-endian bytes. An
  8-byte write is not promised to be single-copy atomic, because neither a
  Vulkan transfer nor a PC D3D12 immediate write is. Every reader the API
  orders (a later command behind a barrier, `wait_value`, the CPU after a
  fence) reads it after it has finished, so only an unordered reader could
  see a torn value.
- **Copies.** `copy_memory` copies `size` bytes; the ranges must not overlap.
  A move inside one buffer that needs memmove semantics is two copies through
  a scratch buffer, which the caller records.

Ordering more than this is sound: a console `CopyMemoryX` that would not have
waited for earlier work waits anyway when it is mapped here.

### 5.3 VkHost mapping

Before each memory command VkHost records one memory barrier:
`src ALL_COMMANDS / MEMORY_WRITE -> dst ALL_TRANSFER / TRANSFER_READ, TRANSFER_WRITE`.
Its second scope is transfer work only, so later draws and dispatches are not
held by it: the bottom-of-pipe meaning and no more.

- `copy_memory` is one `vkCmdCopyBuffer` with one
  `VkBufferCopy { srcOffset, dstOffset, size }`, through
  `command::record_buffer_copy`, the recorder `copy_buffer` uses. A buffer
  copy on a graphics or compute queue has no offset or size alignment rule,
  so arbitrary byte ranges need no compute shader. A shader copy is rejected:
  it would add a pipeline and a storage-access barrier for no range a buffer
  copy cannot do. Overlap is refused, as Vulkan requires, not emulated.
- `write_value` is one `vkCmdUpdateBuffer(buffer, offset, 4 or 8, bytes)`
  with `value`'s little-endian bytes. `vkCmdUpdateBuffer` is a transfer for
  synchronization, so `ALL_TRANSFER` / `TRANSFER_WRITE` is its scope.
- Both mark the buffers they name as used by the list, as copies do, so
  destroying one answers `InvalidHandle` for the rest of the recording.
- VkHost finds a buffer by address in an ordered map from start address to
  buffer id that `BufferTable` keeps at create and destroy: the greatest start
  at or below the address, then a containment check.

The `vkCmdUpdateBuffer` rules, and what makes each one hold:

| Vulkan rule | Holds because |
|---|---|
| outside a render pass instance | row 3 of section 5.4 |
| `dstOffset` a multiple of 4 | the address is aligned to the value's width (section 5.4, `write_value` row 1) and every VkHost buffer address is a multiple of 4 |
| `dataSize` greater than 0, a multiple of 4, at most 65536 | it is 4 or 8 |
| `dstOffset + dataSize` at most the buffer size | `write_value` row 4 |
| `TRANSFER_DST` usage | `write_value` row 3: `copy_dest` is `TRANSFER_DST` (`vkhost::buffer_usage`) |

`vkCmdCopyBuffer`'s: `size > 0` and both ranges inside their buffers, the
`TRANSFER_SRC` and `TRANSFER_DST` usages, and no overlap are `copy_memory`
rows 2-7.

### 5.4 Refusals

Checked in this order, before anything is recorded. The buffer rows reuse
`copy_buffer`'s strings and categories (`vkhost::commands::check_copy`), and
every row is shared by every host that implements memory commands.

Both methods first:

| # | Case | Error |
|---|---|---|
| 1 | unknown or stale `list` | `InvalidHandle` |
| 2 | `list` is not recording | `InvalidArgument("command list is not recording")` |
| 3 | inside an open render pass | `InvalidArgument("transfer inside a render pass")` |

Then `write_value`:

| # | Case | Error |
|---|---|---|
| 1 | `address` is not a multiple of the value's width (4 or 8) | `InvalidArgument("memory value alignment")` |
| 2 | `address` is in no live buffer of this host | `InvalidArgument("address is not in a buffer")` |
| 3 | that buffer lacks `copy_dest` | `InvalidArgument("destination buffer is not a copy destination")` |
| 4 | the value leaves the buffer | `OutOfRange` |

Then `copy_memory`:

| # | Case | Error |
|---|---|---|
| 1 | `src` is in no live buffer | `InvalidArgument("address is not in a buffer")` |
| 2 | that buffer lacks `copy_source` | `InvalidArgument("source buffer is not a copy source")` |
| 3 | `size` is 0, or `src + size` wraps or leaves the buffer | `OutOfRange` |
| 4 | `dst` is in no live buffer | `InvalidArgument("address is not in a buffer")` |
| 5 | that buffer lacks `copy_dest` | `InvalidArgument("destination buffer is not a copy destination")` |
| 6 | `dst + size` wraps or leaves the buffer | `OutOfRange` |
| 7 | the ranges overlap (`MemoryCopy::overlaps`) | `InvalidArgument("overlapping buffer copy")` |

A range that would span two buffers is refused by row 3 or 6. The route
splits a title range that its mirroring placed in several buffers into one
copy per buffer.

## 6. Value waits

### 6.1 Types and semantics

```rust
pub enum WaitCompare {
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

pub struct ValueWait {
    pub address: GpuAddress,
    /// The width and the reference value.
    pub value: MemoryValue,
    pub compare: WaitCompare,
    /// Applied to the memory value, not to the reference.
    pub mask: u64,
}

impl ValueWait {
    /// The mask is every bit of the value's width.
    pub const fn new(address: GpuAddress, value: MemoryValue, compare: WaitCompare) -> Self;
    pub const fn with_mask(self, mask: u64) -> Self;
    /// `(memory & mask) <compare> value`, unsigned, at the value's width.
    pub const fn holds(&self, memory: u64) -> bool;
}
```

`wait_value(list, wait)` holds every command recorded after it on the list
until the value at `wait.address`, read at the value's width as an unsigned
little-endian integer and masked, compares true against `wait.value`. A
`U32` wait reads 4 bytes and its mask must fit in 32 bits. `ValueWait::holds`
is the one definition of the comparison that every host evaluates.

Like a memory command, a wait is at the bottom of the pipe: it is evaluated
after every earlier command on the list has finished, so it sees a value an
earlier command wrote.

### 6.2 Vulkan has no device-side memory wait

Neither Vulkan nor a PC D3D12 device can make a queue wait for an arbitrary
memory value. A shader or a command that polls memory on the GPU would hold
the queue for as long as the value is wrong, with nothing to end the loop but
a device loss; this RFC forbids that. Two sound strategies remain, and a host
uses the one that applies:

1. The value is a host fence's: a timeline-semaphore wait at a submission
   boundary (section 6.3).
2. The value is in host-visible memory: split the submission at the wait and
   evaluate it on the host (section 6.4).

Neither applies to a value in device memory or to a wait inside a render
pass, and VkHost refuses both by name (section 6.5).

### 6.3 A host fence is a submission boundary

`HostGpu` fences have no address, so a `wait_value` address is never a host
fence. When the renderer waits for, or writes, a value the route knows to be a
D3D12.X fence's (a D3D12.X fence exposes its value's GPU address), the route
calls neither `wait_value` nor `write_value`. It ends the host list at that
point and carries the wait or the signal on a submission:

- a wait with `GreaterOrEqual` and a full mask is
  `SubmitDesc::waiting_on(fence, value)` on the submission of the list that
  follows;
- a write is `SubmitDesc::signalling(fence, value)` on the submission of the
  list that ends there.

On VkHost those are the existing timeline-semaphore wait and signal in
`vkQueueSubmit2`, which are GPU-side and sound: `submit` already refuses a
wait for a value no submission has scheduled
(`"submission waits on a value that was never signalled"`), so a queue never
waits for a signal that cannot come.

This needs no new method; the route already does the same for the queue's
`Wait` and for a standalone `Signal`. Commands after the boundary go into a
new host list, so the route records the pipeline, root arguments, viewports
and scissors into it again, and its fence write-back keeps the title's copy
of the value. A fence wait with another comparison or a mask has no timeline
meaning: the route uses `wait_value` on the fence value's host-visible mirror,
or refuses by name.

### 6.4 A value in host-visible memory: the held tail (VkHost)

**Recording.** `wait_value` runs its refusals (section 6.5), marks the target
buffer as used by the list, ends the list's current command buffer with
VkHost's end-of-list visibility barrier and starts a new primary command
buffer from the list's pool. A list becomes a sequence of segments. The new
segment begins by recording the list's state again: the bound pipeline, the
whole root block from the list's shadow (RFC 0008 section 7.2), and the last
viewports and scissors, which the list now keeps. A split is therefore
invisible to later commands. Descriptor-buffer binds and vertex and index
bindings need nothing, because each draw or dispatch records them.

**Submission.** `submit` first runs every refusal it runs today, so a refusal
stays synchronous and changes nothing. It then cuts the submission at each
recorded wait into batches. The batches before the first wait go to
`vkQueueSubmit2` at once. The rest, from the first wait on, together with the
caller's signal and the host-timeline signal, becomes VkHost's **held tail**.
While the tail is not empty, every later queue submission is appended to it
in call order, the caller's and VkHost's own alike (a texture's initial
transition, acquire's semaphore wait, present's signal), so nothing overtakes
a held wait. For the plan's fence rules a signal in the tail counts as
scheduled.

Host-timeline values are reserved when a batch is planned, in submission
order, so they stay monotonic whatever is held. A reserved value is not
committed: the project's invariant (a timeline value is committed only after its
`vkQueueSubmit2` succeeds) still holds, and VkHost's own checks against a
reserved value (`begin`'s reuse check, retirement) treat it as not yet
reached. If `vkQueueSubmit2` fails at release, the caller's `submit` has
already returned, so VkHost is lost: it discards the tail, and every later
`submit`, `wait_fence` and `wait_idle` returns `DeviceLost`.

**Release.** The wait at the head of the tail is evaluated when both hold:

- the host timeline has reached the batch before the wait, so every earlier
  command has finished and its writes are visible to the host (each segment
  ends with the visibility barrier, which includes `HOST_READ`, and Upload and
  Readback memory are host-coherent);
- no `MappedRange` of the target buffer is live.

Evaluation reads 4 or 8 bytes through the buffer's host mapping and applies
`ValueWait::holds`. True: VkHost submits the tail up to its next wait and
evaluates that one the same way. False: it waits for the next evaluation
point. At that moment nothing behind the wait runs on the GPU, every earlier
command has finished and no CPU mapping is live, so the read races no writer,
and the only thing that can still change the value is a CPU write that
`unmap_buffer` makes visible. `HostGpu` already defines `unmap_buffer` as the
point where mapped writes reach the device. The evaluation points are
therefore:

1. the host timeline reaching the batch before the wait (`submit` evaluates at
   once when that work has already finished);
2. every `unmap_buffer` of a range of the target buffer.

One release thread per VkHost, started with the first held tail, does the
evaluation. It blocks on `vkWaitSemaphores` for the host timeline in bounded
slices, so `Drop` can stop it, and on a condition variable that
`unmap_buffer` signals. It submits under the submission lock, so the existing
lock order (submission, buffer, texture) holds, and `unmap_buffer` only
signals. Nothing polls in a loop on the CPU, and nothing waits on the GPU.

**Host operations the queue orders:**

| Operation | While a tail is held |
|---|---|
| `submit` | appended; never blocks (the trait's rule) |
| `present` | appended: its signalling submission and `vkQueuePresentKHR` run at release. It returns `Ok(PresentResult::default())` at once, and an out-of-date, suboptimal or lost result is reported by the next `acquire_next_image` of that swapchain |
| `acquire_next_image` | if the swapchain's previous present is still in the tail, waits for it within its own `timeout_ns` (`Timeout` otherwise), because VkHost acquires one image at a time; then `vkAcquireNextImageKHR` runs at once and its semaphore-wait submission is appended |
| `create_texture` | its initial-transition submission is appended |
| `wait_idle`, `resize_swapchain`, `destroy_swapchain` | wait for the tail to drain, then for the device, as they wait for the device today |
| `fence_value`, `wait_fence` | unchanged: a fence value the tail will signal is not reached yet, and a timed wait returns `Timeout` |
| `begin_command_list` on a held list | `Fresh`: the old pool is retired against the list's reserved value |
| `Drop` | stops the release thread and discards the tail (nothing in it reached the GPU), then waits for the device and releases as today |

`update_tile_mappings` (section 8) is a queue operation too, and is appended
the same way once VkHost implements it.

A host-specific `VkHost::held_value_wait() -> Option<ValueWait>` reports the
wait at the head of the tail, so a caller whose fence wait times out can name
what it is held on.

**Why this is sound.** No command after a wait reaches the GPU before the
host has observed the comparison true with every earlier command finished.
That orders at least as much as the console's wait, which lets later commands
start once the comparison holds whether or not earlier ones have finished.
Waiting for earlier work as well adds latency, never a deadlock, because no
earlier command waits for a later one: a GPU-side fence wait must name a
signal that is already scheduled, and a value wait earlier in the tail is
evaluated first.

### 6.5 Refusals and limits

Checked in this order, before anything is recorded:

| # | Case | Error |
|---|---|---|
| 1 | unknown or stale `list` | `InvalidHandle` |
| 2 | `list` is not recording | `InvalidArgument("command list is not recording")` |
| 3 | inside an open render pass | `Unsupported("value wait inside a render pass")` |
| 4 | `address` is not a multiple of the width | `InvalidArgument("memory value alignment")` |
| 5 | a `U32` wait whose mask has a bit above bit 31 | `InvalidArgument("value wait mask")` |
| 6 | `address` is in no live buffer | `InvalidArgument("address is not in a buffer")` |
| 7 | the value leaves the buffer | `OutOfRange` |
| 8 | the buffer's memory is `MemoryClass::Device` | `Unsupported("value wait on device memory")` |

Rows 1, 2 and 4-7 are shared by every host that implements value waits. Rows
3 and 8 belong to every host without a device-side memory wait, which is
every host this RFC knows. They are where neither strategy is sound:

- **Inside a render pass** the split would suspend the rendering instance in
  one batch and resume it in another with a host decision in between. Vulkan
  requires a suspended instance to resume in the same batch with nothing
  between.
- **In device memory** the value can change only through GPU work, and every
  GPU command behind the wait is held. Reading it would need a copy to host
  memory at the split, and a false comparison would then be a wait nothing
  can satisfy, known only after `submit` had returned. Refusing at record time
  keeps the failure synchronous and named. A later VkHost change can lift the
  row with a readback slot at each split, without an API change.

Limits that are not refusals, because no host can detect them when the call
is made:

- **One submission order.** `HostGpu` has one submission stream. A wait that
  only work submitted after it can satisfy (on the console, another queue's
  work) is never satisfied, because that work is held behind it. The route
  submits a cross-queue writer before the waiter, or refuses that wait by
  name; several submission streams are a later RFC.
- **A wait nobody satisfies** holds the tail, as it would hold the console's
  queue: nothing is on the GPU, a timed fence wait returns `Timeout`, and
  `held_value_wait` names the wait. `wait_idle`, `resize_swapchain` and
  `destroy_swapchain` wait for the tail, so a caller must not call them while
  a wait that only it can satisfy is held.
- **CPU writes count at `unmap_buffer`.** A value written through a range that
  stays mapped is not seen until the range is unmapped, as the `unmap_buffer`
  contract already says for every device read.

So, for the route: a value the renderer waits on is mirrored in host-visible
memory and written from the CPU by map, write and unmap.

## 7. D3D12.X call, neutral method, Vulkan

| D3D12.X | `HostGpu` | VkHost |
|---|---|---|
| `PipelineSync`, any top/bottom selection, cache control and range | `global_barriers(list, &[GlobalBarrier::FULL])` | `vkCmdPipelineBarrier2`, one `VkMemoryBarrier2`: `ALL_COMMANDS` / `MEMORY_WRITE` -> `ALL_COMMANDS` / `MEMORY_READ`, `MEMORY_WRITE` |
| `BarrierGroups`, global group | `global_barriers`, one element per barrier | `vkCmdPipelineBarrier2`, one `VkMemoryBarrier2` per element, masks from section 4.6 |
| `BarrierGroups`, buffer group, or texture group whose layout does not change | widened into the same `global_barriers` call | the same |
| `BarrierGroups`, texture group whose layout changes | the required `barriers`, layouts mapped to `ResourceState` | `Barriers::transition_window` (existing) |
| `CopyMemoryX(dst, src, size)` | `copy_memory(list, MemoryCopy::new(src, dst, size))` | `ALL_COMMANDS` / `MEMORY_WRITE` -> `ALL_TRANSFER` / `TRANSFER_READ`, `TRANSFER_WRITE`; `vkCmdCopyBuffer`, one region |
| `WriteValue32(address, value)` | `write_value(list, ValueWrite::new(address, MemoryValue::U32(value)))` | the same barrier; `vkCmdUpdateBuffer`, 4 bytes |
| `WriteValue64(address, value)` | `write_value(list, ValueWrite::new(address, MemoryValue::U64(value)))` | the same barrier; `vkCmdUpdateBuffer`, 8 bytes |
| `WaitValue32`/`WaitValue64` on host-visible memory | `wait_value(list, ValueWait::new(address, value, compare).with_mask(mask))` | segment split ending in the visibility barrier; held tail; host evaluation (section 6.4) |
| `WriteValue64` to a fence's value address | the host list ends; its submission is `signalling(fence, value)` | `VkSemaphoreSubmitInfo` signal on the fence's timeline semaphore |
| `WaitValue64` on a fence's value address, `>=`, full mask | the host list ends; the next submission is `waiting_on(fence, value)` | `VkSemaphoreSubmitInfo` wait on the fence's timeline semaphore |
| `WaitValue32`/`WaitValue64` on device memory, or inside a render pass | `wait_value` refuses | `Unsupported("value wait on device memory")` / `Unsupported("value wait inside a render pass")` |
| `RegisterPagePoolX` | `create_tile_pool` (RFC 0009) | `VkDeviceMemory` (V6f) |
| `UnregisterPagePoolX` | `destroy_tile_pool` (RFC 0009) | freed once the submissions that used it complete |
| `CopyPageMappingsBatchX` | `update_tile_mappings` (RFC 0009), built from the mappings the route made | `vkQueueBindSparse` on the host timeline |
| `CreateQueryHeap` | a route object until first use, then `create_query_heap` (RFC 0009) | `VkQueryPool` (V6d) |
| `CreateCommandSignature` | a route object; `ExecuteIndirect` of one draw, indexed-draw or dispatch record is RFC 0009's indirect method | `vkCmdDrawIndirect*`, `vkCmdDrawIndexedIndirect*`, `vkCmdDispatchIndirect` (V6e); a `DispatchMesh` record is [RFC 0014](0014-mesh-shaders.md)'s `draw_mesh_tasks_indirect` |

The route maps the D3D12.X wait's comparison function to `WaitCompare`; a
function it does not know is the route's named refusal.

## 8. RFC 0009's groups

Indirect draws, queries and timestamps, mesh shaders and sparse resources keep
their RFC 0009 signatures. None needs a new method for the census:

- `CopyPageMappingsBatchX` applies a batch of page mappings copied from
  mappings that already exist. The route made every existing mapping through
  `update_tile_mappings`, so it knows each resource's mapping table on the
  CPU and replays the batch as `update_tile_mappings` calls. No copy-mappings
  method is needed.
- Query heaps and command signatures are created at boot and not used in the
  menu (section 8.2).

### 8.1 Order

Each step is one issue with its proof (section 9):

1. **The API change** (`gantry-host-api` only, no device): section 3's
   methods, the types of sections 4-6, the three flags, and the tests of
   section 9.1.
2. **V6a global barriers** on VkHost. Landed (#189): `vkhost/execution.rs`
   (the device-free plan: refusal rows 3-6 in order, then section 4.6's
   tables), `Features::global_barriers`, the section 9.2 readbacks in
   `resources --vkhost`, and the first of section 9.1's three conformance
   cases, `global_barriers_follow_their_flag`, which section 9.1 listed for
   the API change but #186 did not add: it asserts the refusal branch with the
   flag false and the behaviour branch with it true, and the table now has 25
   cases, 13 of them contract cases. The other two cases arrive with V6b and
   V6c.
3. **V6b memory commands** on VkHost.
4. **V6c value waits** on VkHost (the held tail), with trace schema 2.
5. **V6d queries and timestamps** (RFC 0009) on VkHost.
6. **V6e indirect draws** (RFC 0009) on VkHost.
7. **V6f sparse resources** (RFC 0009) on VkHost, last.

The execution and memory groups come first because the renderer records them
before its first draw and in every frame. Queries and indirect draws come next
because the renderer creates their objects at boot. Sparse resources come
last: their Vulkan path is the largest (a sparse-binding queue, feature
checks, and its own queue-ordered path into the held tail), and the route can
decide how to back the menu's page pool without them. Mesh shaders are not on
the census path and come after V6f. [RFC 0014](0014-mesh-shaders.md)
since found them to be 35.0% of the census's records, and gives
them their own slice order (H1-H4, S8a-S8d), which this order does not
change: V6f's place stays, and the mesh host work follows it only because
the two share no code.

### 8.2 Objects the renderer creates but the menu never uses

Accepting `CreateQueryHeap` and `CreateCommandSignature` as CPU-side objects
in the route and refusing by name at first use (`BeginQuery`, `EndQuery`,
`ResolveQueryData`, an `ExecuteIndirect` the host cannot carry) is an
external host runtime decision, not a `HostGpu` capability, and nothing in
`HostGpu` changes for it.
Once a host sets `queries` or `indirect_draws`, the route creates the host
object at first use, as it already defers host command lists. A signature
that changes root arguments or vertex buffers between records stays refused
until RFC 0009 section 5's command-signature growth. Whether the menu's page
pool is backed by ordinary memory in the route or waits for V6f is likewise a
route decision.

## 9. Tests and evidence

### 9.1 The API change

- `src/execution.rs` with unit tests: the bit sets (`bits`, `union`,
  `contains`, `is_empty`, `BitOr`, `FULL`'s bits); `GlobalBarrier::check` with
  every row asserted by its string and in order (kind before access), and the
  compatibility table exhaustively, every access bit against every stage bit
  on both sides; `is_noop`; `MemoryCopy::overlaps` on adjacent, identical,
  contained and wrapping ranges; `MemoryValue::bytes`; `ValueWait::holds` for
  every comparison at both widths, with and without a mask, at 0 and at the
  width's maximum.
- `host.rs`: the four default methods after the sparse group, and the
  `# Growth` docs list the three new names. `device.rs`: the three flags, and
  `no_growth_capability_is_reported_by_default` checks them on both presets.
  `lib.rs`: the growth table gains the three rows.
- `tests/growth.rs`: `DEFAULTED` grows from 17 to 21 (`global_barriers`,
  `copy_memory`, `write_value`, `wait_value`, appended in declaration order);
  `FROZEN_REQUIRED` is unchanged. `every_default_answers_its_capability`
  asserts the three flags are false and calls each new method with real
  arguments (recording graphics, compute and copy lists and a real buffer
  address): `global_barriers` with `&[GlobalBarrier::FULL]` and with `&[]`
  answers `"global barriers"`, `copy_memory` and `write_value` (`U32` and
  `U64`) answer `"memory commands"`, `wait_value` answers `"value waits"`.
  The lists then close and submit, which shows a refusal recorded nothing.
  Both runs, `Box<dyn HostGpu>` and static `MockHost`, cover them.
- `MockHost` keeps every default: its `impl HostGpu` gains no method, and its
  `Features` literal names the three flags `false`, as it does RFC 0009's.
- `RecordingHost` overrides the four methods and forwards them (schema 1
  marks them unrecordable); `tests/trace.rs`'s probe answers each with
  `PROBE_GROWTH`, and `the_recording_host_forwards_every_growth_method` counts
  21.
- `trace::Capability` gains `GlobalBarriers`, `MemoryCommands` and
  `ValueWaits` (`ALL` has 13); the existing header tests cover them.
- `tests/forwarding_host.rs` compiles unchanged: its probe implements only the
  required methods.
- The conformance suite gains three contract cases:
  `global_barriers_follow_their_flag`, `memory_commands_follow_their_flag` and
  `value_waits_follow_their_flag` (24 cases become 27, and 12 contract cases
  15). In this change each asserts its refusal branch: with the flag false,
  every method of the group answers the group's exact name and records
  nothing. `MockHost` passes through the defaults.

### 9.2 The VkHost slices

Every slice runs the gate (`cargo test --workspace`,
`cargo fmt -p gantry-host -- --check`, the headless Linux check),
`cargo run --release --bin resources -- --vkhost --device <N> --validation` and
`GANTRY_VKHOST_CONFORMANCE=1 GANTRY_VKHOST_DEVICE=2 cargo test --release -p gantry-host --test conformance`.
`--validation` turns on synchronization validation, so a missing dependency
is a validation error and fails the run. Each slice sets its flag, adds the
behaviour branch of its conformance case (flag true: the capability's
behaviour), and covers every plan and refusal row device-free by its string.

- **V6a global barriers.** `resources --vkhost`: a dispatch writes a buffer
  through a root UAV, then
  `GlobalBarrier::new(COMPUTE_SHADING, SHADER_WRITE, COPY, COPY_READ)`, then a
  copy to a readback buffer, which reads back exactly; a copy, then `FULL`,
  then a dispatch that reads the copy's destination through a root SRV and
  writes a root UAV, which reads back exactly. Both orders are hazards
  without their barrier, so synchronization validation is the negative half;
  the device run never records the unbarriered form. Refusals: inside a pass,
  a compute stage on a copy list, an access outside its stages.
- **V6b memory commands.** `resources --vkhost`: a dispatch fills 16 dwords,
  `write_value` with `U32` and with `U64` overwrites three of them, and the
  readback shows the written values over the dispatch's neighbours, which
  proves the writes ran after the dispatch; `copy_memory` between two device
  buffers at odd offsets (source + 3, destination + 5, 13 bytes) reads back
  exactly with the bytes around the window untouched. Refusals: misaligned,
  no buffer, past the end, overlap, no `copy_dest`, inside a pass.
- **V6c value waits.** `resources --vkhost`:
  1. GPU-satisfied: one submission writes `U64` 7 into an upload buffer; a
     second waits for `>= 7` and then writes a marker into a readback buffer;
     the fence wait returns and the marker reads back.
  2. CPU-satisfied: a submission waits for `== 42` in an upload buffer and
     then writes a marker; `wait_fence` with a 50 ms timeout returns `Timeout`
     and `held_value_wait` names the wait; map, write 42, unmap; `wait_fence`
     returns and the marker reads back.
  3. In the middle of a list, after a pipeline bind and root constants: the
     dispatch after the wait reads the same root constants back.
  4. A `VkHost` dropped with a held tail returns, validation-clean.

  Refusals: device memory, inside a pass, a `U32` wait with a 64-bit mask,
  misaligned. `present --vkhost` adds one frame whose list starts with a
  CPU-satisfied wait: `present` returns while the frame is held, the unmap
  releases it, and the next acquire returns the next image. Trace schema 2
  lands here (section 9.3).
- **V6d queries and timestamps.** An occlusion query around a draw that
  covers exactly 16 pixels resolves to 16 (VkHost requires
  `occlusionQueryPrecise`, because a D3D12 occlusion query counts samples;
  without it `queries` stays false); two timestamps around a dispatch resolve
  in order, and `timestamp_frequency` is `1e9 / timestampPeriod`.
- **V6e indirect draws.** Two `DrawArgs` records with a count buffer holding 1
  draw only the first; `dispatch_indirect` reads its record; both read back
  exactly. The counted form needs `drawIndirectCount`, which VkHost enables
  explicitly; without it `indirect_draws` stays false.
- **V6f sparse resources.** A reserved buffer of four tiles over a pool of
  two: tiles 0 and 2 mapped, written by a copy and read back exactly;
  remapping tile 0 to the other pool tile reads the other contents.

### 9.3 Trace schema 2

A trace never holds a GPU address, so the new operations name memory as a
logical buffer and an offset: `global_barriers` (each barrier's bits),
`copy_memory` (two logical buffers, their offsets, the size), `write_value`
(logical buffer, offset, width, value) and `wait_value` (logical buffer,
offset, width, value, comparison, mask). The player turns each into an
address with `buffer_address` of the buffer it created; the recorder turns an
address into a logical buffer and offset among the buffers it recorded, and
marks the trace unrecordable otherwise. The writer emits version 1 for a trace
with only version 1 records and capabilities, so `BUFFER_COPY_JSONL` stays
byte-identical, and version 2 otherwise. The reader accepts both and refuses
a version 2 record in a version 1 trace.

The fixture, `trace::fixture::memory_commands`, is built by script rather
than recorded on `MockHost`, which refuses all three groups: a buffer written
by `write_value`, a `FULL` barrier, a `copy_memory`, a `wait_value` that the
first write satisfies, and a readback. Its header requires `timeline_fences`,
`global_barriers`, `memory_commands` and `value_waits`. Replayed on
`MockHost` it is a `Report::Skip`; replayed on VkHost by
`tests/conformance.rs` it passes, and a `RecordingHost` over VkHost records
the same JSONL.

## 10. Compatibility

| Change | Kind | Why no implementor breaks |
|---|---|---|
| `HostGpu::global_barriers`, `copy_memory`, `write_value`, `wait_value` | default methods | A host that does not override them inherits the bodies and compiles unchanged: `MockHost`, the probe in `tests/forwarding_host.rs`, `VkHost`, and `D3d12Host` in an external host runtime. The trait stays object-safe and `Send + Sync`. The wrappers that forward (`RecordingHost`, the trace probe) override them in the same change, as they do RFC 0009's 17. |
| `Features::global_barriers`, `memory_commands`, `value_waits` | `bool` fields after `sparse_resources`, `false` in both presets | Every constructor in the workspace ends in `..` (`MockHost`: `..Features::minimal()`; `VkHost`: `..HostFeatures::default()`), which RFC 0009 section 2.3 already requires of every host. `Features` stays a plain struct with the same derives. |
| `execution::{SyncStages, MemoryAccess, GlobalBarrier, MemoryCopy, MemoryValue, ValueWrite, WaitCompare, ValueWait}` | new types in a new module | No existing type changes. A later stage or access bit is a new constant, refused by a host that does not map it. |
| `"global barriers"`, `"memory commands"`, `"value waits"` | new `Unsupported` names | Stable from the change that adds them; `tests/growth.rs` asserts each one literally. |
| `GpuError` | unchanged | Every refusal uses an existing variant. |
| RFC 0009's 17 methods and `IndirectArgs`, `QueryHeapDesc`, `QueryRange`, `TilePoolDesc`, `TileMapping` | unchanged | Section 8. |
| `trace::Capability` | three new variants | The enum is `#[non_exhaustive]`. `Capability::ALL` grows from 10 to 13 entries; nothing outside `trace` names its array type. |
| Trace schema | version 2 added | Version 1 traces still read, and a trace with only version 1 records is still written as version 1. |
| Conformance suite | three new contract cases | A host without the capabilities passes them through the defaults. |
| `FROZEN_REQUIRED` | unchanged (63) | No required method is added. |

## 11. Neutrality: a PC D3D12 host

`D3d12Host` lives in an external host runtime and keeps every default until it opts
in. Each group has a PC D3D12 form, so none of the types is Vulkan-shaped:

- `global_barriers`: enhanced barriers' global barrier groups, whose scopes
  are the D3D12 columns of section 4.6.
- `write_value`: `WriteBufferImmediate` in its marker-out mode, which writes
  once the earlier commands have completed, with one 32-bit parameter, or two
  for `U64`.
- `copy_memory`: a global barrier, then `CopyBufferRegion`.
- `wait_value`: a PC D3D12 queue has no memory wait either, so the same held
  tail, split at `ExecuteCommandLists`.

## 12. Risks and open questions

- **Over-synchronisation.** On VkHost every pipeline sync is a full barrier
  and every memory command a full transfer barrier. Correct first; the route
  can narrow scopes later through the same method (section 4.3).
- **One submission stream (open).** A cross-queue wait submitted before its
  writer holds the tail for ever (section 6.5). If the census shows the
  renderer waiting across its queues, `HostGpu` needs submission streams,
  which is a new RFC; until then the route refuses such a wait by name.
- **Device-memory waits (open).** Refused (section 6.5). If the route cannot
  keep waited values in host-visible memory, a readback slot at each split
  lifts the refusal as a VkHost-only change.
- **No reference behaviour on `MockHost`.** `MockHost` keeps the defaults, as
  RFC 0009 decided, so the behaviour branches are first exercised on VkHost.
  Making `MockHost` a device-free reference for the three groups would be a
  mock-policy change, not an API change.
- **A name typo is permanent**, as in RFC 0009; `tests/growth.rs` asserts each
  name literally.
