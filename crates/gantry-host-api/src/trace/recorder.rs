//! V4: the recording side - a [`HostGpu`] that forwards every call to the host
//! it wraps and writes down what was asked and what came back.

use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

use crate::command::{
    Barrier, BarrierTarget, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, FenceSignal, FenceWait,
    IndexBufferView, IndirectArgs, RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use crate::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, TextureViewSlots,
};
use crate::device::{
    AdapterInfo, Api, DeviceInfo, Features, HostImportBudget, HostMemoryStats, MemoryBudgetUsage,
};
use crate::error::GpuResult;
use crate::execution::{GlobalBarrier, MemoryCopy, ValueWait, ValueWrite};
use crate::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, Id, QueryHeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId, TilePoolId,
};
use crate::host::HostGpu;
use crate::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use crate::query::{QueryHeapDesc, QueryRange};
use crate::resource::{
    BufferDesc, ComponentMapping, GpuAddress, HostToken, MappedRange, MemoryHeapDesc,
    MemoryRequirements, SubresourceRange, TextureDesc, TextureViewDesc,
};
use crate::sparse::{
    SparseMemoryStats, SparseTimingStats, TextureTiling, TileMapping, TilePoolDesc,
};
use crate::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use super::TraceError;
use super::model::{
    BufferBarrier, Capability, Expect, FenceValue, Header, Logical, Outcome, Pattern, Payload,
    Refusal, Trace, TraceOp,
};

/// Why a call outside the buffer path cannot be recorded.
const OUTSIDE_SCHEMA: &str = "schema version 1 records buffers, command lists and fences only";
/// Why a call naming a handle the recorder never returned cannot be recorded.
const FOREIGN_HANDLE: &str = "it names a handle the recorder did not create";
/// Why an access through a range the recorder never returned cannot be
/// recorded.
const FOREIGN_RANGE: &str = "it names a range the recorder did not map";

/// A [`HostGpu`] that records a [`Trace`] of everything it forwards.
///
/// Wrap any host, drive it through the trait (and through the three mapped
/// accessors below), then take the [`trace`](RecordingHost::trace). Every call
/// reaches the wrapped host unchanged and returns its result unchanged; the
/// recorder only watches:
///
/// - a successful create gets the next [`Logical`] id of its kind, and every
///   later call that names the handle is recorded with that id;
/// - every fallible call records its outcome, a fence read its value, a
///   description query its description, and an address query only whether it
///   succeeded;
/// - device queries ([`adapter_info`](HostGpu::adapter_info),
///   [`device_info`](HostGpu::device_info), [`features`](HostGpu::features),
///   [`memory_budget_usage`](HostGpu::memory_budget_usage),
///   [`host_import_budget`](HostGpu::host_import_budget),
///   [`memory_stats`](HostGpu::memory_stats))
///   are not operations and are not recorded;
/// - a fence operation adds [`Capability::TimelineFences`] to the header, and
///   [`require`](RecordingHost::require) adds any other capability the script
///   depends on.
///
/// # Mapped windows
///
/// A [`MappedRange`] is written and read through its own methods, which the
/// recorder cannot see. Use [`write_mapped`](RecordingHost::write_mapped),
/// [`write_pattern`](RecordingHost::write_pattern) and
/// [`read_mapped`](RecordingHost::read_mapped) for an exact record: each one
/// performs the access and records it, a read with its expected bytes. As a
/// safety net, `unmap_buffer` compares the window with what the recorder
/// knows it holds and records any bytes that changed behind its back as one
/// hex write; a direct write of the bytes a window already held is not a
/// change and is not recorded.
///
/// # What cannot be recorded
///
/// A call outside schema version 1 (textures, views, descriptor heaps,
/// pipelines, draws, dispatches, presentation and the RFC 0009 and RFC 0010
/// growth methods, which it overrides so they reach the wrapped host instead
/// of the trait's default `Unsupported`), a call naming a handle this
/// recorder did not return, and an access through a range it did not map are
/// still forwarded, but [`trace`](RecordingHost::trace) then returns
/// [`TraceError::Unrecordable`] naming the first one, rather than a trace with
/// a gap.
///
/// Record from one thread. The recorder is `Send + Sync` because the trait
/// requires it, but it does not hold its lock across a forwarded call (a wait
/// would block a signalling thread), so calls racing on two threads are
/// recorded in completion order.
pub struct RecordingHost {
    inner: Box<dyn HostGpu>,
    source_api: Api,
    book: Mutex<Book>,
}

/// Everything recorded so far.
#[derive(Default)]
struct Book {
    ops: Vec<TraceOp>,
    /// Inner handles by logical id - 1, per kind.
    buffers: Vec<BufferId>,
    lists: Vec<CommandListId>,
    fences: Vec<FenceId>,
    /// The windows this recorder mapped and has not unmapped.
    windows: Vec<Window>,
    requires: BTreeSet<Capability>,
    /// The first call that could not be recorded, and why.
    unrecordable: Option<(&'static str, &'static str)>,
}

/// One live window and the bytes the recorder knows it holds.
struct Window {
    buffer: Logical,
    inner: BufferId,
    offset: u64,
    len: u64,
    address: usize,
    host: HostToken,
    shadow: Vec<u8>,
}

impl Window {
    /// Whether `range` is this window: the range the recorder handed out.
    fn holds(&self, range: &MappedRange<'_>) -> bool {
        self.inner == range.buffer()
            && self.offset == range.offset()
            && self.len == range.len()
            && self.address == range.address()
            && self.host == range.host()
    }
}

/// The logical id of `id`: the latest slot that holds it.
fn logical<T>(ids: &[Id<T>], id: Id<T>) -> Option<Logical> {
    ids.iter()
        .rposition(|known| *known == id)
        .map(|index| index as Logical + 1)
}

/// The outcome of a call whose success carries nothing the trace keeps.
fn outcome<T>(result: &GpuResult<T>) -> Outcome<()> {
    match result {
        Ok(_) => Ok(()),
        Err(error) => Err(Refusal::of(*error)),
    }
}

/// The outcome of a call whose success value the trace keeps.
fn valued<T: Copy>(result: &GpuResult<T>) -> Outcome<T> {
    result.map_err(Refusal::of)
}

impl Book {
    fn refuse(&mut self, call: &'static str, what: &'static str) {
        self.unrecordable.get_or_insert((call, what));
    }

    fn push(&mut self, op: TraceOp) {
        if op.uses_fences() {
            self.requires.insert(Capability::TimelineFences);
        }
        self.ops.push(op);
    }

    fn mint<T>(ids: &mut Vec<Id<T>>, result: &GpuResult<Id<T>>) -> Outcome<Logical> {
        match result {
            Ok(id) => {
                ids.push(*id);
                Ok(ids.len() as Logical)
            }
            Err(error) => Err(Refusal::of(*error)),
        }
    }

    fn buffer(&mut self, call: &'static str, id: BufferId) -> Option<Logical> {
        let found = logical(&self.buffers, id);
        if found.is_none() {
            self.refuse(call, FOREIGN_HANDLE);
        }
        found
    }

    fn list(&mut self, call: &'static str, id: CommandListId) -> Option<Logical> {
        let found = logical(&self.lists, id);
        if found.is_none() {
            self.refuse(call, FOREIGN_HANDLE);
        }
        found
    }

    fn fence(&mut self, call: &'static str, id: FenceId) -> Option<Logical> {
        let found = logical(&self.fences, id);
        if found.is_none() {
            self.refuse(call, FOREIGN_HANDLE);
        }
        found
    }

    fn window(&mut self, call: &'static str, range: &MappedRange<'_>) -> Option<&mut Window> {
        match self.windows.iter().position(|window| window.holds(range)) {
            Some(index) => Some(&mut self.windows[index]),
            None => {
                self.refuse(call, FOREIGN_RANGE);
                None
            }
        }
    }
}

impl RecordingHost {
    /// Record everything forwarded to `inner`.
    pub fn new(inner: Box<dyn HostGpu>) -> Self {
        let source_api = inner.adapter_info().api;
        Self {
            inner,
            source_api,
            book: Mutex::new(Book::default()),
        }
    }

    /// Declare that the script needs `capability`, so a target without it
    /// skips the trace.
    pub fn require(&self, capability: Capability) {
        self.book().requires.insert(capability);
    }

    /// Write `bytes` into a window this recorder mapped, and record them as
    /// hex.
    pub fn write_mapped(
        &self,
        range: &mut MappedRange<'_>,
        offset: u64,
        bytes: &[u8],
    ) -> GpuResult<()> {
        self.write(range, offset, Payload::Hex(bytes.to_vec()))
    }

    /// Write `pattern`'s bytes into a window this recorder mapped, and record
    /// the pattern rather than the bytes.
    pub fn write_pattern(
        &self,
        range: &mut MappedRange<'_>,
        offset: u64,
        pattern: Pattern,
    ) -> GpuResult<()> {
        self.write(range, offset, Payload::Pattern(pattern))
    }

    /// Read `out.len()` bytes from a window this recorder mapped, and record
    /// what they must be: hex up to [`HEX_LIMIT`](super::HEX_LIMIT) bytes,
    /// SHA-256 above.
    pub fn read_mapped(
        &self,
        range: &mut MappedRange<'_>,
        offset: u64,
        out: &mut [u8],
    ) -> GpuResult<()> {
        let result = range.read(offset, out);
        let mut book = self.book();
        if let Some(window) = book.window("read", range) {
            let buffer = window.buffer;
            book.push(TraceOp::Read {
                buffer,
                offset,
                size: out.len() as u64,
                outcome: match result {
                    Ok(()) => Ok(Expect::of(out)),
                    Err(error) => Err(Refusal::of(error)),
                },
            });
        }
        result
    }

    /// The trace recorded so far.
    ///
    /// Returns [`TraceError::Unrecordable`] if any forwarded call could not be
    /// recorded. A window still mapped is allowed: the player unmaps whatever
    /// a trace leaves mapped.
    pub fn trace(&self) -> Result<Trace, TraceError> {
        let book = self.book();
        if let Some((call, what)) = book.unrecordable {
            return Err(TraceError::Unrecordable { call, what });
        }
        let trace = Trace {
            header: Header {
                source_api: self.source_api,
                requires: book.requires.iter().copied().collect(),
            },
            ops: book.ops.clone(),
        };
        drop(book);
        trace.validate()?;
        Ok(trace)
    }

    /// The wrapped host.
    pub fn into_inner(self) -> Box<dyn HostGpu> {
        self.inner
    }

    fn book(&self) -> MutexGuard<'_, Book> {
        self.book
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn write(&self, range: &mut MappedRange<'_>, offset: u64, data: Payload) -> GpuResult<()> {
        let bytes = data.bytes();
        let result = range.write(offset, &bytes);
        let mut book = self.book();
        if let Some(window) = book.window("write", range) {
            if result.is_ok() {
                let start = offset as usize;
                window.shadow[start..start + bytes.len()].copy_from_slice(&bytes);
            }
            let buffer = window.buffer;
            book.push(TraceOp::Write {
                buffer,
                offset,
                data,
                outcome: outcome(&result),
            });
        }
        result
    }

    /// Forward a call outside schema version 1 and mark the recording
    /// unrepresentable.
    fn outside(&self, call: &'static str) {
        self.book().refuse(call, OUTSIDE_SCHEMA);
    }

    /// Record a list operation that carries only its list and outcome.
    fn list_op(
        &self,
        call: &'static str,
        list: CommandListId,
        result: GpuResult<()>,
        op: fn(Logical, Outcome<()>) -> TraceOp,
    ) -> GpuResult<()> {
        let mut book = self.book();
        if let Some(list) = book.list(call, list) {
            book.push(op(list, outcome(&result)));
        }
        result
    }
}

impl HostGpu for RecordingHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }

    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }

    fn features(&self) -> &Features {
        self.inner.features()
    }

    // How pipelines are kept is no part of what is recorded.
    fn set_pipeline_binary_store(
        &self,
        store: std::sync::Arc<dyn crate::pipeline_binary::PipelineBinaryStore>,
    ) -> GpuResult<()> {
        self.inner.set_pipeline_binary_store(store)
    }

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.inner.memory_budget_usage()
    }

    fn host_import_budget(&self) -> Option<HostImportBudget> {
        self.inner.host_import_budget()
    }

    fn memory_stats(&self) -> Option<HostMemoryStats> {
        self.inner.memory_stats()
    }

    fn texture_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        self.inner.texture_view_slots(view)
    }

    fn texture_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        self.inner.texture_tiling(texture)
    }

    fn update_tile_mappings_fenced(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        self.outside("update_tile_mappings_fenced");
        self.inner
            .update_tile_mappings_fenced(mappings, wait, signal)
    }

    fn sparse_memory_stats(&self) -> GpuResult<SparseMemoryStats> {
        self.inner.sparse_memory_stats()
    }

    fn sparse_timing_stats(&self) -> GpuResult<SparseTimingStats> {
        self.inner.sparse_timing_stats()
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let result = self.inner.create_buffer(desc);
        let mut book = self.book();
        let outcome = Book::mint(&mut book.buffers, &result);
        book.push(TraceOp::CreateBuffer {
            desc: *desc,
            outcome,
        });
        result
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
        let mut book = self.book();
        if let Some(buffer) = book.buffer("destroy_buffer", buffer) {
            book.push(TraceOp::DestroyBuffer { buffer });
        }
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        let result = self.inner.buffer_desc(buffer);
        let mut book = self.book();
        if let Some(buffer) = book.buffer("buffer_desc", buffer) {
            book.push(TraceOp::BufferDesc {
                buffer,
                outcome: valued(&result),
            });
        }
        result
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        let result = self.inner.buffer_address(buffer);
        let mut book = self.book();
        if let Some(buffer) = book.buffer("buffer_address", buffer) {
            book.push(TraceOp::BufferAddress {
                buffer,
                outcome: outcome(&result),
            });
        }
        result
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let result = self.inner.map_buffer(buffer, offset, size);
        let mut book = self.book();
        let Some(logical) = book.buffer("map_buffer", buffer) else {
            return result;
        };
        let mut range = match result {
            Ok(range) => range,
            Err(error) => {
                book.push(TraceOp::Map {
                    buffer: logical,
                    offset,
                    size,
                    outcome: Err(Refusal::of(error)),
                });
                return Err(error);
            }
        };
        // What the window holds now is the baseline the unmap check compares
        // against; reading the whole window cannot leave it.
        let mut shadow = vec![0; range.len() as usize];
        let _ = range.read(0, &mut shadow);
        book.windows.push(Window {
            buffer: logical,
            inner: range.buffer(),
            offset: range.offset(),
            len: range.len(),
            address: range.address(),
            host: range.host(),
            shadow,
        });
        book.push(TraceOp::Map {
            buffer: logical,
            offset,
            size,
            outcome: Ok(()),
        });
        Ok(range)
    }

    fn unmap_buffer(&self, mut range: MappedRange<'_>) {
        {
            let mut book = self.book();
            // A range this recorder did not hand out (another host's, say) is
            // not one of its windows: forward it untouched, record nothing.
            if let Some(index) = book.windows.iter().position(|window| window.holds(&range)) {
                let window = book.windows.remove(index);
                let mut now = vec![0; window.shadow.len()];
                let _ = range.read(0, &mut now);
                let changed = |(a, b): (&u8, &u8)| a != b;
                if let Some(first) = now.iter().zip(&window.shadow).position(changed) {
                    let last = now
                        .iter()
                        .zip(&window.shadow)
                        .rposition(changed)
                        .unwrap_or(first);
                    book.push(TraceOp::Write {
                        buffer: window.buffer,
                        offset: first as u64,
                        data: Payload::Hex(now[first..=last].to_vec()),
                        outcome: Ok(()),
                    });
                }
                book.push(TraceOp::Unmap {
                    buffer: window.buffer,
                });
            }
        }
        self.inner.unmap_buffer(range);
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.outside("create_texture");
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.outside("destroy_texture");
        self.inner.destroy_texture(texture);
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.outside("texture_desc");
        self.inner.texture_desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.outside("create_texture_view");
        self.inner.create_texture_view(desc)
    }

    fn create_texture_view_mapped(
        &self,
        desc: &TextureViewDesc,
        mapping: ComponentMapping,
    ) -> GpuResult<TextureViewId> {
        self.outside("create_texture_view_mapped");
        self.inner.create_texture_view_mapped(desc, mapping)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.outside("destroy_texture_view");
        self.inner.destroy_texture_view(view);
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.outside("create_descriptor_heap");
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.outside("destroy_descriptor_heap");
        self.inner.destroy_descriptor_heap(heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.outside("write_descriptors");
        self.inner.write_descriptors(heap, first, descriptors)
    }

    fn write_descriptor_runs(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        self.outside("write_descriptor_runs");
        self.inner.write_descriptor_runs(heap, runs)
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.outside("copy_descriptors");
        self.inner.copy_descriptors(copies)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.outside("descriptors_written");
        self.inner.descriptors_written(range);
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.outside("create_root_signature");
        self.inner.create_root_signature(desc)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.outside("destroy_root_signature");
        self.inner.destroy_root_signature(signature);
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.outside("create_graphics_pipeline");
        self.inner.create_graphics_pipeline(desc)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.outside("destroy_graphics_pipeline");
        self.inner.destroy_graphics_pipeline(pipeline);
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.outside("create_compute_pipeline");
        self.inner.create_compute_pipeline(desc)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.outside("destroy_compute_pipeline");
        self.inner.destroy_compute_pipeline(pipeline);
    }

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let result = self.inner.create_command_list(kind);
        let mut book = self.book();
        let outcome = Book::mint(&mut book.lists, &result);
        book.push(TraceOp::CreateCommandList { kind, outcome });
        result
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
        let mut book = self.book();
        if let Some(list) = book.list("destroy_command_list", list) {
            book.push(TraceOp::DestroyCommandList { list });
        }
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let result = self.inner.begin_command_list(list);
        self.list_op("begin_command_list", list, result, |list, outcome| {
            TraceOp::BeginCommandList { list, outcome }
        })
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let result = self.inner.end_command_list(list);
        self.list_op("end_command_list", list, result, |list, outcome| {
            TraceOp::EndCommandList { list, outcome }
        })
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let result = self.inner.reset_command_list(list);
        self.list_op("reset_command_list", list, result, |list, outcome| {
            TraceOp::ResetCommandList { list, outcome }
        })
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let result = self.inner.barriers(list, barriers);
        let mut book = self.book();
        let Some(logical_list) = book.list("barriers", list) else {
            return result;
        };
        let mut batch = Vec::with_capacity(barriers.len());
        for barrier in barriers {
            let buffer = match barrier.target {
                BarrierTarget::Buffer(buffer) => buffer,
                BarrierTarget::Texture { .. } => {
                    book.refuse("barriers", OUTSIDE_SCHEMA);
                    return result;
                }
            };
            let Some(buffer) = book.buffer("barriers", buffer) else {
                return result;
            };
            batch.push(BufferBarrier {
                buffer,
                before: barrier.before,
                after: barrier.after,
            });
        }
        book.push(TraceOp::Barriers {
            list: logical_list,
            barriers: batch,
            outcome: outcome(&result),
        });
        result
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let result = self.inner.copy_buffer(list, copy);
        let mut book = self.book();
        let list = book.list("copy_buffer", list);
        let src = book.buffer("copy_buffer", copy.src.buffer);
        let dst = book.buffer("copy_buffer", copy.dst_buffer);
        if let (Some(list), Some(src), Some(dst)) = (list, src, dst) {
            book.push(TraceOp::CopyBuffer {
                list,
                src,
                src_offset: copy.src.offset,
                size: copy.src.size,
                dst,
                dst_offset: copy.dst_offset,
                outcome: outcome(&result),
            });
        }
        result
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.outside("copy_texture");
        self.inner.copy_texture(list, copy)
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.outside("copy_buffer_to_texture");
        self.inner.copy_buffer_to_texture(list, copy)
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.outside("copy_texture_to_buffer");
        self.inner.copy_texture_to_buffer(list, copy)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.outside("clear_render_target");
        self.inner.clear_render_target(list, view, color)
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.outside("clear_depth_stencil");
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.outside("begin_render_pass");
        self.inner.begin_render_pass(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.outside("end_render_pass");
        self.inner.end_render_pass(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.outside("set_viewports");
        self.inner.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.outside("set_scissors");
        self.inner.set_scissors(list, scissors)
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.outside("bind_graphics_pipeline");
        self.inner.bind_graphics_pipeline(list, pipeline)
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.outside("bind_compute_pipeline");
        self.inner.bind_compute_pipeline(list, pipeline)
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.outside("set_root_constants");
        self.inner.set_root_constants(list, constants)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.outside("set_root_descriptor");
        self.inner.set_root_descriptor(list, descriptor)
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.outside("set_descriptor_table");
        self.inner.set_descriptor_table(list, table)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.outside("set_vertex_buffers");
        self.inner.set_vertex_buffers(list, first_slot, views)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.outside("set_index_buffer");
        self.inner.set_index_buffer(list, view)
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.outside("draw");
        self.inner.draw(list, args)
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.outside("draw_indexed");
        self.inner.draw_indexed(list, args)
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.outside("dispatch");
        self.inner.dispatch(list, args)
    }

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        let result = self.inner.create_fence(initial_value);
        let mut book = self.book();
        let outcome = Book::mint(&mut book.fences, &result);
        book.push(TraceOp::CreateFence {
            initial: initial_value,
            outcome,
        });
        result
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
        let mut book = self.book();
        if let Some(fence) = book.fence("destroy_fence", fence) {
            book.push(TraceOp::DestroyFence { fence });
        }
    }

    // Not traced: it reads what the host kept and changes nothing.
    fn lost_device_report(&self) -> Option<crate::loss::LostDeviceReport> {
        self.inner.lost_device_report()
    }

    // Not traced: diagnostic query for the lost path.
    fn image_address_ranges(&self) -> crate::loss::ImageAddressRanges {
        self.inner.image_address_ranges()
    }

    // Not traced: read-only buffer address diagnostics.
    fn buffer_address_generation(&self) -> Option<u64> {
        self.inner.buffer_address_generation()
    }

    fn buffer_address_ranges(&self) -> crate::loss::BufferAddressRanges {
        self.inner.buffer_address_ranges()
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        let result = self.inner.fence_value(fence);
        let mut book = self.book();
        if let Some(fence) = book.fence("fence_value", fence) {
            book.push(TraceOp::FenceValue {
                fence,
                outcome: valued(&result),
            });
        }
        result
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let result = self.inner.submit(desc);
        let mut book = self.book();
        let mut lists = Vec::with_capacity(desc.command_lists.len());
        for list in desc.command_lists {
            match book.list("submit", *list) {
                Some(list) => lists.push(list),
                None => return result,
            }
        }
        let mut fence_value = |fence: FenceId, value: u64| {
            book.fence("submit", fence)
                .map(|fence| FenceValue { fence, value })
        };
        let wait = desc.wait.map(|wait| fence_value(wait.fence, wait.value));
        let signal = desc
            .signal
            .map(|signal| fence_value(signal.fence, signal.value));
        if wait == Some(None) || signal == Some(None) {
            return result;
        }
        book.push(TraceOp::Submit {
            lists,
            wait: wait.flatten(),
            signal: signal.flatten(),
            outcome: outcome(&result),
        });
        result
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let result = self.inner.wait_fence(fence, value, timeout_ns);
        let mut book = self.book();
        if let Some(fence) = book.fence("wait_fence", fence) {
            book.push(TraceOp::WaitFence {
                fence,
                value,
                timeout_ns,
                outcome: outcome(&result),
            });
        }
        result
    }

    fn wait_idle(&self) -> GpuResult<()> {
        let result = self.inner.wait_idle();
        self.book().push(TraceOp::WaitIdle {
            outcome: outcome(&result),
        });
        result
    }

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.outside("create_swapchain");
        self.inner.create_swapchain(desc)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.outside("destroy_swapchain");
        self.inner.destroy_swapchain(swapchain);
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.outside("swapchain_info");
        self.inner.swapchain_info(swapchain)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.outside("acquire_next_image");
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.outside("present");
        self.inner.present(swapchain, image)
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.outside("resize_swapchain");
        self.inner.resize_swapchain(swapchain, width, height)
    }

    // The growth methods (RFC 0009) are overridden too: a wrapper that kept
    // the defaults would answer `Unsupported` itself instead of forwarding to
    // a host that implements the capability.

    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.outside("draw_indirect");
        self.inner.draw_indirect(list, args)
    }

    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.outside("draw_indexed_indirect");
        self.inner.draw_indexed_indirect(list, args)
    }

    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.outside("dispatch_indirect");
        self.inner.dispatch_indirect(list, address)
    }

    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.outside("create_query_heap");
        self.inner.create_query_heap(desc)
    }

    fn destroy_query_heap(&self, heap: QueryHeapId) {
        self.outside("destroy_query_heap");
        self.inner.destroy_query_heap(heap);
    }

    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.outside("reset_queries");
        self.inner.reset_queries(list, range)
    }

    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.outside("begin_query");
        self.inner.begin_query(list, heap, index)
    }

    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.outside("end_query");
        self.inner.end_query(list, heap, index)
    }

    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.outside("resolve_queries");
        self.inner.resolve_queries(list, range, destination)
    }

    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.outside("write_timestamp");
        self.inner.write_timestamp(list, heap, index)
    }

    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        self.outside("create_root_signature_ex");
        self.inner.create_root_signature_ex(desc)
    }

    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.outside("set_descriptor_heaps");
        self.inner.set_descriptor_heaps(list, heaps)
    }

    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.outside("set_stencil_reference");
        self.inner.set_stencil_reference(list, reference)
    }

    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.outside("set_depth_bounds");
        self.inner.set_depth_bounds(list, min_depth, max_depth)
    }

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.outside("create_mesh_pipeline");
        self.inner.create_mesh_pipeline(desc)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.outside("draw_mesh_tasks");
        self.inner.draw_mesh_tasks(list, args)
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.outside("create_mesh_pipeline_ex");
        self.inner.create_mesh_pipeline_ex(desc)
    }

    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.outside("create_graphics_pipeline_ex");
        self.inner.create_graphics_pipeline_ex(desc)
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.outside("draw_mesh_tasks_indirect");
        self.inner.draw_mesh_tasks_indirect(list, args)
    }

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.outside("create_reserved_buffer");
        self.inner.create_reserved_buffer(desc)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.outside("create_reserved_texture");
        self.inner.create_reserved_texture(desc)
    }

    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.outside("create_tile_pool");
        self.inner.create_tile_pool(desc)
    }

    fn destroy_tile_pool(&self, pool: TilePoolId) {
        self.outside("destroy_tile_pool");
        self.inner.destroy_tile_pool(pool);
    }

    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        self.outside("update_tile_mappings");
        self.inner.update_tile_mappings(mappings)
    }

    // RFC 0010's four methods follow the same rule. Schema version 1 has no
    // record for them (a trace never holds a GPU address), so each is
    // forwarded and marks the trace unrecordable.

    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.outside("global_barriers");
        self.inner.global_barriers(list, barriers)
    }

    fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
        self.outside("copy_memory");
        self.inner.copy_memory(list, copy)
    }

    fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
        self.outside("write_value");
        self.inner.write_value(list, write)
    }

    fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
        self.outside("wait_value");
        self.inner.wait_value(list, wait)
    }

    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        self.outside("clear_depth_stencil_planes");
        self.inner
            .clear_depth_stencil_planes(list, view, depth, stencil)
    }

    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.outside("set_blend_factor");
        self.inner.set_blend_factor(list, factor)
    }

    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        self.outside("begin_render_pass_ex");
        self.inner.begin_render_pass_ex(list, desc)
    }

    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.outside("dispatch_indirect_ex");
        self.inner.dispatch_indirect_ex(list, args)
    }

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.outside("buffer_memory_requirements");
        self.inner.buffer_memory_requirements(desc)
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.outside("texture_memory_requirements");
        self.inner.texture_memory_requirements(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.outside("create_heap");
        self.inner.create_heap(desc)
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.outside("destroy_heap");
        self.inner.destroy_heap(heap);
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        self.outside("create_placed_buffer");
        self.inner.create_placed_buffer(heap, offset, desc)
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.outside("create_placed_texture");
        self.inner.create_placed_texture(heap, offset, desc)
    }

    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.outside("resolve_texture");
        self.inner.resolve_texture(list, resolve)
    }

    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.outside("fill_buffer");
        self.inner.fill_buffer(list, fill)
    }

    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.outside("clear_color_texture");
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.outside("signal_fence");
        self.inner.signal_fence(fence, value)
    }

    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        self.outside("buffer_host_ptr");
        self.inner.buffer_host_ptr(buffer)
    }
}
