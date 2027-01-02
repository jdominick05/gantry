//! V5 (#155): the bookkeeping behind `VkHost`'s command lists, fences and
//! submission, with no Vulkan call in it, so every rule is unit-tested without
//! a device.
//!
//! - [`Registry`] mints generational ids for lists and fences, the way
//!   `BufferTable` does for buffers.
//! - A list is [`ListState::Closed`], [`ListState::Recording`] or
//!   [`ListState::Ready`] (ended, not yet submitted). It remembers every buffer
//!   and texture it recorded ([`Used`]): Vulkan invalidates a command buffer
//!   whose resource is destroyed, and recording into, ending or submitting an
//!   invalid one is invalid usage, so a list whose resource died answers
//!   `InvalidHandle` until it is reset or begun again.
//! - A fence remembers the highest value already scheduled: its initial value
//!   or a submitted signal. A submission may wait only for a value up to that,
//!   because a queue wait nothing will signal never returns, and must signal
//!   above it, because a timeline semaphore only moves forward.
//! - [`Commands::plan`] checks a whole submission before anything changes, and
//!   [`Commands::submitted`] commits it only after `vkQueueSubmit2` succeeded.
//! - A list or fence destroyed while a submission may still use it is retired
//!   against that submission's host-timeline value instead of being released.
//!   `begin` gives a list a new payload, so it never blocks on the last one's
//!   submission.
//!
//! The copy and barrier checks are here too: they are the neutral rules, in
//! `MockHost`'s order and categories, that run before anything is recorded.
//!
//! (#159) A list knows its kind and keeps its root state for the recording
//! ([`RootState`]); a pipeline bind records the pipeline and its signature
//! as used, so destroying either answers `InvalidHandle` like a buffer.
//!
//! (#161) It keeps its draw state too ([`DrawState`]): the open render pass
//! and the viewport, scissor, vertex and index bindings. A pass records its
//! attachment views as used, and a draw the buffers it binds.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fast non-cryptographic 64-bit FxHash for per-list `Used` tracking.
#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type FastSet<T> = HashSet<T, BuildHasherDefault<FxHasher>>;
pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferCopy, BufferFill, CommandListKind, SubmitDesc,
};
use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::handle::{CommandListTag, FenceTag, Id};
use gantry_host_api::resource::{BufferDesc, ResourceState, TextureDesc};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, QueryHeapId, RootSignatureId, TextureId, TextureViewId,
};

use super::draws::DrawState;
use super::roots::{ActiveRoot, BoundPipeline, RootState};
use super::textures::{check_texture_barrier_with_separate, TextureBarrier};
use crate::barriers::ResourceState as VkState;

/// A resource a recorded command names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Used {
    Buffer(BufferId),
    Texture(TextureId),
    /// An attachment view: destroying it destroys the image view.
    View(TextureViewId),
    Signature(RootSignatureId),
    Graphics(GraphicsPipelineId),
    Compute(ComputePipelineId),
    /// (#177) A range a descriptor table names. The shader reads the heap's
    /// records there when the list runs, not when the table was bound, so the
    /// range is live only while its current records still pass the rows that
    /// admitted it (`heaps::range_live`): the heap alive, every slot written,
    /// every T#'s view alive. A record rewritten to a live view stays valid
    /// and is what the shader reads; one rewritten to a view that is then
    /// destroyed, emptied by a copy, or a destroyed heap invalidates the
    /// recording.
    Range(DescriptorRange),
    /// (RFC 0013 VH1) A heap `set_descriptor_heaps` named. The shader reads
    /// its records when the list runs, and every dispatch or draw recorded
    /// while it was set reads its memory, so destroying it invalidates the
    /// recording (a heap a later call replaced stays named: the earlier draws
    /// still read it).
    Heap(DescriptorHeapId),
    /// A query heap referenced by a reset, query, timestamp, or resolve.
    QueryHeap(QueryHeapId),
}

impl From<BufferId> for Used {
    fn from(buffer: BufferId) -> Self {
        Used::Buffer(buffer)
    }
}

impl From<TextureId> for Used {
    fn from(texture: TextureId) -> Self {
        Used::Texture(texture)
    }
}

impl From<BoundPipeline> for Used {
    fn from(pipeline: BoundPipeline) -> Self {
        match pipeline {
            BoundPipeline::Graphics(id) => Used::Graphics(id),
            BoundPipeline::Compute(id) => Used::Compute(id),
        }
    }
}

/// What a recording call answers outside `begin`..`end`; `MockHost`'s reason.
pub(crate) const NOT_RECORDING: GpuError =
    GpuError::InvalidArgument("command list is not recording");

/// What a command the list's kind cannot record answers; `MockHost`'s reason.
pub(crate) const WRONG_KIND: GpuError =
    GpuError::InvalidArgument("command list kind does not allow this");

/// Generational slots for one kind of id. A free slot is reused with the next
/// generation in `O(1)` time via a free-index stack, and a slot whose
/// generation reached `u32::MAX` never is, so a stale id can never alias a
/// later object.
pub(crate) struct Registry<K, T> {
    slots: Vec<RegistrySlot<T>>,
    free_slots: Vec<u32>,
    kind: PhantomData<fn() -> K>,
}

struct RegistrySlot<T> {
    generation: u32,
    value: Option<T>,
}

impl<K, T> Registry<K, T> {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            kind: PhantomData,
        }
    }

    pub(crate) fn insert(&mut self, value: T) -> Id<K> {
        while let Some(index) = self.free_slots.pop() {
            let slot = &mut self.slots[index as usize];
            if slot.value.is_none() && slot.generation < u32::MAX {
                slot.generation += 1;
                slot.value = Some(value);
                return Id::new(index, slot.generation);
            }
        }
        let index = u32::try_from(self.slots.len()).expect("registry capacity overflow");
        self.slots.push(RegistrySlot {
            generation: 0,
            value: Some(value),
        });
        Id::new(index, 0)
    }

    fn slot_mut(&mut self, id: Id<K>) -> Option<&mut RegistrySlot<T>> {
        self.slots
            .get_mut(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
    }

    pub(crate) fn get(&self, id: Id<K>) -> GpuResult<&T> {
        self.slots
            .get(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
            .and_then(|slot| slot.value.as_ref())
            .ok_or(GpuError::InvalidHandle)
    }

    pub(crate) fn get_mut(&mut self, id: Id<K>) -> GpuResult<&mut T> {
        self.slot_mut(id)
            .and_then(|slot| slot.value.as_mut())
            .ok_or(GpuError::InvalidHandle)
    }

    /// Iterate over every live `(id, &value)` pair in slot order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (Id<K>, &T)> + '_ {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            let value = slot.value.as_ref()?;
            Some((Id::new(index as u32, slot.generation), value))
        })
    }

    pub(crate) fn remove(&mut self, id: Id<K>) -> Option<T> {
        let index = id.index();
        let slot = self.slot_mut(id)?;
        let value = slot.value.take()?;
        if slot.generation < u32::MAX {
            self.free_slots.push(index);
        }
        Some(value)
    }

    pub(crate) fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        let Self {
            slots, free_slots, ..
        } = self;
        slots.iter_mut().enumerate().filter_map(|(index, slot)| {
            let value = slot.value.take()?;
            if slot.generation < u32::MAX {
                free_slots.push(index as u32);
            }
            Some(value)
        })
    }

    #[cfg(test)]
    pub(crate) fn retire_slot_for_test(&mut self, index: u32) {
        self.slots[index as usize].generation = u32::MAX;
        self.free_slots.retain(|&free| free != index);
    }
}

/// Where a list is between `begin_command_list`, `end_command_list` and
/// `submit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ListState {
    /// Created, reset or submitted: only `begin` (or `reset`) applies.
    Closed,
    /// Between `begin` and `end`.
    Recording,
    /// Ended and not yet submitted.
    Ready,
}

pub(crate) struct List<P> {
    pub(crate) payload: P,
    pub(crate) kind: CommandListKind,
    pub(crate) state: ListState,
    /// The host-timeline value of the last submission that ran the list; 0
    /// before the first.
    pub(crate) submitted: u64,
    /// Rough estimate of command-stream bytes recorded since the last `begin`,
    /// folded into the pool's high-water mark so very large pools are trimmed
    /// or discarded rather than cached indefinitely.
    pub(crate) recorded_bytes: u64,
    /// Every resource recorded since the last begin, each once.
    pub(crate) used: FastSet<Used>,
    /// Whether `used` contains any `Used::Buffer` (so buffer destruction
    /// invalidates liveness independently of textures/heaps/roots).
    has_buffers: bool,
    /// Whether `used` contains any `Used::Range` (which also depends on
    /// descriptor copy mutations, not just resource destruction).
    has_ranges: bool,
    /// Last `(destroy_epoch, buf_destroy_epoch, range_epoch)` at which every
    /// entry in `used` was verified live (`0` means unverified).
    verified_destroy_epoch: AtomicU64,
    verified_buf_epoch: AtomicU64,
    verified_range_epoch: AtomicU64,
    /// Bound graphics pipeline and its root shadow, cleared by every begin and
    /// reset.
    pub(crate) graphics_root: RootState,
    /// Bound compute pipeline and its root shadow, cleared by every begin and
    /// reset.
    pub(crate) compute_root: RootState,
    /// Root state targeted by untyped `set_root_*` / `set_descriptor_table`
    /// calls; updated by `bind_graphics_pipeline` / `bind_compute_pipeline`.
    pub(crate) active_root: Option<ActiveRoot>,
    /// Root state whose shadow currently owns the command buffer's live push
    /// constants.
    pub(crate) pushed_root: Option<ActiveRoot>,
    /// The open pass and the draw bindings, cleared by every begin and reset.
    pub(crate) draw: DrawState,
}

pub(crate) struct Fence<S> {
    pub(crate) semaphore: S,
    /// The highest value already scheduled: the initial value or a submitted
    /// signal. The semaphore's counter never passes it.
    pub(crate) scheduled: u64,
    /// The host-timeline value of the last submission that waited on or
    /// signalled the fence; 0 before the first.
    pub(crate) last_use: u64,
}

/// A payload whose release waits for a submission.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Retired<P, S> {
    List(P),
    Fence(S),
}

/// What one checked submission hands to Vulkan.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan<P, S> {
    /// The lists' payloads, in submission order.
    pub(crate) lists: Vec<P>,
    /// The semaphore and value to wait for; `None` when there is no wait or
    /// the fence has already reached the value.
    pub(crate) wait: Option<(S, u64)>,
    /// The semaphore and value to signal.
    pub(crate) signal: Option<(S, u64)>,
}

impl<P: Copy> List<P> {
    pub(crate) fn new(payload: P, kind: CommandListKind) -> Self {
        Self {
            payload,
            kind,
            state: ListState::Closed,
            submitted: 0,
            recorded_bytes: 0,
            used: FastSet::default(),
            has_buffers: false,
            has_ranges: false,
            verified_destroy_epoch: AtomicU64::new(0),
            verified_buf_epoch: AtomicU64::new(0),
            verified_range_epoch: AtomicU64::new(0),
            graphics_root: RootState::default(),
            compute_root: RootState::default(),
            active_root: None,
            pushed_root: None,
            draw: DrawState::default(),
        }
    }

    pub(crate) fn root_for(&self, side: ActiveRoot) -> &RootState {
        match side {
            ActiveRoot::Graphics => &self.graphics_root,
            ActiveRoot::Compute => &self.compute_root,
        }
    }

    pub(crate) fn root_for_mut(&mut self, side: ActiveRoot) -> &mut RootState {
        match side {
            ActiveRoot::Graphics => &mut self.graphics_root,
            ActiveRoot::Compute => &mut self.compute_root,
        }
    }

    /// Which root state untyped `set_root_*` / `set_descriptor_table` calls
    /// target on this list.
    pub(crate) fn active_root_side(&self) -> ActiveRoot {
        self.active_root.unwrap_or(match self.kind {
            CommandListKind::Compute => ActiveRoot::Compute,
            _ => ActiveRoot::Graphics,
        })
    }

    pub(crate) fn in_pass(&self) -> bool {
        self.draw.pass.is_some()
    }

    /// Whether `begin` may open the list.
    pub(crate) fn to_begin(&self) -> GpuResult<()> {
        if self.state != ListState::Closed {
            return Err(GpuError::InvalidArgument("command list is already open"));
        }
        Ok(())
    }

    /// The list records into `payload`, which no submission has run.
    pub(crate) fn begun(&mut self, payload: P) {
        self.payload = payload;
        self.submitted = 0;
        self.state = ListState::Recording;
        self.recorded_bytes = 0;
        self.used.clear();
        self.has_buffers = false;
        self.has_ranges = false;
        self.verified_destroy_epoch.store(0, Ordering::Relaxed);
        self.verified_buf_epoch.store(0, Ordering::Relaxed);
        self.verified_range_epoch.store(0, Ordering::Relaxed);
        self.graphics_root.clear();
        self.compute_root.clear();
        self.active_root = None;
        self.pushed_root = None;
        self.draw = DrawState::default();
    }

    #[inline]
    pub(crate) fn note_recorded_bytes(&mut self, bytes: u64) {
        self.recorded_bytes = self.recorded_bytes.saturating_add(bytes);
    }

    /// Lock-free check of whether every entry in `used` is already verified
    /// live at `epochs = (destroy_epoch, buf_destroy_epoch, range_epoch)`.
    #[inline]
    pub(crate) fn is_verified_at(&self, epochs: (u64, u64, u64)) -> bool {
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        if self.used.is_empty() {
            if destroy_epoch != 0 {
                self.verified_destroy_epoch
                    .store(destroy_epoch, Ordering::Relaxed);
                self.verified_buf_epoch.store(buf_epoch, Ordering::Relaxed);
                self.verified_range_epoch
                    .store(range_epoch, Ordering::Relaxed);
            }
            return true;
        }
        destroy_epoch != 0
            && self.verified_destroy_epoch.load(Ordering::Relaxed) == destroy_epoch
            && (!self.has_buffers || self.verified_buf_epoch.load(Ordering::Relaxed) == buf_epoch)
            && (!self.has_ranges
                || self.verified_range_epoch.load(Ordering::Relaxed) == range_epoch)
    }

    pub(crate) fn verify_used(
        &self,
        epochs: (u64, u64, u64),
        live: impl Fn(Used) -> bool,
    ) -> GpuResult<()> {
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        if self.used.is_empty() {
            if destroy_epoch != 0 {
                self.verified_destroy_epoch
                    .store(destroy_epoch, Ordering::Relaxed);
                self.verified_buf_epoch.store(buf_epoch, Ordering::Relaxed);
                self.verified_range_epoch
                    .store(range_epoch, Ordering::Relaxed);
            }
            return Ok(());
        }
        if destroy_epoch != 0
            && self.verified_destroy_epoch.load(Ordering::Relaxed) == destroy_epoch
            && (!self.has_buffers || self.verified_buf_epoch.load(Ordering::Relaxed) == buf_epoch)
            && (!self.has_ranges
                || self.verified_range_epoch.load(Ordering::Relaxed) == range_epoch)
        {
            return Ok(());
        }
        if self.used.iter().any(|&used| !live(used)) {
            return Err(GpuError::InvalidHandle);
        }
        if destroy_epoch != 0 {
            self.verified_destroy_epoch
                .store(destroy_epoch, Ordering::Relaxed);
            self.verified_buf_epoch.store(buf_epoch, Ordering::Relaxed);
            self.verified_range_epoch
                .store(range_epoch, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Whether `list` is recording and only `buf_destroy_epoch` moved since
    /// its last verification (so `buffers_read()` alone suffices).
    #[inline]
    pub(crate) fn only_buffers_stale(&self, epochs: (u64, u64, u64)) -> bool {
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        self.state == ListState::Recording
            && destroy_epoch != 0
            && self.verified_destroy_epoch.load(Ordering::Relaxed) == destroy_epoch
            && self.has_buffers
            && self.verified_buf_epoch.load(Ordering::Relaxed) != buf_epoch
            && (!self.has_ranges
                || self.verified_range_epoch.load(Ordering::Relaxed) == range_epoch)
    }

    /// Whether `list` is recording and only `range_epoch` moved since its last
    /// verification (so `heaps_read()` + `textures_read()` alone suffice).
    #[inline]
    pub(crate) fn only_ranges_stale(&self, epochs: (u64, u64, u64)) -> bool {
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        self.state == ListState::Recording
            && destroy_epoch != 0
            && self.verified_destroy_epoch.load(Ordering::Relaxed) == destroy_epoch
            && (!self.has_buffers || self.verified_buf_epoch.load(Ordering::Relaxed) == buf_epoch)
            && self.has_ranges
            && self.verified_range_epoch.load(Ordering::Relaxed) != range_epoch
    }

    /// Verify only `Used::Buffer` entries when only `buf_destroy_epoch` moved,
    /// avoiding acquiring all five resource tables or scanning `Used::Range`.
    pub(crate) fn verify_buffers_only(
        &self,
        epochs: (u64, u64, u64),
        buf_live: impl Fn(BufferId) -> bool,
    ) -> Option<GpuResult<P>> {
        if self.state != ListState::Recording {
            return Some(Err(NOT_RECORDING));
        }
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        if destroy_epoch == 0
            || self.verified_destroy_epoch.load(Ordering::Relaxed) != destroy_epoch
            || (self.has_ranges && self.verified_range_epoch.load(Ordering::Relaxed) != range_epoch)
        {
            return None;
        }
        for &used in &self.used {
            if let Used::Buffer(buffer) = used {
                if !buf_live(buffer) {
                    return Some(Err(GpuError::InvalidHandle));
                }
            }
        }
        self.verified_buf_epoch.store(buf_epoch, Ordering::Relaxed);
        Some(Ok(self.payload))
    }

    /// Verify only `Used::Range` entries when only `range_epoch` moved,
    /// avoiding acquiring all five resource tables or scanning other entries.
    pub(crate) fn verify_ranges_only(
        &self,
        epochs: (u64, u64, u64),
        mut range_live: impl FnMut(&DescriptorRange) -> bool,
    ) -> Option<GpuResult<P>> {
        if self.state != ListState::Recording {
            return Some(Err(NOT_RECORDING));
        }
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        if destroy_epoch == 0
            || self.verified_destroy_epoch.load(Ordering::Relaxed) != destroy_epoch
            || (self.has_buffers && self.verified_buf_epoch.load(Ordering::Relaxed) != buf_epoch)
        {
            return None;
        }
        if self.has_ranges {
            for &used in &self.used {
                if let Used::Range(range) = used {
                    if !range_live(&range) {
                        return Some(Err(GpuError::InvalidHandle));
                    }
                }
            }
        }
        self.verified_range_epoch
            .store(range_epoch, Ordering::Relaxed);
        Some(Ok(self.payload))
    }

    /// Lock-free fast check: returns `Some(payload)` if the list is recording
    /// and already verified at `epochs` (so the caller need not acquire all
    /// five resource-table read locks).
    #[inline]
    pub(crate) fn is_recording_fast(&self, epochs: (u64, u64, u64)) -> Option<P> {
        if self.state != ListState::Recording {
            return None;
        }
        let (destroy_epoch, buf_epoch, range_epoch) = epochs;
        if self.used.is_empty() {
            if destroy_epoch != 0 {
                self.verified_destroy_epoch
                    .store(destroy_epoch, Ordering::Relaxed);
                self.verified_buf_epoch.store(buf_epoch, Ordering::Relaxed);
                self.verified_range_epoch
                    .store(range_epoch, Ordering::Relaxed);
            }
            return Some(self.payload);
        }
        if destroy_epoch != 0
            && self.verified_destroy_epoch.load(Ordering::Relaxed) == destroy_epoch
            && (!self.has_buffers || self.verified_buf_epoch.load(Ordering::Relaxed) == buf_epoch)
            && (!self.has_ranges
                || self.verified_range_epoch.load(Ordering::Relaxed) == range_epoch)
        {
            Some(self.payload)
        } else {
            None
        }
    }

    pub(crate) fn recording_at(
        &self,
        epochs: (u64, u64, u64),
        live: impl Fn(Used) -> bool,
    ) -> GpuResult<P> {
        if self.state != ListState::Recording {
            return Err(NOT_RECORDING);
        }
        self.verify_used(epochs, live)?;
        Ok(self.payload)
    }

    #[inline]
    pub(crate) fn use_one(&mut self, used: Used) {
        match used {
            Used::Buffer(_) => self.has_buffers = true,
            Used::Range(_) => self.has_ranges = true,
            _ => {}
        }
        self.used.insert(used);
    }

    pub(crate) fn uses(&mut self, resources: &[Used]) {
        for &used in resources {
            self.use_one(used);
        }
    }

    pub(crate) fn ended(&mut self, ok: bool) {
        self.state = if ok {
            ListState::Ready
        } else {
            self.recorded_bytes = 0;
            self.used.clear();
            self.has_buffers = false;
            self.has_ranges = false;
            self.verified_destroy_epoch.store(0, Ordering::Relaxed);
            self.verified_buf_epoch.store(0, Ordering::Relaxed);
            self.verified_range_epoch.store(0, Ordering::Relaxed);
            ListState::Closed
        };
    }

    pub(crate) fn reset(&mut self) {
        self.state = ListState::Closed;
        self.recorded_bytes = 0;
        self.used.clear();
        self.has_buffers = false;
        self.has_ranges = false;
        self.verified_destroy_epoch.store(0, Ordering::Relaxed);
        self.verified_buf_epoch.store(0, Ordering::Relaxed);
        self.verified_range_epoch.store(0, Ordering::Relaxed);
        self.graphics_root.clear();
        self.compute_root.clear();
        self.active_root = None;
        self.pushed_root = None;
        self.draw = DrawState::default();
    }

    pub(crate) fn mark_submitted(&mut self, value: u64) {
        self.state = ListState::Closed;
        self.submitted = value;
        self.recorded_bytes = 0;
        self.used.clear();
        self.has_buffers = false;
        self.has_ranges = false;
        self.verified_destroy_epoch.store(0, Ordering::Relaxed);
        self.verified_buf_epoch.store(0, Ordering::Relaxed);
        self.verified_range_epoch.store(0, Ordering::Relaxed);
    }
}

/// Every command list of one host, and the payloads retired against a
/// submission. Fences live in [`Fences`], under their own lock.
pub(crate) struct Commands<P, S> {
    lists: Registry<CommandListTag, List<P>>,
    retired: Vec<(u64, Retired<P, S>)>,
}

impl<P: Copy, S: Clone> Commands<P, S> {
    pub(crate) fn new() -> Self {
        Self {
            lists: Registry::new(),
            retired: Vec::new(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn create_list(&mut self, payload: P, kind: CommandListKind) -> CommandListId {
        self.lists.insert(List::new(payload, kind))
    }

    /// The kind and active root state of `list`, which the caller has just
    /// found recording.
    #[allow(dead_code)]
    pub(crate) fn root(
        &mut self,
        list: CommandListId,
    ) -> GpuResult<(CommandListKind, &mut RootState)> {
        let entry = self.lists.get_mut(list)?;
        let kind = entry.kind;
        let side = entry.active_root_side();
        Ok((kind, entry.root_for_mut(side)))
    }

    /// The kind, active root state and draw state of `list`, which the caller
    /// has just found recording.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn state(
        &mut self,
        list: CommandListId,
    ) -> GpuResult<(CommandListKind, &mut RootState, &mut DrawState)> {
        let entry = self.lists.get_mut(list)?;
        let kind = entry.kind;
        let root = match entry.active_root_side() {
            ActiveRoot::Graphics => &mut entry.graphics_root,
            ActiveRoot::Compute => &mut entry.compute_root,
        };
        Ok((kind, root, &mut entry.draw))
    }

    /// Whether `list` has a render pass open.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn in_pass(&self, list: CommandListId) -> bool {
        self.lists.get(list).is_ok_and(List::in_pass)
    }

    /// Release `item` once host-timeline `value` completes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn retire(&mut self, value: u64, item: Retired<P, S>) {
        self.retired.push((value, item));
    }

    #[cfg(test)]
    pub(crate) fn list(&self, list: CommandListId) -> GpuResult<&List<P>> {
        self.lists.get(list)
    }

    /// Remove `list`. Returns its payload to release now, or `None` when the
    /// id is stale or a submission that ran the list has not completed by
    /// `completed`; then the payload is retired against that submission.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn destroy_list(&mut self, list: CommandListId, completed: u64) -> Option<P> {
        let entry = self.lists.remove(list)?;
        if entry.submitted > completed {
            self.retired
                .push((entry.submitted, Retired::List(entry.payload)));
            None
        } else {
            Some(entry.payload)
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn to_begin(&self, list: CommandListId) -> GpuResult<()> {
        self.lists.get(list)?.to_begin()
    }

    /// `begin` opened the list on `payload`, or on the one it had. Called
    /// under the same lock as the [`Commands::to_begin`] that allowed it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn begun(&mut self, list: CommandListId, payload: Option<P>) {
        if let Ok(entry) = self.lists.get_mut(list) {
            entry.begun(payload.unwrap_or(entry.payload));
        }
    }

    /// The payload of a recording list whose recorded resources all still
    /// exist; `live` answers whether an id names a resource.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn recording(
        &self,
        list: CommandListId,
        live: impl Fn(Used) -> bool,
    ) -> GpuResult<P> {
        self.recording_at(list, (0, 0, 0), live)
    }

    /// Same as [`Commands::recording`], skipping the full `used` scan in O(1)
    /// when `epochs = (destroy_epoch, buf_destroy_epoch, range_epoch)` match the
    /// last verified epochs on `list` (non-zero epochs).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn recording_at(
        &self,
        list: CommandListId,
        epochs: (u64, u64, u64),
        live: impl Fn(Used) -> bool,
    ) -> GpuResult<P> {
        self.lists.get(list)?.recording_at(epochs, live)
    }

    /// The list recorded a command that uses `resources`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn uses(&mut self, list: CommandListId, resources: &[Used]) {
        if let Ok(entry) = self.lists.get_mut(list) {
            entry.uses(resources);
        }
    }

    /// `end` ended the command buffer (`ok`), or Vulkan failed to and the
    /// recording is lost.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn ended(&mut self, list: CommandListId, ok: bool) {
        if let Ok(entry) = self.lists.get_mut(list) {
            entry.ended(ok);
        }
    }

    /// Discard the recording and close the list. The command buffer itself is
    /// reset by the next `begin`, after its last submission completes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reset(&mut self, list: CommandListId) -> GpuResult<()> {
        self.lists.get_mut(list)?.reset();
        Ok(())
    }

    /// Dispose of a fence [`Fences::destroy_fence`] removed, like
    /// [`Commands::destroy_list`]: its semaphore to release now, or `None`
    /// when a submission that used it has not completed by `completed` and
    /// the semaphore is retired against that submission.
    pub(crate) fn release_fence(&mut self, removed: Option<(u64, S)>, completed: u64) -> Option<S> {
        let (last_use, semaphore) = removed?;
        if last_use > completed {
            self.retired.push((last_use, Retired::Fence(semaphore)));
            None
        } else {
            Some(semaphore)
        }
    }

    /// Check a whole submission without changing anything, in `MockHost`'s
    /// order: the batch, each list and the resources it recorded, the wait,
    /// then the signal.
    ///
    /// `fences` is the host's fence registry. `live` answers whether an id still
    /// names a resource, `counter` reads a fence's completed value, and `max_step` is the device's
    /// `maxTimelineSemaphoreValueDifference`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plan(
        &self,
        desc: &SubmitDesc<'_>,
        fences: &Fences<S>,
        live: impl Fn(Used) -> bool,
        counter: impl Fn(S) -> GpuResult<u64>,
        max_step: u64,
    ) -> GpuResult<Plan<P, S>> {
        self.plan_at(desc, fences, (0, 0, 0), live, counter, max_step)
    }

    /// Same as [`Commands::plan`], skipping redundant liveness scans on lists
    /// already verified at `epochs = (destroy_epoch, range_epoch)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plan_at(
        &self,
        desc: &SubmitDesc<'_>,
        fences: &Fences<S>,
        epochs: (u64, u64, u64),
        live: impl Fn(Used) -> bool,
        counter: impl Fn(S) -> GpuResult<u64>,
        max_step: u64,
    ) -> GpuResult<Plan<P, S>> {
        if desc.is_empty() {
            return Err(GpuError::InvalidArgument("empty submission"));
        }
        for (index, list) in desc.command_lists.iter().enumerate() {
            if desc.command_lists[..index].contains(list) {
                // A one-time-submit command buffer runs once per submission.
                return Err(GpuError::InvalidArgument(
                    "duplicate command list in submission",
                ));
            }
        }
        let mut lists = Vec::with_capacity(desc.command_lists.len());
        for &list in desc.command_lists {
            let entry = self.lists.get(list)?;
            if entry.state != ListState::Ready {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            entry.verify_used(epochs, &live)?;
            lists.push(entry.payload);
        }
        let (wait, signal) = fences.plan_fences(desc, counter, max_step)?;
        Ok(Plan {
            lists,
            wait,
            signal,
        })
    }

    /// Commit the lists of a planned submission that `vkQueueSubmit2` accepted
    /// as host-timeline `value`: they close. The fences remember it through
    /// [`Fences::submitted_fences`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn submitted(&mut self, desc: &SubmitDesc<'_>, value: u64) {
        for &list in desc.command_lists {
            if let Ok(entry) = self.lists.get_mut(list) {
                entry.mark_submitted(value);
            }
        }
    }

    /// Whether any retired payload is still waiting for a submission.
    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Every retired payload whose submission is at or below `completed`.
    pub(crate) fn due(&mut self, completed: u64) -> Vec<Retired<P, S>> {
        let (due, keep): (Vec<_>, Vec<_>) = self
            .retired
            .drain(..)
            .partition(|&(value, _)| value <= completed);
        self.retired = keep;
        due.into_iter().map(|(_, item)| item).collect()
    }

    /// Every list payload still held, live or retired, for the host's teardown
    /// once the device is idle.
    pub(crate) fn drain(&mut self) -> Vec<Retired<P, S>> {
        let mut all: Vec<_> = self.retired.drain(..).map(|(_, item)| item).collect();
        all.extend(self.lists.drain().map(|list| Retired::List(list.payload)));
        all
    }
}

/// Every fence of one host. They live apart from [`Commands`], under their
/// own lock, so a fence query or wait never takes the submission lock.
pub(crate) struct Fences<S> {
    fences: Registry<FenceTag, Fence<S>>,
}

/// Whether [`Fences::signal_fence`] can signal directly from the host or must
/// enqueue a signal-only queue submission to order behind a pending GPU signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SignalPath {
    Host,
    Queue,
}

impl<S: Clone> Fences<S> {
    pub(crate) fn new() -> Self {
        Self {
            fences: Registry::new(),
        }
    }

    pub(crate) fn create_fence(&mut self, semaphore: S, initial: u64) -> FenceId {
        self.fences.insert(Fence {
            semaphore,
            scheduled: initial,
            last_use: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn fence_entry(&self, fence: FenceId) -> GpuResult<&Fence<S>> {
        self.fences.get(fence)
    }

    #[cfg(test)]
    pub(crate) fn schedule_for_test(&mut self, fence: FenceId, value: u64) {
        if let Ok(entry) = self.fences.get_mut(fence) {
            entry.scheduled = value;
        }
    }

    /// The semaphore of a live fence, which a caller clones out so it can
    /// query or wait on it without holding the registry.
    pub(crate) fn fence(&self, fence: FenceId) -> GpuResult<S> {
        Ok(self.fences.get(fence)?.semaphore.clone())
    }

    /// Remove `fence`. Returns the host-timeline value of its last use and
    /// its semaphore, for [`Commands::release_fence`] to release or retire;
    /// `None` when the id is stale.
    pub(crate) fn destroy_fence(&mut self, fence: FenceId) -> Option<(u64, S)> {
        let entry = self.fences.remove(fence)?;
        Some((entry.last_use, entry.semaphore))
    }

    /// Validate the wait and signal fences of a submission and return their
    /// semaphore/value pairs. Shared between [`Commands::plan_at`] and
    /// `VkHost::submit`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plan_fences(
        &self,
        desc: &SubmitDesc<'_>,
        counter: impl Fn(S) -> GpuResult<u64>,
        max_step: u64,
    ) -> GpuResult<(Option<(S, u64)>, Option<(S, u64)>)> {
        self.plan_fences_with_hints(desc, counter, max_step, None, None, |_, _| false)
    }

    /// Like [`Self::plan_fences`], accepting pre-queried monotonic lower-bound
    /// semaphore counter hints captured outside the submission lock so the
    /// common path avoids querying Vulkan under the lock.
    pub(crate) fn plan_fences_with_hints(
        &self,
        desc: &SubmitDesc<'_>,
        counter: impl Fn(S) -> GpuResult<u64>,
        max_step: u64,
        wait_hint: Option<(&S, u64)>,
        signal_hint: Option<(&S, u64)>,
        same_semaphore: impl Fn(&S, &S) -> bool,
    ) -> GpuResult<(Option<(S, u64)>, Option<(S, u64)>)> {
        let wait = match desc.wait {
            Some(wait) => {
                let fence = self.fences.get(wait.fence)?;
                if wait.value > fence.scheduled {
                    return Err(GpuError::InvalidArgument(
                        "submission waits on a value that was never signalled",
                    ));
                }
                Some((fence.semaphore.clone(), wait.value, fence.scheduled))
            }
            None => None,
        };
        let signal = match desc.signal {
            Some(signal) => {
                let fence = self.fences.get(signal.fence)?;
                if signal.value <= fence.scheduled {
                    return Err(GpuError::InvalidArgument(
                        "fence signal does not advance the fence",
                    ));
                }
                // Because a timeline counter only moves forward, a pre-queried
                // `c_before` satisfies `c_now >= c_before`, so
                // `signal.value - c_before <= max_step` proves the live check
                // passes without re-querying Vulkan under the submission lock.
                let hint_ok = signal_hint.is_some_and(|(hint_sem, c_before)| {
                    same_semaphore(hint_sem, &fence.semaphore)
                        && signal.value.saturating_sub(c_before) <= max_step
                });
                // The counter never passes `scheduled`, so this is the real
                // distance; one above the device's limit is invalid usage.
                if !hint_ok
                    && signal
                        .value
                        .saturating_sub(counter(fence.semaphore.clone())?)
                        > max_step
                {
                    return Err(GpuError::InvalidArgument(
                        "fence signal is too far ahead of the fence",
                    ));
                }
                Some((fence.semaphore.clone(), signal.value))
            }
            None => None,
        };
        // A value the fence already reached needs no queue wait, and leaving
        // it out keeps every waited value within `max_step` of the counter.
        let wait = match wait {
            Some((semaphore, value, scheduled)) => {
                match wait_hint.filter(|(hint_sem, _)| same_semaphore(hint_sem, &semaphore)) {
                    Some((_, c_before)) if c_before >= value => None,
                    Some((_, c_before))
                        if value.saturating_sub(c_before) <= max_step
                            && scheduled.saturating_sub(value) <= max_step =>
                    {
                        Some((semaphore, value))
                    }
                    _ => {
                        if counter(semaphore.clone())? < value {
                            Some((semaphore, value))
                        } else {
                            None
                        }
                    }
                }
            }
            None => None,
        };
        Ok((wait, signal))
    }

    /// How [`Fences::signal_fence`] signals the underlying semaphore.
    ///
    /// - [`SignalPath::Host`]: no queue signal is pending (`counter >= scheduled`),
    ///   so calling `vkSignalSemaphore` directly from the host is valid.
    /// - [`SignalPath::Queue`]: a queue signal is still in flight
    ///   (`counter < scheduled`), so the caller must enqueue a signal-only
    ///   submission to preserve FIFO ordering and avoid
    ///   `VUID-VkSemaphoreSignalInfo-value-03259`.
    pub(crate) fn signal_fence(
        &mut self,
        fence: FenceId,
        value: u64,
        counter: impl FnOnce(&S) -> GpuResult<u64>,
        max_step: u64,
        signal: impl FnOnce(&S, u64, SignalPath) -> GpuResult<Option<u64>>,
    ) -> GpuResult<()> {
        let entry = self.fences.get_mut(fence)?;
        if value <= entry.scheduled {
            return Ok(());
        }
        let current = counter(&entry.semaphore)?;
        // The counter never passes `scheduled`, so this is the real distance;
        // one above the device's limit is invalid usage.
        if value.saturating_sub(current) > max_step {
            return Err(GpuError::InvalidArgument(
                "fence signal is too far ahead of the fence",
            ));
        }
        let path = if current < entry.scheduled {
            SignalPath::Queue
        } else {
            SignalPath::Host
        };
        let timeline_use = signal(&entry.semaphore, value, path)?;
        entry.scheduled = value;
        if let Some(use_value) = timeline_use {
            entry.last_use = use_value;
        }
        Ok(())
    }

    /// Commit the fence side of a planned submission that `vkQueueSubmit2`
    /// accepted as host-timeline `value`.
    pub(crate) fn submitted_fences(&mut self, desc: &SubmitDesc<'_>, value: u64) {
        if let Some(wait) = desc.wait {
            if let Ok(fence) = self.fences.get_mut(wait.fence) {
                fence.last_use = value;
            }
        }
        if let Some(signal) = desc.signal {
            if let Ok(fence) = self.fences.get_mut(signal.fence) {
                fence.scheduled = signal.value;
                fence.last_use = value;
            }
        }
    }

    /// Every fence's semaphore, for the host's teardown once the device is
    /// idle.
    pub(crate) fn drain(&mut self) -> Vec<S> {
        self.fences.drain().map(|fence| fence.semaphore).collect()
    }
}
/// Whether `[offset, offset + size)` is a non-empty range inside `capacity`
/// bytes.
fn range_inside(offset: u64, size: u64, capacity: u64) -> bool {
    size != 0 && offset.checked_add(size).is_some_and(|end| end <= capacity)
}

/// The neutral rules of a buffer copy, in `MockHost`'s order: the source's
/// handle, usage and range, the destination's, then overlap. `desc` looks a
/// buffer up.
pub(crate) fn check_copy(
    copy: &BufferCopy,
    desc: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<()> {
    let src = desc(copy.src.buffer)?;
    if !src.usage.copy_source {
        return Err(GpuError::InvalidArgument(
            "source buffer is not a copy source",
        ));
    }
    if !range_inside(copy.src.offset, copy.src.size, src.size) {
        return Err(GpuError::OutOfRange);
    }
    let dst = desc(copy.dst_buffer)?;
    if !dst.usage.copy_dest {
        return Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination",
        ));
    }
    if !range_inside(copy.dst_offset, copy.src.size, dst.size) {
        return Err(GpuError::OutOfRange);
    }
    if copy.overlaps() {
        return Err(GpuError::InvalidArgument("overlapping buffer copy"));
    }
    Ok(())
}

/// Validate a repeating 32-bit buffer fill against RFC 0025 section 3.2
/// (rules 3–7).
pub(crate) fn check_fill_buffer(
    fill: &BufferFill,
    desc: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<()> {
    let dst = desc(fill.buffer)?;
    if !dst.usage.copy_dest {
        return Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination",
        ));
    }
    if fill.offset % 4 != 0 {
        return Err(GpuError::InvalidArgument(
            "fill offset must be 4-byte aligned",
        ));
    }
    if fill.size == 0 || fill.size % 4 != 0 {
        return Err(GpuError::InvalidArgument(
            "fill size must be non-zero and 4-byte aligned",
        ));
    }
    if fill.offset >= dst.size
        || fill
            .offset
            .checked_add(fill.size)
            .is_none_or(|end| end > dst.size)
    {
        return Err(GpuError::OutOfRange);
    }
    Ok(())
}

/// A neutral state as the host's D3D12-state translator names it for a
/// buffer.
pub(crate) fn buffer_state(state: ResourceState) -> GpuResult<VkState> {
    Ok(match state {
        // Contents not preserved: there is no earlier access to wait for.
        ResourceState::Undefined | ResourceState::Common => VkState::Common,
        // Every shader stage reads it; the stage list includes the pixel
        // stage.
        ResourceState::ShaderResource => VkState::NonPixelShaderResource,
        ResourceState::UnorderedAccess => VkState::UnorderedAccess,
        ResourceState::CopySource => VkState::CopySource,
        ResourceState::CopyDest => VkState::CopyDest,
        // D3D12 keeps vertex and constant buffers in one state; the wider
        // scope covers both.
        ResourceState::VertexBuffer => VkState::VertexAndConstantBuffer,
        ResourceState::IndexBuffer => VkState::IndexBuffer,
        ResourceState::IndirectArgument => VkState::IndirectArgument,
        ResourceState::RenderTarget
        | ResourceState::DepthStencilRead
        | ResourceState::DepthStencilWrite
        | ResourceState::Present => {
            return Err(GpuError::InvalidArgument(
                "buffer barrier names a texture state",
            ))
        }
        _ => return Err(GpuError::Unsupported("resource state")),
    })
}

/// One checked barrier, translated for the recorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Checked {
    Buffer(BufferId, VkState, VkState),
    Texture(TextureBarrier),
}

impl Checked {
    pub(crate) fn used(&self) -> Used {
        match *self {
            Checked::Buffer(buffer, ..) => Used::Buffer(buffer),
            Checked::Texture(barrier) => Used::Texture(barrier.texture),
        }
    }
}

/// Check a whole barrier batch before any of it is recorded: each target's
/// handle, then its window and states. Returns the translated barriers in
/// order. `buffer` and `texture` look a description up.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_barriers(
    barriers: &[Barrier],
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    texture: impl Fn(TextureId) -> GpuResult<TextureDesc>,
) -> GpuResult<Vec<Checked>> {
    check_barriers_with_separate(barriers, buffer, texture, false)
}

/// Validate a single barrier against `buffer`/`texture` lookups.
pub(crate) fn check_barrier_with_separate(
    barrier: &Barrier,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    texture: impl Fn(TextureId) -> GpuResult<TextureDesc>,
    separate_depth_stencil: bool,
) -> GpuResult<Checked> {
    match barrier.target {
        BarrierTarget::Buffer(id) => {
            buffer(id)?;
            if barrier.after == ResourceState::Undefined {
                return Err(GpuError::InvalidArgument("barrier to the undefined state"));
            }
            Ok(Checked::Buffer(
                id,
                buffer_state(barrier.before)?,
                buffer_state(barrier.after)?,
            ))
        }
        BarrierTarget::Texture {
            texture: id,
            subresource,
        } => check_texture_barrier_with_separate(
            &texture(id)?,
            id,
            subresource,
            barrier.before,
            barrier.after,
            separate_depth_stencil,
        )
        .map(Checked::Texture),
    }
}

/// Same as [`check_barriers`], with `separate_depth_stencil` forwarded to
/// [`check_texture_barrier_with_separate`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_barriers_with_separate(
    barriers: &[Barrier],
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    texture: impl Fn(TextureId) -> GpuResult<TextureDesc>,
    separate_depth_stencil: bool,
) -> GpuResult<Vec<Checked>> {
    barriers
        .iter()
        .map(|barrier| {
            check_barrier_with_separate(barrier, &buffer, &texture, separate_depth_stencil)
        })
        .collect()
}
