//! Every pipeline the host creates goes through [`PipelineMaker`]: into the
//! `VkPipelineCache`, or, once a [`PipelineBinaryStore`] is set, by way of it.
//!
//! With a store, a pipeline is looked up by the driver's pipeline key and by a
//! hash of what its create info says (see [`super::pipeline_content`]). A hit is
//! created from the binaries and compiles nothing. A miss is looked for in the
//! places [`super::binary_route`] names and compiles only if none has it. No
//! failure of the store, of a capture or of a record keeps a pipeline from
//! being made.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use ash::vk;
use gantry_host_api::pipeline_binary::{PipelineBinary, PipelineBinaryStore};
use gantry_host_api::{GpuError, GpuResult};

use super::binary_reader::{to_stored, Held, Reader};
use super::binary_route::{self, Once, Places};
use super::pipeline_content::{self, LayoutShape, CONTENT_BYTES};
use crate::pipeline_binary::{self, Binary, BinarySet, Key, PipelineBinaries};

/// A pipeline create info the maker can ask a key for and create.
pub(super) trait CreateInfo: Copy {
    fn flags(&self) -> vk::PipelineCreateFlags;
    fn p_next(&mut self) -> &mut *const c_void;
    fn layout(&self) -> vk::PipelineLayout;
    /// The hash of what this says, where all of it can be read.
    ///
    /// # Safety
    /// Everything the info points to is live.
    unsafe fn content(&self, layout: LayoutShape) -> Option<[u8; CONTENT_BYTES]>;
    /// # Safety
    /// Everything the info points to is live.
    unsafe fn create(
        &self,
        device: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result>;
}

impl CreateInfo for vk::ComputePipelineCreateInfo<'_> {
    fn flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn p_next(&mut self) -> &mut *const c_void {
        &mut self.p_next
    }

    fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    unsafe fn content(&self, layout: LayoutShape) -> Option<[u8; CONTENT_BYTES]> {
        // SAFETY: the caller's promise.
        unsafe { pipeline_content::compute(self, layout) }
    }

    unsafe fn create(
        &self,
        device: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the caller's promise.
        unsafe { device.create_compute_pipelines(cache, std::slice::from_ref(self), None) }
            .map(|pipelines| pipelines[0])
            .map_err(|(_, result)| result)
    }
}

impl CreateInfo for vk::GraphicsPipelineCreateInfo<'_> {
    fn flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn p_next(&mut self) -> &mut *const c_void {
        &mut self.p_next
    }

    fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    unsafe fn content(&self, layout: LayoutShape) -> Option<[u8; CONTENT_BYTES]> {
        // SAFETY: the caller's promise.
        unsafe { pipeline_content::graphics(self, layout) }
    }

    unsafe fn create(
        &self,
        device: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the caller's promise.
        unsafe { device.create_graphics_pipelines(cache, std::slice::from_ref(self), None) }
            .map(|pipelines| pipelines[0])
            .map_err(|(_, result)| result)
    }
}

/// One pipeline as the store knows it: the driver's key and the content hash.
type Lookup = (Key, [u8; CONTENT_BYTES]);

/// Pipelines that are not tried again while the host lives.
#[derive(Default)]
struct GivenUp {
    /// The driver would not take the stored record.
    loads: HashSet<Lookup>,
    /// Capturing failed, or a refused record has been replaced once.
    captures: HashSet<Lookup>,
}

/// What the device allows beyond binaries themselves.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Abilities {
    /// The driver may be asked for the binaries its own cache holds. Not under
    /// a validation layer, which alters the create info the driver is asked
    /// about, so the answer could be another pipeline's.
    pub(super) driver_binaries: bool,
    /// A creation can be told to fail instead of compiling.
    pub(super) cache_control: bool,
}

pub(super) struct PipelineMaker {
    cache: vk::PipelineCache,
    abilities: Abilities,
    /// The application's old driver cache, once a pipeline needed it.
    old: Once<vk::PipelineCache>,
    reader: Reader,
    /// The driver has so far held the binaries of what it compiled.
    ask_after_compile: AtomicBool,
    /// The extension, where the device has it and does not ask applications to
    /// leave its binaries in its own cache.
    binaries: Option<PipelineBinaries>,
    store: OnceLock<Arc<dyn PipelineBinaryStore>>,
    /// What each layout handed to [`PipelineMaker::create`] was made of.
    layouts: RwLock<HashMap<vk::PipelineLayout, LayoutShape>>,
    given_up: Mutex<GivenUp>,
}

impl PipelineMaker {
    pub(super) fn new(
        cache: vk::PipelineCache,
        binaries: Option<PipelineBinaries>,
        abilities: Abilities,
    ) -> Self {
        Self {
            cache,
            abilities,
            old: Once::default(),
            reader: Reader::default(),
            ask_after_compile: AtomicBool::new(abilities.driver_binaries),
            binaries,
            store: OnceLock::new(),
            layouts: RwLock::default(),
            given_up: Mutex::default(),
        }
    }

    pub(super) fn set_store(&self, store: Arc<dyn PipelineBinaryStore>) -> GpuResult<()> {
        let Some(binaries) = &self.binaries else {
            return Err(GpuError::Unsupported("pipeline binaries"));
        };
        if self.store.get().is_some() {
            return Err(GpuError::InvalidArgument("a pipeline binary store is set"));
        }
        let driver_key = binaries.global_key().map_err(super::vk_error)?;
        store
            .open(driver_key.as_bytes())
            .map_err(|_| GpuError::InvalidArgument("the pipeline binary store did not open"))?;
        self.store
            .set(store)
            .map_err(|_| GpuError::InvalidArgument("a pipeline binary store is set"))
    }

    /// Whether shader stages carry their SPIR-V themselves (maintenance5)
    /// instead of naming a `VkShaderModule`.
    pub(super) fn inline_shaders(&self) -> bool {
        self.store.get().is_some()
    }

    /// Say what `layout` was made of, before creating a pipeline on it. One
    /// that was never named is made without the store.
    pub(super) fn note_layout(&self, layout: vk::PipelineLayout, shape: LayoutShape) {
        self.layouts
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(layout, shape);
    }

    /// A `VkShaderModule` was created. With a store every stage carries its
    /// own SPIR-V, so there should be none, and the store is told of each.
    pub(super) fn module_created(&self) {
        if let Some(store) = self.store.get() {
            store.module_created();
        }
    }

    fn content<I: CreateInfo>(&self, info: &I) -> Option<[u8; CONTENT_BYTES]> {
        let shape = *self
            .layouts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&info.layout())?;
        // SAFETY: the caller of `create` built `info` over live objects.
        unsafe { info.content(shape) }
    }

    fn given_up(&self) -> std::sync::MutexGuard<'_, GivenUp> {
        self.given_up.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The old cache, loaded when first wanted and only once.
    fn old_cache(
        &self,
        device: &ash::Device,
        store: &Arc<dyn PipelineBinaryStore>,
    ) -> Option<vk::PipelineCache> {
        self.old.get(|| {
            let bytes = store.old_cache()?;
            let info = vk::PipelineCacheCreateInfo::default().initial_data(&bytes);
            // SAFETY: a complete create info.
            unsafe { device.create_pipeline_cache(&info, None) }.ok()
        })
    }

    /// Wait until every pipeline made so far is with the store.
    pub(super) fn wait_for_store(&self) {
        self.reader.wait();
    }

    /// Destroy what the maker made itself. Nothing may be creating.
    pub(super) fn destroy(&mut self, device: &ash::Device) {
        self.reader.finish();
        if let Some(cache) = self.old.take() {
            // SAFETY: the device is live and nothing uses the cache.
            unsafe { device.destroy_pipeline_cache(cache, None) };
        }
    }

    /// Create the one pipeline `info` describes. Its `flags` and chain say the
    /// same whichever way it is made. No lock is held across a driver call.
    pub(super) fn create<I: CreateInfo>(
        &self,
        device: &ash::Device,
        info: &I,
    ) -> Result<vk::Pipeline, vk::Result> {
        let Some(store) = self.store.get() else {
            // SAFETY: the caller built `info` over live objects.
            return unsafe { info.create(device, self.cache) };
        };
        let known = self.binaries.as_ref().and_then(|binaries| {
            let content = self.content(info);
            if content.is_none() {
                store.unreadable();
            }
            Some((binaries, content?))
        });
        let Some((binaries, content)) = known else {
            let cache = self.old_cache(device, store).unwrap_or(self.cache);
            // SAFETY: as above.
            return unsafe { info.create(device, cache) };
        };
        let lookup = chained(info, vk::PipelineCreateFlags2KHR::empty(), |keyed| {
            // SAFETY: a complete create info that outlives the call.
            unsafe { binaries.pipeline_key(std::ptr::from_ref(keyed).cast()) }
        })
        .ok()
        .map(|key| (key, content));
        let mut attempt = Attempt {
            maker: self,
            device,
            binaries,
            store,
            info,
            content,
            lookup,
        };
        let (pipeline, origin) = binary_route::find(&mut attempt, &self.ask_after_compile)?;
        store.made(origin);
        Ok(pipeline)
    }
}

/// `info` as it is handed to the driver: with its flags, and `extra`, in the
/// wider structure, the only one the capture flag exists in.
fn chained<I: CreateInfo, R>(
    info: &I,
    extra: vk::PipelineCreateFlags2KHR,
    with: impl FnOnce(&I) -> R,
) -> R {
    let legacy = u64::from(info.flags().as_raw());
    let mut wide = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2KHR::from_raw(legacy) | extra);
    let mut keyed = *info;
    wide.p_next = *keyed.p_next();
    *keyed.p_next() = (&raw const wide).cast();
    with(&keyed)
}

/// One pipeline being looked for.
struct Attempt<'a, I> {
    maker: &'a PipelineMaker,
    device: &'a ash::Device,
    binaries: &'a PipelineBinaries,
    store: &'a Arc<dyn PipelineBinaryStore>,
    info: &'a I,
    content: [u8; CONTENT_BYTES],
    /// `None` where the driver gave no key: the pipeline is then neither
    /// looked up nor stored.
    lookup: Option<Lookup>,
}

impl<I: CreateInfo> Attempt<'_, I> {
    /// What the store may be given for this pipeline, unless it has been tried.
    fn open_lookup(&self) -> Option<Lookup> {
        self.lookup.filter(|lookup| {
            // A statement of its own, so that the lock is free again before the
            // application's code runs.
            let given_up = self.maker.given_up().captures.contains(lookup);
            !given_up && self.store.wants(lookup.0.as_bytes(), &self.content)
        })
    }

    fn saved(&self, lookup: Lookup) {
        let mut given_up = self.maker.given_up();
        if given_up.loads.contains(&lookup) {
            // A refused record is replaced once, not on every creation.
            given_up.captures.insert(lookup);
        }
    }

    /// The binaries the driver holds for this pipeline, where it may be asked.
    fn held_by_driver(&self) -> Option<BinarySet> {
        if !self.maker.abilities.driver_binaries {
            return None;
        }
        chained(self.info, vk::PipelineCreateFlags2KHR::empty(), |keyed| {
            // SAFETY: a complete create info that outlives the call.
            unsafe {
                self.binaries
                    .from_driver_cache(std::ptr::from_ref(keyed).cast())
            }
        })
        .ok()
    }

    /// Have the reader give `set` to the store.
    fn hand_over(&self, lookup: Lookup, set: BinarySet) {
        let held = Held {
            set,
            key: lookup.0,
            content: self.content,
        };
        self.maker.reader.send(held, self.store);
        self.saved(lookup);
    }

    fn plain(&self) -> Result<vk::Pipeline, vk::Result> {
        chained(self.info, vk::PipelineCreateFlags2KHR::empty(), |keyed| {
            // SAFETY: a complete create info that outlives the call.
            unsafe { keyed.create(self.device, vk::PipelineCache::null()) }
        })
    }
}

impl<I: CreateInfo> Places for Attempt<'_, I> {
    type Pipeline = vk::Pipeline;
    type Error = vk::Result;

    fn store(&mut self) -> Option<vk::Pipeline> {
        let lookup = self
            .lookup
            .filter(|lookup| !self.maker.given_up().loads.contains(lookup))?;
        let record = self.store.load(lookup.0.as_bytes(), &self.content)?;
        let made = chained(self.info, vk::PipelineCreateFlags2KHR::empty(), |keyed| {
            from_record(self.device, self.binaries, *keyed, record)
        });
        match made {
            Ok(pipeline) => Some(pipeline),
            Err(_) => {
                self.maker.given_up().loads.insert(lookup);
                self.store.refused(lookup.0.as_bytes(), &self.content);
                None
            }
        }
    }

    fn driver_binaries(&mut self) -> Option<vk::Pipeline> {
        let lookup = self.open_lookup()?;
        let set = self.held_by_driver()?;
        // Stored only once the driver has made a pipeline from them.
        let pipeline = chained(self.info, vk::PipelineCreateFlags2KHR::empty(), |keyed| {
            from_set(self.device, *keyed, &set)
        })
        .ok()?;
        self.hand_over(lookup, set);
        Some(pipeline)
    }

    fn old_cache(&mut self) -> Option<(vk::Pipeline, bool)> {
        // Without cache control a compile could not be told from a hit.
        if !self.maker.abilities.cache_control {
            return None;
        }
        let cache = self.maker.old_cache(self.device, self.store)?;
        let fail_on_compile = vk::PipelineCreateFlags2KHR::from_raw(u64::from(
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED.as_raw(),
        ));
        let pipeline = chained(self.info, fail_on_compile, |keyed| {
            // SAFETY: a complete create info that outlives the call.
            unsafe { keyed.create(self.device, cache) }
        })
        .ok()?;
        let saved = self.keep();
        Some((pipeline, saved))
    }

    fn wanted(&self) -> bool {
        self.open_lookup().is_some()
    }

    fn keep(&mut self) -> bool {
        let Some(lookup) = self.open_lookup() else {
            return false;
        };
        let Some(set) = self.held_by_driver() else {
            return false;
        };
        self.hand_over(lookup, set);
        true
    }

    fn compile(&mut self) -> Result<vk::Pipeline, vk::Result> {
        self.plain()
    }

    fn capture(&mut self) -> Result<vk::Pipeline, vk::Result> {
        let Some(lookup) = self.open_lookup() else {
            return self.plain();
        };
        let captured = chained(self.info, pipeline_binary::capture_flags(), |keyed| {
            // SAFETY: as above; capture requires no cache, and none is given.
            unsafe { keyed.create(self.device, vk::PipelineCache::null()) }
        });
        let Ok(pipeline) = captured else {
            // A pipeline that cannot be captured must still be made.
            self.maker.given_up().captures.insert(lookup);
            return self.plain();
        };
        match self.binaries.take_captured(pipeline) {
            Ok(binaries) => {
                self.store.save(
                    lookup.0.as_bytes(),
                    &self.content,
                    binaries.into_iter().map(to_stored).collect(),
                );
                self.saved(lookup);
            }
            Err(_) => {
                self.maker.given_up().captures.insert(lookup);
            }
        }
        Ok(pipeline)
    }

    fn discard(&mut self, pipeline: vk::Pipeline) {
        // SAFETY: made just now and given to no one.
        unsafe { self.device.destroy_pipeline(pipeline, None) };
    }
}

/// The pipeline of `keyed`, from a stored record.
fn from_record<I: CreateInfo>(
    device: &ash::Device,
    binaries: &PipelineBinaries,
    mut keyed: I,
    record: Vec<PipelineBinary>,
) -> Result<vk::Pipeline, vk::Result> {
    let record = record
        .into_iter()
        .map(|binary| {
            Some(Binary {
                key: Key::new(&binary.key)?,
                data: binary.data,
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let set = binaries.create(&record)?;
    from_set(device, keyed, &set)
}

/// The pipeline of `keyed`, from live binary objects.
fn from_set<I: CreateInfo>(
    device: &ash::Device,
    mut keyed: I,
    set: &BinarySet,
) -> Result<vk::Pipeline, vk::Result> {
    let link = set.link(*keyed.p_next());
    *keyed.p_next() = link.as_p_next();
    // SAFETY: the binaries and the chain live across the call, with no cache.
    unsafe { keyed.create(device, vk::PipelineCache::null()) }
}
