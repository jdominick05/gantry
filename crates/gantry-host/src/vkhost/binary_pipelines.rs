//! Every pipeline the host creates goes through [`PipelineMaker`]: into the
//! `VkPipelineCache`, or, once a [`PipelineBinaryStore`] is set, from the
//! store's binaries with no cache at all.
//!
//! With a store, a pipeline is looked up by the driver's pipeline key and by a
//! hash of what its create info says (see [`super::pipeline_content`]). A hit is
//! created from the binaries and compiles nothing. A miss compiles with the
//! capture flag and hands the binaries to the store. No failure of the store,
//! of a capture or of a record keeps a pipeline from being made.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use ash::vk;
use gantry_host_api::pipeline_binary::{PipelineBinary, PipelineBinaryStore};
use gantry_host_api::{GpuError, GpuResult};

use super::pipeline_content::{self, LayoutShape, CONTENT_BYTES};
use crate::pipeline_binary::{self, Binary, Key, PipelineBinaries};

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

pub(super) struct PipelineMaker {
    cache: vk::PipelineCache,
    /// The extension, where the device has it and does not ask applications to
    /// leave its binaries in its own cache.
    binaries: Option<PipelineBinaries>,
    store: OnceLock<Arc<dyn PipelineBinaryStore>>,
    /// What each layout handed to [`PipelineMaker::create`] was made of.
    layouts: RwLock<HashMap<vk::PipelineLayout, LayoutShape>>,
    given_up: Mutex<GivenUp>,
}

impl PipelineMaker {
    pub(super) fn new(cache: vk::PipelineCache, binaries: Option<PipelineBinaries>) -> Self {
        Self {
            cache,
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

    /// Create the one pipeline `info` describes. Its `flags` and chain are the
    /// same whichever way it is made. No lock is held across a driver call.
    pub(super) fn create<I: CreateInfo>(
        &self,
        device: &ash::Device,
        info: &I,
    ) -> Result<vk::Pipeline, vk::Result> {
        let known = self.store.get().and_then(|store| {
            let binaries = self.binaries.as_ref()?;
            let content = self.content(info);
            if content.is_none() {
                store.unreadable();
            }
            Some((binaries, store, content?))
        });
        let Some((binaries, store, content)) = known else {
            // SAFETY: the caller built `info` over live objects.
            return unsafe { info.create(device, self.cache) };
        };
        // The capture flag exists only in the wider flags, which replace
        // `flags` wherever they are chained.
        let legacy = u64::from(info.flags().as_raw());
        let mut wide = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(vk::PipelineCreateFlags2KHR::from_raw(legacy));
        let mut keyed = *info;
        wide.p_next = *keyed.p_next();
        *keyed.p_next() = (&raw const wide).cast();
        // SAFETY: a complete create info that outlives the call.
        let lookup = unsafe { binaries.pipeline_key((&raw const keyed).cast()) }
            .ok()
            .map(|key| (key, content));

        let stored = lookup
            .filter(|lookup| !self.given_up().loads.contains(lookup))
            .and_then(|lookup| Some((lookup, store.load(lookup.0.as_bytes(), &content)?)));
        if let Some((lookup, record)) = stored {
            match from_record(device, binaries, keyed, record) {
                Ok(pipeline) => return Ok(pipeline),
                Err(_) => {
                    self.given_up().loads.insert(lookup);
                    store.refused(lookup.0.as_bytes(), &content);
                }
            }
        }

        let capture = lookup.filter(|lookup| {
            // A statement of its own, so that the lock is free again before the
            // application's code runs.
            let given_up = self.given_up().captures.contains(lookup);
            !given_up && store.wants(lookup.0.as_bytes(), &content)
        });
        if capture.is_some() {
            wide.flags |= pipeline_binary::capture_flags();
        }
        // SAFETY: as above; capture requires no cache, and none is given.
        let created = unsafe { keyed.create(device, vk::PipelineCache::null()) };
        let Some(lookup) = capture else {
            return created;
        };
        let pipeline = match created {
            Ok(pipeline) => pipeline,
            Err(_) => {
                // A pipeline that cannot be captured must still be made.
                self.given_up().captures.insert(lookup);
                wide.flags &= !pipeline_binary::capture_flags();
                // SAFETY: as above.
                return unsafe { keyed.create(device, vk::PipelineCache::null()) };
            }
        };
        match binaries.take_captured(pipeline) {
            Ok(captured) => {
                store.save(
                    lookup.0.as_bytes(),
                    &content,
                    captured.into_iter().map(to_stored).collect(),
                );
                let mut given_up = self.given_up();
                if given_up.loads.contains(&lookup) {
                    // The refused record is replaced once, not on every creation.
                    given_up.captures.insert(lookup);
                }
            }
            Err(_) => {
                self.given_up().captures.insert(lookup);
            }
        }
        Ok(pipeline)
    }
}

fn to_stored(binary: Binary) -> PipelineBinary {
    PipelineBinary {
        key: binary.key.as_bytes().to_vec(),
        data: binary.data,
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
    let link = set.link(*keyed.p_next());
    *keyed.p_next() = link.as_p_next();
    // SAFETY: the binaries and the chain live across the call, with no cache.
    unsafe { keyed.create(device, vk::PipelineCache::null()) }
}
