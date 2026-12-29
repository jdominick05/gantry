//! Every pipeline the host creates goes through [`PipelineMaker`]: into the
//! `VkPipelineCache`, or, once a [`PipelineBinaryStore`] is set, from the
//! store's binaries with no cache at all.
//!
//! With a store, a pipeline is looked up by the driver's pipeline key. A hit is
//! created from the binaries and compiles nothing. A miss compiles with the
//! capture flag and hands the binaries to the store. No failure of the store,
//! of a capture or of a record keeps a pipeline from being made.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ash::vk;
use gantry_host_api::pipeline_binary::{PipelineBinary, PipelineBinaryStore};
use gantry_host_api::{GpuError, GpuResult};

use crate::pipeline_binary::{self, Binary, Key, PipelineBinaries};

/// A pipeline create info the maker can ask a key for and create.
pub(super) trait CreateInfo: Copy {
    fn flags(&self) -> vk::PipelineCreateFlags;
    fn p_next(&mut self) -> &mut *const c_void;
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

/// Keys that are not tried again while the host lives.
#[derive(Default)]
struct GivenUp {
    /// The driver would not take the stored record.
    loads: HashSet<Key>,
    /// Capturing failed, or a refused record has been replaced once.
    captures: HashSet<Key>,
}

pub(super) struct PipelineMaker {
    cache: vk::PipelineCache,
    /// The extension, where the device has it and does not ask applications to
    /// leave its binaries in its own cache.
    binaries: Option<PipelineBinaries>,
    store: OnceLock<Arc<dyn PipelineBinaryStore>>,
    given_up: Mutex<GivenUp>,
}

impl PipelineMaker {
    pub(super) fn new(cache: vk::PipelineCache, binaries: Option<PipelineBinaries>) -> Self {
        Self {
            cache,
            binaries,
            store: OnceLock::new(),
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
        let (Some(binaries), Some(store)) = (&self.binaries, self.store.get()) else {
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
        let key = unsafe { binaries.pipeline_key((&raw const keyed).cast()) }.ok();

        let stored = key
            .filter(|key| !self.given_up().loads.contains(key))
            .and_then(|key| Some((key, store.load(key.as_bytes())?)));
        if let Some((key, record)) = stored {
            match from_record(device, binaries, keyed, record) {
                Ok(pipeline) => return Ok(pipeline),
                Err(_) => {
                    self.given_up().loads.insert(key);
                    store.refused(key.as_bytes());
                }
            }
        }

        let capture = key
            .filter(|key| !self.given_up().captures.contains(key) && store.wants(key.as_bytes()));
        if capture.is_some() {
            wide.flags |= pipeline_binary::capture_flags();
        }
        // SAFETY: as above; capture requires no cache, and none is given.
        let created = unsafe { keyed.create(device, vk::PipelineCache::null()) };
        let Some(key) = capture else {
            return created;
        };
        let pipeline = match created {
            Ok(pipeline) => pipeline,
            Err(_) => {
                // A pipeline that cannot be captured must still be made.
                self.given_up().captures.insert(key);
                wide.flags &= !pipeline_binary::capture_flags();
                // SAFETY: as above.
                return unsafe { keyed.create(device, vk::PipelineCache::null()) };
            }
        };
        match binaries.take_captured(pipeline) {
            Ok(captured) => {
                store.save(
                    key.as_bytes(),
                    captured.into_iter().map(to_stored).collect(),
                );
                let mut given_up = self.given_up();
                if given_up.loads.contains(&key) {
                    // The refused record is replaced once, not on every creation.
                    given_up.captures.insert(key);
                }
            }
            Err(_) => {
                self.given_up().captures.insert(key);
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
