//! `VK_KHR_pipeline_binary`: a pipeline's compiled form as bytes the
//! application keeps, so that no `VkPipelineCache` has to hold it in memory.
//!
//! A pipeline is created once with [`capture_flags`] and no cache, its
//! [`Binary`] list is taken with [`PipelineBinaries::take_captured`], and later
//! creations pass a [`BinarySet`] made from those bytes: no shader module and
//! no compile. The binaries are only valid while
//! [`PipelineBinaries::global_key`] stays the same.

mod ffi;

use ash::vk;
use std::ffi::{c_void, CStr};

/// The device extension's name.
pub const EXTENSION_NAME: &CStr = ffi::EXTENSION_NAME;
/// The longest key the extension can return.
pub const KEY_BYTES: usize = ffi::KEY_BYTES;

/// `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR`: keep what
/// [`PipelineBinaries::take_captured`] reads. The pipeline must be created with
/// no `VkPipelineCache`.
pub fn capture_flags() -> vk::PipelineCreateFlags2KHR {
    vk::PipelineCreateFlags2KHR::from_raw(ffi::CAPTURE_DATA)
}

/// What the device reports about its pipeline binaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Properties {
    /// The driver has a cache of its own that can answer from a create info.
    pub internal_cache: bool,
    /// The application may turn that cache off.
    pub internal_cache_control: bool,
    /// The driver asks applications not to keep binaries themselves.
    pub prefers_internal_cache: bool,
    /// The internal cache can be filled ahead of time.
    pub precompiled_internal_cache: bool,
    /// The data is already compressed, so compressing it again gains nothing.
    pub compressed_data: bool,
}

/// A pipeline key or a binary key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    bytes: [u8; KEY_BYTES],
    len: u8,
}

impl Key {
    /// `None` when `bytes` is empty or longer than [`KEY_BYTES`].
    pub fn new(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > KEY_BYTES {
            return None;
        }
        let mut key = [0; KEY_BYTES];
        key[..bytes.len()].copy_from_slice(bytes);
        Some(Self {
            bytes: key,
            len: bytes.len() as u8,
        })
    }

    /// The meaningful bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    fn raw(&self) -> ffi::RawKey {
        ffi::RawKey {
            key_size: u32::from(self.len),
            key: self.bytes,
            ..ffi::RawKey::empty()
        }
    }

    fn from_raw(raw: &ffi::RawKey) -> Result<Self, vk::Result> {
        raw.key
            .get(..raw.key_size as usize)
            .and_then(Self::new)
            .ok_or(vk::Result::ERROR_UNKNOWN)
    }
}

/// One binary of a pipeline. A pipeline has several, and their order matters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binary {
    pub key: Key,
    pub data: Vec<u8>,
}

/// The `VkPhysicalDevicePipelineBinaryFeaturesKHR` to chain into the device
/// create info, with the feature on.
pub(crate) struct EnableFeature(ffi::Features);

impl EnableFeature {
    pub(crate) fn new() -> Self {
        Self(ffi::Features {
            s_type: ffi::ST_FEATURES,
            p_next: std::ptr::null_mut(),
            pipeline_binaries: vk::TRUE,
        })
    }

    /// Put this structure in front of `chain`.
    pub(crate) fn chain(&mut self, chain: &mut vk::PhysicalDeviceFeatures2<'_>) {
        self.0.p_next = chain.p_next;
        chain.p_next = (&raw mut self.0).cast();
    }
}

/// The device's properties, or `None` where it lacks the feature. Ask only
/// when the device lists [`EXTENSION_NAME`].
pub(crate) fn query(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<Properties> {
    let mut feature = ffi::Features {
        s_type: ffi::ST_FEATURES,
        p_next: std::ptr::null_mut(),
        pipeline_binaries: 0,
    };
    let mut features = vk::PhysicalDeviceFeatures2 {
        p_next: (&raw mut feature).cast(),
        ..Default::default()
    };
    // SAFETY: both structures live across the call and carry their `sType`.
    unsafe { instance.get_physical_device_features2(pd, &mut features) };
    if feature.pipeline_binaries != vk::TRUE {
        return None;
    }
    let mut raw = ffi::Properties {
        s_type: ffi::ST_PROPERTIES,
        p_next: std::ptr::null_mut(),
        internal_cache: 0,
        internal_cache_control: 0,
        prefers_internal_cache: 0,
        precompiled_internal_cache: 0,
        compressed_data: 0,
    };
    let mut properties = vk::PhysicalDeviceProperties2 {
        p_next: (&raw mut raw).cast(),
        ..Default::default()
    };
    // SAFETY: as above.
    unsafe { instance.get_physical_device_properties2(pd, &mut properties) };
    Some(Properties {
        internal_cache: raw.internal_cache == vk::TRUE,
        internal_cache_control: raw.internal_cache_control == vk::TRUE,
        prefers_internal_cache: raw.prefers_internal_cache == vk::TRUE,
        precompiled_internal_cache: raw.precompiled_internal_cache == vk::TRUE,
        compressed_data: raw.compressed_data == vk::TRUE,
    })
}

/// The extension's entry points for one device.
#[derive(Clone)]
pub struct PipelineBinaries {
    device: vk::Device,
    create: ffi::CreateBinaries,
    destroy: ffi::DestroyBinary,
    data: ffi::GetData,
    release: ffi::ReleaseCaptured,
    key: ffi::GetKey,
}

impl PipelineBinaries {
    /// Load the entry points. `None` when one is missing, which means the
    /// extension was not enabled on `device`.
    pub(crate) fn load(instance: &ash::Instance, device: &ash::Device) -> Option<Self> {
        let proc = |name: &CStr| {
            // SAFETY: a live device and a NUL-terminated name.
            unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) }
        };
        // SAFETY: each pointer is the entry point of that name and signature.
        unsafe {
            Some(Self {
                device: device.handle(),
                create: std::mem::transmute::<unsafe extern "system" fn(), ffi::CreateBinaries>(
                    proc(c"vkCreatePipelineBinariesKHR")?,
                ),
                destroy: std::mem::transmute::<unsafe extern "system" fn(), ffi::DestroyBinary>(
                    proc(c"vkDestroyPipelineBinaryKHR")?,
                ),
                data: std::mem::transmute::<unsafe extern "system" fn(), ffi::GetData>(proc(
                    c"vkGetPipelineBinaryDataKHR",
                )?),
                release: std::mem::transmute::<unsafe extern "system" fn(), ffi::ReleaseCaptured>(
                    proc(c"vkReleaseCapturedPipelineDataKHR")?,
                ),
                key: std::mem::transmute::<unsafe extern "system" fn(), ffi::GetKey>(proc(
                    c"vkGetPipelineKeyKHR",
                )?),
            })
        }
    }

    /// The key that changes when stored binaries stop being valid, for one
    /// with a new driver.
    pub fn global_key(&self) -> Result<Key, vk::Result> {
        let mut raw = ffi::RawKey::empty();
        // SAFETY: no create info asks for the global key.
        unsafe { (self.key)(self.device, std::ptr::null(), &mut raw) }.result()?;
        Key::from_raw(&raw)
    }

    /// The key of the pipeline `create_info` describes. Equal keys have equal
    /// binaries.
    ///
    /// # Safety
    /// `create_info` points to a complete `VkComputePipelineCreateInfo` or
    /// `VkGraphicsPipelineCreateInfo` of this device, valid for the call, with
    /// no `VkPipelineBinaryInfoKHR` in its chain.
    pub unsafe fn pipeline_key(&self, create_info: *const c_void) -> Result<Key, vk::Result> {
        let wrapper = ffi::PipelineCreate {
            s_type: ffi::ST_PIPELINE_CREATE,
            p_next: create_info,
        };
        let mut raw = ffi::RawKey::empty();
        // SAFETY: the caller's promise; the wrapper outlives the call.
        unsafe { (self.key)(self.device, &wrapper, &mut raw) }.result()?;
        Key::from_raw(&raw)
    }

    /// Read the binaries of a pipeline created with [`capture_flags`], then
    /// release what the driver captured. Call it at most once per pipeline.
    /// An error leaves the pipeline as usable as before.
    pub fn take_captured(&self, pipeline: vk::Pipeline) -> Result<Vec<Binary>, vk::Result> {
        let taken = self.read_binaries(pipeline);
        let info = ffi::ReleaseInfo {
            s_type: ffi::ST_RELEASE,
            p_next: std::ptr::null_mut(),
            pipeline,
        };
        // SAFETY: the pipeline was created with the capture flag and is live.
        let released = unsafe { (self.release)(self.device, &info, std::ptr::null()) };
        let taken = taken?;
        released.result()?;
        Ok(taken)
    }

    /// The binaries the driver's own cache holds for what `create_info`
    /// describes. Compiles nothing; an error where it holds none. Only where
    /// [`Properties::internal_cache`] is true.
    ///
    /// # Safety
    /// As for [`PipelineBinaries::pipeline_key`].
    pub unsafe fn from_driver_cache(
        &self,
        create_info: *const c_void,
    ) -> Result<BinarySet, vk::Result> {
        let wrapper = ffi::PipelineCreate {
            s_type: ffi::ST_PIPELINE_CREATE,
            p_next: create_info,
        };
        self.make(&ffi::BinaryCreate {
            s_type: ffi::ST_BINARY_CREATE,
            p_next: std::ptr::null(),
            keys_and_data: std::ptr::null(),
            pipeline: vk::Pipeline::null(),
            pipeline_create_info: &wrapper,
        })
    }

    fn read_binaries(&self, pipeline: vk::Pipeline) -> Result<Vec<Binary>, vk::Result> {
        self.make(&ffi::BinaryCreate {
            s_type: ffi::ST_BINARY_CREATE,
            p_next: std::ptr::null(),
            keys_and_data: std::ptr::null(),
            pipeline,
            pipeline_create_info: std::ptr::null(),
        })?
        .read()
    }

    /// Every binary object `info` gives.
    fn make(&self, info: &ffi::BinaryCreate) -> Result<BinarySet, vk::Result> {
        let mut handles = ffi::Handles {
            s_type: ffi::ST_HANDLES,
            p_next: std::ptr::null(),
            count: 0,
            binaries: std::ptr::null_mut(),
        };
        // SAFETY: a null array asks for the count.
        let counted = unsafe { (self.create)(self.device, info, std::ptr::null(), &mut handles) };
        // Only the count was asked for, so an incomplete answer has it too.
        if counted != vk::Result::INCOMPLETE {
            counted.result()?;
        }
        let set = self.fill(info, handles.count)?;
        if set.handles.is_empty() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(set)
    }

    /// Create up to `count` binary objects from `info`. The set holds as many
    /// as the driver made.
    fn fill(&self, info: &ffi::BinaryCreate, count: u32) -> Result<BinarySet, vk::Result> {
        let mut set = BinarySet {
            owner: self.clone(),
            handles: vec![0; count as usize],
        };
        let mut handles = ffi::Handles {
            s_type: ffi::ST_HANDLES,
            p_next: std::ptr::null(),
            count,
            binaries: set.handles.as_mut_ptr(),
        };
        // SAFETY: the array holds `count` handles and `info` is complete. The
        // handles that were made before an error are destroyed with `set`.
        let result = unsafe { (self.create)(self.device, info, std::ptr::null(), &mut handles) };
        if result != vk::Result::SUCCESS {
            return Err(result);
        }
        set.handles.truncate(handles.count as usize);
        Ok(set)
    }

    fn read(&self, binary: u64) -> Result<Binary, vk::Result> {
        let info = ffi::DataInfo {
            s_type: ffi::ST_DATA_INFO,
            p_next: std::ptr::null_mut(),
            binary,
        };
        let mut key = ffi::RawKey::empty();
        let mut size = 0;
        // SAFETY: a live binary; a null buffer asks for the size.
        unsafe {
            (self.data)(
                self.device,
                &info,
                &mut key,
                &mut size,
                std::ptr::null_mut(),
            )
        }
        .result()?;
        let mut data = vec![0; size];
        // SAFETY: the buffer holds `size` bytes.
        unsafe {
            (self.data)(
                self.device,
                &info,
                &mut key,
                &mut size,
                data.as_mut_ptr().cast(),
            )
        }
        .result()?;
        data.truncate(size);
        Ok(Binary {
            key: Key::from_raw(&key)?,
            data,
        })
    }

    /// Binary objects for bytes [`PipelineBinaries::take_captured`] returned,
    /// in the same order. The driver copies what it needs.
    pub fn create(&self, binaries: &[Binary]) -> Result<BinarySet, vk::Result> {
        if binaries.is_empty() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let keys: Vec<ffi::RawKey> = binaries.iter().map(|binary| binary.key.raw()).collect();
        let data: Vec<ffi::Data> = binaries
            .iter()
            .map(|binary| ffi::Data {
                data_size: binary.data.len(),
                // The driver only reads it.
                p_data: binary.data.as_ptr().cast_mut().cast(),
            })
            .collect();
        let count = u32::try_from(binaries.len()).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let keys_and_data = ffi::KeysAndData {
            binary_count: count,
            keys: keys.as_ptr(),
            data: data.as_ptr(),
        };
        let info = ffi::BinaryCreate {
            s_type: ffi::ST_BINARY_CREATE,
            p_next: std::ptr::null(),
            keys_and_data: &keys_and_data,
            pipeline: vk::Pipeline::null(),
            pipeline_create_info: std::ptr::null(),
        };
        let set = self.fill(&info, count)?;
        // A pipeline needs every binary of its record.
        if set.handles.len() != binaries.len() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(set)
    }
}

/// Live `VkPipelineBinaryKHR` objects, destroyed on drop. A pipeline made from
/// them does not need them afterwards.
pub struct BinarySet {
    owner: PipelineBinaries,
    handles: Vec<u64>,
}

impl BinarySet {
    /// The bytes of every binary in the set.
    pub fn read(&self) -> Result<Vec<Binary>, vk::Result> {
        self.handles
            .iter()
            .map(|&handle| self.owner.read(handle))
            .collect()
    }

    /// The `VkPipelineBinaryInfoKHR` naming these binaries, to put in front of
    /// a pipeline create info's `pNext` chain `next`.
    pub fn link(&self, next: *const c_void) -> BinaryLink<'_> {
        BinaryLink {
            info: ffi::BinaryInfo {
                s_type: ffi::ST_BINARY_INFO,
                p_next: next,
                binary_count: self.handles.len() as u32,
                binaries: self.handles.as_ptr(),
            },
            _set: std::marker::PhantomData,
        }
    }
}

impl Drop for BinarySet {
    fn drop(&mut self) {
        for &handle in self.handles.iter().filter(|&&handle| handle != 0) {
            // SAFETY: created on this device, owned here and not in use.
            unsafe { (self.owner.destroy)(self.owner.device, handle, std::ptr::null()) };
        }
    }
}

/// See [`BinarySet::link`].
pub struct BinaryLink<'a> {
    info: ffi::BinaryInfo,
    _set: std::marker::PhantomData<&'a ()>,
}

impl BinaryLink<'_> {
    /// The value for the create info's `pNext`.
    pub fn as_p_next(&self) -> *const c_void {
        (&raw const self.info).cast()
    }
}

impl crate::context::Context {
    /// The pipeline binary entry points, where the device has the extension
    /// (see `Features::pipeline_binaries`). Whether to use them is the
    /// caller's choice: a device that prefers its internal cache asks for
    /// binaries not to be kept.
    pub fn pipeline_binaries(&self) -> Option<PipelineBinaries> {
        self.features
            .pipeline_binaries
            .and_then(|_| PipelineBinaries::load(&self.instance, &self.device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_keeps_only_its_meaningful_bytes() {
        let key = Key::new(&[1, 2, 3]).expect("three bytes make a key");
        assert_eq!(key.as_bytes(), [1, 2, 3]);
        assert_eq!(Key::from_raw(&key.raw()), Ok(key));
        assert_ne!(Some(key), Key::new(&[1, 2, 3, 0]));
        assert_eq!(Key::new(&[]), None);
        assert_eq!(Key::new(&[0; KEY_BYTES + 1]), None);
    }
}
