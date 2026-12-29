//! `VkPipelineCache` initialization, header validation, and readback for
//! [`VkHost`].

use ash::vk;
use gantry_host_api::{GpuError, GpuResult};

use super::{vk_error, VkHost};

/// Fixed byte size of Vulkan's `VkPipelineCacheHeaderVersionOne` header.
const PIPELINE_CACHE_HEADER_SIZE: usize = 32;

/// Why a supplied serialized `VkPipelineCache` blob failed header validation
/// before being passed to `vkCreatePipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheRejectReason {
    /// The blob is shorter than the 32-byte `VkPipelineCacheHeaderVersionOne` header.
    TooShort,
    /// The header's `headerSize` field is not 32 bytes.
    InvalidHeaderSize,
    /// The header's `headerVersion` field is not `VK_PIPELINE_CACHE_HEADER_VERSION_ONE`.
    InvalidHeaderVersion,
    /// The header's `vendorID` does not match the active physical device.
    VendorMismatch,
    /// The header's `deviceID` does not match the active physical device.
    DeviceMismatch,
    /// The header's `pipelineCacheUUID` does not match the active physical device.
    UuidMismatch,
}

/// Diagnostic status reported by [`VkHost::pipeline_cache_init_status`] after
/// initializing the host-owned `VkPipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheInitStatus {
    /// No pipeline cache bytes were supplied (`None`).
    NotSupplied,
    /// An empty slice (`Some(&[])`) was supplied.
    EmptySupplied,
    /// Header validation passed and `vkCreatePipelineCache` succeeded with the
    /// supplied `initial_data`.
    Accepted {
        /// Byte length of the supplied cache blob.
        supplied_bytes: usize,
        /// Byte size reported by a zero-allocation `vkGetPipelineCacheData`
        /// probe immediately after creation, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
        /// Byte size of a freshly created empty `VkPipelineCache` probed via
        /// zero-allocation `vkGetPipelineCacheData`, capturing any trailing
        /// driver metadata beyond the 32-byte header.
        empty_baseline_bytes: Option<usize>,
    },
    /// Header validation failed, so the host fell back to an empty cache.
    HeaderRejectedFallback {
        /// Byte length of the rejected cache blob.
        supplied_bytes: usize,
        /// Specific header validation failure.
        reason: PipelineCacheRejectReason,
        /// Byte size of the fallback empty cache reported by a zero-allocation
        /// `vkGetPipelineCacheData` probe, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
    },
    /// Header validation passed, but `vkCreatePipelineCache` returned an error
    /// when given `initial_data`, so the host fell back to an empty cache.
    DriverRejectedFallback {
        /// Byte length of the rejected cache blob.
        supplied_bytes: usize,
        /// Raw `VkResult` error code returned by `vkCreatePipelineCache`.
        vk_result: i32,
        /// Byte size of the fallback empty cache reported by a zero-allocation
        /// `vkGetPipelineCacheData` probe, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
    },
}

impl PipelineCacheInitStatus {
    /// Returns the byte length of the cache blob supplied during host creation.
    pub const fn supplied_bytes(self) -> usize {
        match self {
            Self::NotSupplied | Self::EmptySupplied => 0,
            Self::Accepted { supplied_bytes, .. }
            | Self::HeaderRejectedFallback { supplied_bytes, .. }
            | Self::DriverRejectedFallback { supplied_bytes, .. } => supplied_bytes,
        }
    }

    /// Returns the post-init cache byte size from the zero-allocation size
    /// probe, if recorded and successful.
    pub const fn post_init_bytes(self) -> Option<usize> {
        match self {
            Self::NotSupplied | Self::EmptySupplied => None,
            Self::Accepted {
                post_init_bytes, ..
            }
            | Self::HeaderRejectedFallback {
                post_init_bytes, ..
            }
            | Self::DriverRejectedFallback {
                post_init_bytes, ..
            } => post_init_bytes,
        }
    }

    /// Returns the empty-cache baseline byte size measured on the
    /// [`Self::Accepted`] path, if recorded and successful.
    pub const fn empty_baseline_bytes(self) -> Option<usize> {
        match self {
            Self::Accepted {
                empty_baseline_bytes,
                ..
            } => empty_baseline_bytes,
            _ => None,
        }
    }

    /// Returns `true` if header validation passed and `vkCreatePipelineCache`
    /// succeeded with the supplied initial data.
    pub const fn was_accepted(self) -> bool {
        matches!(self, Self::Accepted { .. })
    }

    /// Returns `true` if supplied bytes were rejected (by header validation or
    /// by the driver) and replaced with an empty fallback cache.
    pub const fn was_replaced_with_empty(self) -> bool {
        matches!(
            self,
            Self::HeaderRejectedFallback { .. } | Self::DriverRejectedFallback { .. }
        )
    }

    /// For [`Self::Accepted`], returns whether the post-init cache size
    /// exceeds the driver's empty-cache baseline (`empty_baseline_bytes`,
    /// falling back to the 32-byte header size when unavailable), helping
    /// detect drivers that return `VK_SUCCESS` while silently discarding cache
    /// payload data into an empty cache (including drivers whose empty caches
    /// include trailing metadata beyond the 32-byte header).
    ///
    /// Returns `None` for non-accepted statuses or when the size probe failed.
    pub const fn driver_retained_data(self) -> Option<bool> {
        match self {
            Self::Accepted {
                post_init_bytes: Some(bytes),
                empty_baseline_bytes,
                ..
            } => {
                let baseline = match empty_baseline_bytes {
                    Some(base) => base,
                    None => PIPELINE_CACHE_HEADER_SIZE,
                };
                Some(bytes > baseline)
            }
            _ => None,
        }
    }

    /// Returns `true` when supplied bytes were accepted by the driver and
    /// [`Self::driver_retained_data`] reports `Some(true)`.
    pub const fn is_warm_accepted(self) -> bool {
        matches!(self.driver_retained_data(), Some(true))
    }
}

pub(crate) fn validate_pipeline_cache_blob(
    bytes: &[u8],
    vendor_id: u32,
    device_id: u32,
    uuid: [u8; vk::UUID_SIZE],
) -> Result<(), PipelineCacheRejectReason> {
    if bytes.len() < PIPELINE_CACHE_HEADER_SIZE {
        return Err(PipelineCacheRejectReason::TooShort);
    }
    let header_size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if header_size != PIPELINE_CACHE_HEADER_SIZE as u32 {
        return Err(PipelineCacheRejectReason::InvalidHeaderSize);
    }
    let header_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if header_version != vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32 {
        return Err(PipelineCacheRejectReason::InvalidHeaderVersion);
    }
    let blob_vendor = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if blob_vendor != vendor_id {
        return Err(PipelineCacheRejectReason::VendorMismatch);
    }
    let blob_device = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if blob_device != device_id {
        return Err(PipelineCacheRejectReason::DeviceMismatch);
    }
    if bytes[16..PIPELINE_CACHE_HEADER_SIZE] != uuid {
        return Err(PipelineCacheRejectReason::UuidMismatch);
    }
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn valid_pipeline_cache_blob(
    bytes: &[u8],
    vendor_id: u32,
    device_id: u32,
    uuid: [u8; vk::UUID_SIZE],
) -> bool {
    validate_pipeline_cache_blob(bytes, vendor_id, device_id, uuid).is_ok()
}

/// Maximum number of size-query + fill attempts in [`VkHost::pipeline_cache_data`]
/// when the driver returns `VK_INCOMPLETE` because the cache grew between the
/// two calls.
pub(super) const PIPELINE_CACHE_DATA_MAX_ATTEMPTS: usize = 3;

/// Two-step fallible `vkGetPipelineCacheData` loop.
///
/// Extracted over closures so the `VK_INCOMPLETE` retry, zero-length short
/// circuit, fallible allocation (`try_reserve_exact`), and out-of-bounds
/// written-length guard are unit-testable without a Vulkan device.
///
/// # Safety
///
/// Whenever `fill_data(ptr, written_size)` returns `vk::Result::SUCCESS` with
/// `*written_size <= initial_written_size`, it must have initialized the first
/// `*written_size` bytes at `ptr` and must not have written past
/// `initial_written_size` bytes.
pub(super) unsafe fn read_pipeline_cache_data(
    mut query_size: impl FnMut(&mut usize) -> vk::Result,
    mut fill_data: impl FnMut(*mut u8, &mut usize) -> vk::Result,
) -> GpuResult<Vec<u8>> {
    for _ in 0..PIPELINE_CACHE_DATA_MAX_ATTEMPTS {
        let mut size: usize = 0;
        let size_result = query_size(&mut size);
        if size_result != vk::Result::SUCCESS {
            return Err(vk_error(size_result));
        }
        if size == 0 {
            return Ok(Vec::new());
        }

        let mut bytes: Vec<u8> = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| GpuError::OutOfMemory)?;

        let mut written_size = size;
        let data_result = fill_data(bytes.as_mut_ptr(), &mut written_size);
        match data_result {
            vk::Result::SUCCESS => {
                if written_size > size || written_size > bytes.capacity() {
                    return Err(GpuError::OutOfRange);
                }
                // SAFETY: `try_reserve_exact(size)` reserved at least `size` bytes,
                // we verified `written_size <= size` and `written_size <= bytes.capacity()`,
                // and `fill_data`'s caller contract guarantees that `0..written_size`
                // bytes were initialized before returning `VK_SUCCESS`.
                unsafe {
                    bytes.set_len(written_size);
                }
                return Ok(bytes);
            }
            vk::Result::INCOMPLETE => {
                drop(bytes);
            }
            other => return Err(vk_error(other)),
        }
    }

    Err(vk_error(vk::Result::INCOMPLETE))
}

/// Probe the serialized byte size of `cache` via `vkGetPipelineCacheData` with
/// a null output pointer so no cache buffer is allocated or copied.
fn query_pipeline_cache_size(device: &ash::Device, cache: vk::PipelineCache) -> Option<usize> {
    let mut size: usize = 0;
    let result = unsafe {
        (device.fp_v1_0().get_pipeline_cache_data)(
            device.handle(),
            cache,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    (result == vk::Result::SUCCESS).then_some(size)
}

/// Probe the serialized byte size of a fresh empty `VkPipelineCache` without
/// allocating or copying any cache bytes, destroying the temporary cache
/// immediately after the query.
fn query_empty_pipeline_cache_size(device: &ash::Device) -> Option<usize> {
    let empty = vk::PipelineCacheCreateInfo::default();
    let cache = unsafe { device.create_pipeline_cache(&empty, None) }.ok()?;
    let size = query_pipeline_cache_size(device, cache);
    unsafe { device.destroy_pipeline_cache(cache, None) };
    size
}

pub(super) fn create_pipeline_cache(
    device: &ash::Device,
    properties: &vk::PhysicalDeviceProperties,
    initial_data: Option<&[u8]>,
) -> anyhow::Result<(vk::PipelineCache, PipelineCacheInitStatus)> {
    let Some(bytes) = initial_data else {
        let empty = vk::PipelineCacheCreateInfo::default();
        let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
        return Ok((cache, PipelineCacheInitStatus::NotSupplied));
    };
    if bytes.is_empty() {
        let empty = vk::PipelineCacheCreateInfo::default();
        let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
        return Ok((cache, PipelineCacheInitStatus::EmptySupplied));
    }
    let supplied_bytes = bytes.len();
    let reject_reason = match validate_pipeline_cache_blob(
        bytes,
        properties.vendor_id,
        properties.device_id,
        properties.pipeline_cache_uuid,
    ) {
        Ok(()) => {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(bytes);
            match unsafe { device.create_pipeline_cache(&info, None) } {
                Ok(cache) => {
                    let post_init_bytes = query_pipeline_cache_size(device, cache);
                    let empty_baseline_bytes = query_empty_pipeline_cache_size(device);
                    return Ok((
                        cache,
                        PipelineCacheInitStatus::Accepted {
                            supplied_bytes,
                            post_init_bytes,
                            empty_baseline_bytes,
                        },
                    ));
                }
                Err(vk_result) => {
                    let empty = vk::PipelineCacheCreateInfo::default();
                    let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
                    let post_init_bytes = query_pipeline_cache_size(device, cache);
                    return Ok((
                        cache,
                        PipelineCacheInitStatus::DriverRejectedFallback {
                            supplied_bytes,
                            vk_result: vk_result.as_raw(),
                            post_init_bytes,
                        },
                    ));
                }
            }
        }
        Err(reason) => reason,
    };
    let empty = vk::PipelineCacheCreateInfo::default();
    let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
    let post_init_bytes = query_pipeline_cache_size(device, cache);
    Ok((
        cache,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes,
            reason: reject_reason,
            post_init_bytes,
        },
    ))
}

impl VkHost {
    /// Serialize the host's current `VkPipelineCache` bytes (`vkGetPipelineCacheData`).
    ///
    /// Uses a two-step raw query with fallible allocation (`try_reserve_exact`)
    /// so an unexpectedly large cache returns `Err(GpuError::OutOfMemory)`
    /// rather than aborting the host process, and retries boundedly on
    /// `VK_INCOMPLETE` if the cache grows between the size query and readback.
    pub fn pipeline_cache_data(&self) -> GpuResult<Vec<u8>> {
        // Capture the dirty generation before reading so a pipeline compiled
        // while the fetch is in flight keeps the cache dirty.
        let generation = self.metrics.begin_cache_fetch();
        let device = &self.context.device;
        let get_data = device.fp_v1_0().get_pipeline_cache_data;
        let handle = device.handle();
        let cache = self.pipeline_cache;
        let query_size =
            |size: &mut usize| unsafe { get_data(handle, cache, size, std::ptr::null_mut()) };
        let fill_data =
            |ptr: *mut u8, size: &mut usize| unsafe { get_data(handle, cache, size, ptr.cast()) };
        // SAFETY: `handle` and `cache` stay live for `&self`, and Vulkan's
        // `vkGetPipelineCacheData` contract guarantees that on `VK_SUCCESS` it
        // writes at most the caller-supplied `*pDataSize` bytes into `pData`
        // and updates `*pDataSize` to the number of initialized bytes written.
        let data = unsafe { read_pipeline_cache_data(query_size, fill_data) }
            .map_err(|err| self.note_gpu_error("pipeline_cache_data", err))?;
        self.metrics.finish_cache_fetch(generation);
        Ok(data)
    }

    /// Whether pipelines may have been compiled since the last successful
    /// [`Self::pipeline_cache_data`] call (or since host creation), so a
    /// caller can skip re-saving an unchanged cache.
    ///
    /// Driven by `VkPipelineCreationFeedback`: a valid application-cache hit
    /// leaves the cache clean, while a valid miss, or a driver that leaves
    /// `VALID_BIT` clear, marks it dirty. Pipelines created while a fetch is
    /// in flight keep it dirty.
    pub fn pipeline_cache_dirty(&self) -> bool {
        self.metrics.cache_dirty()
    }

    /// Return diagnostic status recorded when the host's `VkPipelineCache` was
    /// initialized (whether supplied bytes were accepted, empty, or replaced
    /// with an empty fallback cache).
    pub fn pipeline_cache_init_status(&self) -> PipelineCacheInitStatus {
        self.pipeline_cache_init_status
    }
}
