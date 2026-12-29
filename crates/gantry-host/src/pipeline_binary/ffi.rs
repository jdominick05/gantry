//! The `VK_KHR_pipeline_binary` structures and entry points. ash 0.38 predates
//! the extension, so they are written out here from the Vulkan registry.

use ash::vk;
use std::ffi::{c_void, CStr};

pub(super) const EXTENSION_NAME: &CStr = c"VK_KHR_pipeline_binary";

pub(super) const ST_FEATURES: i32 = 1_000_483_000;
pub(super) const ST_BINARY_CREATE: i32 = 1_000_483_001;
pub(super) const ST_BINARY_INFO: i32 = 1_000_483_002;
pub(super) const ST_KEY: i32 = 1_000_483_003;
pub(super) const ST_PROPERTIES: i32 = 1_000_483_004;
pub(super) const ST_RELEASE: i32 = 1_000_483_005;
pub(super) const ST_DATA_INFO: i32 = 1_000_483_006;
pub(super) const ST_PIPELINE_CREATE: i32 = 1_000_483_007;
pub(super) const ST_HANDLES: i32 = 1_000_483_009;

/// `VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR`.
pub(super) const KEY_BYTES: usize = 32;
/// `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR`.
pub(super) const CAPTURE_DATA: u64 = 1 << 31;

#[repr(C)]
pub(super) struct Features {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub pipeline_binaries: u32,
}

#[repr(C)]
pub(super) struct Properties {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub internal_cache: u32,
    pub internal_cache_control: u32,
    pub prefers_internal_cache: u32,
    pub precompiled_internal_cache: u32,
    pub compressed_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RawKey {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub key_size: u32,
    pub key: [u8; KEY_BYTES],
}

impl RawKey {
    pub(super) fn empty() -> Self {
        Self {
            s_type: ST_KEY,
            p_next: std::ptr::null_mut(),
            key_size: 0,
            key: [0; KEY_BYTES],
        }
    }
}

#[repr(C)]
pub(super) struct Data {
    pub data_size: usize,
    pub p_data: *mut c_void,
}

#[repr(C)]
pub(super) struct KeysAndData {
    pub binary_count: u32,
    pub keys: *const RawKey,
    pub data: *const Data,
}

/// `VkPipelineCreateInfoKHR`: the wrapper a pipeline key is asked with.
#[repr(C)]
pub(super) struct PipelineCreate {
    pub s_type: i32,
    pub p_next: *const c_void,
}

#[repr(C)]
pub(super) struct BinaryCreate {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub keys_and_data: *const KeysAndData,
    pub pipeline: vk::Pipeline,
    pub pipeline_create_info: *const PipelineCreate,
}

#[repr(C)]
pub(super) struct BinaryInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub binary_count: u32,
    pub binaries: *const u64,
}

#[repr(C)]
pub(super) struct DataInfo {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub binary: u64,
}

#[repr(C)]
pub(super) struct ReleaseInfo {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub pipeline: vk::Pipeline,
}

#[repr(C)]
pub(super) struct Handles {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub count: u32,
    pub binaries: *mut u64,
}

pub(super) type CreateBinaries = unsafe extern "system" fn(
    vk::Device,
    *const BinaryCreate,
    *const c_void,
    *mut Handles,
) -> vk::Result;
pub(super) type DestroyBinary = unsafe extern "system" fn(vk::Device, u64, *const c_void);
pub(super) type GetData = unsafe extern "system" fn(
    vk::Device,
    *const DataInfo,
    *mut RawKey,
    *mut usize,
    *mut c_void,
) -> vk::Result;
pub(super) type ReleaseCaptured =
    unsafe extern "system" fn(vk::Device, *const ReleaseInfo, *const c_void) -> vk::Result;
pub(super) type GetKey =
    unsafe extern "system" fn(vk::Device, *const PipelineCreate, *mut RawKey) -> vk::Result;
