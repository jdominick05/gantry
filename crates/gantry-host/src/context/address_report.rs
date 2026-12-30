//! `VK_EXT_device_address_binding_report`: the driver says each time it binds or unbinds a
//! device address range. Used where the device has the extension and the loader has
//! `VK_EXT_debug_utils`; `GANTRY_ADDRESS_REPORT=0` turns it off. Without it nothing differs.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use ash::vk;

use crate::address_log::{AddressLog, Binding};

/// The device extension's name.
pub(super) const EXTENSION: &CStr = c"VK_EXT_device_address_binding_report";

/// Whether the switch allows the report.
pub(super) fn wanted() -> bool {
    !matches!(
        std::env::var("GANTRY_ADDRESS_REPORT").as_deref(),
        Ok("0" | "off")
    )
}

/// The messenger that fills an [`AddressLog`].
pub(crate) struct AddressReport {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    /// The messenger writes into it through a pointer, so it lives as long as this.
    log: Arc<AddressLog>,
}

impl AddressReport {
    /// Listen for bindings. Make this before the device, so that what the driver binds while
    /// making it is kept as well.
    pub(crate) fn new(entry: &ash::Entry, instance: &ash::Instance) -> Result<Self, vk::Result> {
        let loader = ash::ext::debug_utils::Instance::new(entry, instance);
        let log = Arc::new(AddressLog::default());
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
                    | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
            .pfn_user_callback(Some(binding_callback))
            .user_data(Arc::as_ptr(&log).cast_mut().cast());
        // SAFETY: the instance has `VK_EXT_debug_utils` enabled, and the user data outlives
        // the messenger (`Drop` destroys the messenger before the log goes).
        let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }?;
        Ok(Self {
            loader,
            messenger,
            log,
        })
    }

    pub(crate) fn log(&self) -> &AddressLog {
        &self.log
    }
}

/// Stops listening. Drop this after the device is destroyed, or was never made, and before the
/// instance is destroyed.
impl Drop for AddressReport {
    fn drop(&mut self) {
        // SAFETY: the messenger is this report's, destroyed once, and `log`, into which it
        // writes, goes only after this.
        unsafe {
            self.loader
                .destroy_debug_utils_messenger(self.messenger, None)
        };
    }
}

unsafe extern "system" fn binding_callback(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    if !types.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        return vk::FALSE;
    }
    // SAFETY: the loader passes a valid callback data, and `user` is the log this messenger
    // was made with, which outlives it.
    let (Some(data), Some(log)) = (unsafe { data.as_ref() }, unsafe {
        user.cast::<AddressLog>().as_ref()
    }) else {
        return vk::FALSE;
    };
    let object = (data.object_count > 0 && !data.p_objects.is_null())
        // SAFETY: at least one object is there.
        .then(|| unsafe { &*data.p_objects });
    let mut next = data.p_next.cast::<vk::BaseInStructure<'_>>();
    // SAFETY: a well-formed chain of structures that each begin with a type and a pointer.
    while let Some(header) = unsafe { next.as_ref() } {
        if header.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            // SAFETY: the type says which structure this is.
            let report = unsafe { &*next.cast::<vk::DeviceAddressBindingCallbackDataEXT<'_>>() };
            let binding = Binding {
                base: report.base_address,
                size: report.size,
                object_type: object.map_or(0, |o| o.object_type.as_raw()),
                handle: object.map_or(0, |o| o.object_handle),
                internal: report
                    .flags
                    .contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT),
            };
            if report.binding_type == vk::DeviceAddressBindingTypeEXT::BIND {
                log.bound(binding);
            } else {
                log.unbound(binding);
            }
        }
        next = header.p_next;
    }
    vk::FALSE
}
