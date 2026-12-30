//! What the host keeps of a device loss for its caller, and the names it gives the report of
//! bound address ranges.

use std::collections::BTreeMap;

use ash::vk::{self, Handle as _};
use gantry_host_api::loss::OpenListCalls;
use gantry_host_api::resource::TextureDesc;
use gantry_host_api::{LostDeviceReport, OpenSubmission};

use super::markers::Record;
use super::VkHost;
use crate::context::DeviceFaultQuery;

impl VkHost {
    /// Keep what the driver and the marks say, for [`gantry_host_api::HostGpu::lost_device_report`].
    pub(super) fn keep_loss_report(
        &self,
        query: &DeviceFaultQuery,
        marks: &[(Record, bool, bool, Option<usize>)],
        open_calls: &BTreeMap<u64, Vec<OpenListCalls>>,
    ) {
        let addresses: Vec<u64> = query
            .addresses()
            .iter()
            .map(|a| a.reported_address)
            .collect();
        let report = loss_report_with_calls(&addresses, marks, open_calls);
        *self
            .lost_report
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(report);
    }

    /// Say what a new image is, for the report of address ranges.
    pub(super) fn name_image(&self, image: vk::Image, desc: &TextureDesc) {
        if let Some(report) = &self.context.address_report {
            report.log().name(
                vk::ObjectType::IMAGE.as_raw(),
                image.as_raw(),
                format!(
                    "{}x{}x{} layers={} mips={} {:?}",
                    desc.width,
                    desc.height,
                    desc.depth,
                    desc.array_layers,
                    desc.mip_levels,
                    desc.format
                ),
            );
        }
    }
}

impl VkHost {
    /// Destroy an image that [`VkHost::name_image`] may have named.
    ///
    /// # Safety
    ///
    /// As `vkDestroyImage`: the image is this device's, no longer in use, and destroyed once.
    pub(super) unsafe fn destroy_named_image(&self, image: vk::Image) {
        if let Some(report) = &self.context.address_report {
            let kind = vk::ObjectType::IMAGE.as_raw();
            report.log().forget_unbound(kind, image.as_raw());
        }
        // SAFETY: the caller's.
        unsafe { self.context.device.destroy_image(image, None) };
    }
}

/// A report from the fault addresses, each marked submission, and optional per-call open lists.
pub(super) fn loss_report_with_calls(
    addresses: &[u64],
    marks: &[(Record, bool, bool, Option<usize>)],
    open_calls: &BTreeMap<u64, Vec<OpenListCalls>>,
) -> LostDeviceReport {
    let mut marks = marks.to_vec();
    marks.sort_unstable_by_key(|(record, ..)| record.serial);
    LostDeviceReport {
        fault_addresses: addresses.iter().copied().filter(|&a| a != 0).collect(),
        open: marks
            .into_iter()
            .filter(|(_, started, ended, _)| *started && !*ended)
            .map(|(record, _, _, lists_ended)| OpenSubmission {
                wait: record.wait,
                signal: record.signal,
                lists: record.lists,
                lists_ended,
                open_lists: open_calls.get(&record.serial).cloned().unwrap_or_default(),
            })
            .collect(),
    }
}

#[cfg(test)]
fn loss_report(
    addresses: &[u64],
    marks: Vec<(Record, bool, bool, Option<usize>)>,
) -> LostDeviceReport {
    loss_report_with_calls(addresses, &marks, &BTreeMap::new())
}

#[cfg(test)]
mod tests {
    use gantry_host_api::FenceId;

    use super::*;

    #[test]
    fn a_loss_report_holds_the_addresses_and_the_open_submissions_oldest_first() {
        let fence = FenceId::new(3, 0);
        let record = |serial: u64| Record {
            serial,
            lists: 4,
            wait: Some((fence, serial)),
            signal: Some((fence, serial + 1)),
        };
        let report = loss_report(
            &[0, 0x8000],
            vec![
                (record(9), true, false, Some(2)),
                (record(10), false, false, Some(0)),
                (record(7), true, true, Some(4)),
                (record(8), true, false, None),
            ],
        );
        assert_eq!(report.fault_addresses, [0x8000]);
        let open: Vec<_> = report
            .open
            .iter()
            .map(|o| (o.signal.map(|s| s.1), o.lists_ended))
            .collect();
        assert_eq!(open, [(Some(9), None), (Some(10), Some(2))]);
    }
}
