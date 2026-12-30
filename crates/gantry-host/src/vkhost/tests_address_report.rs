//! The report of bound address ranges on a device. Like the conformance suite, only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`). It makes and destroys
//! buffers and textures; nothing here faults, hangs or loses the device.

use std::time::{Duration, Instant};

use gantry_host_api::resource::{BufferDesc, BufferUsage};
use gantry_host_api::HostGpu;

use super::VkHost;
use crate::context::Context;

fn host() -> Option<VkHost> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the address report did not run");
        return None;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let context = Context::new(false, device, None).expect("a headless Vulkan device");
    Some(VkHost::new(context).expect("a VkHost"))
}

/// Checks that a new buffer's address is named by the report, then prints what a buffer made
/// and destroyed costs. Run it again with `GANTRY_ADDRESS_REPORT=0` for the cost without the
/// report: the driver's part is the difference.
#[test]
#[ignore = "card test: measures the driver's cost of the address report"]
fn the_report_names_a_buffer_and_what_it_costs() {
    const ROUND: u32 = 2000;
    let Some(host) = host() else {
        return;
    };
    let desc = BufferDesc::new(1 << 16, BufferUsage::STAGING);
    let report = host.context.address_report.as_ref();
    if let Some(report) = report {
        let buffer = host.create_buffer(&desc).unwrap();
        let lines = report.log().lines(0, host.buffer_address(buffer).unwrap());
        for line in &lines {
            println!("{line}");
        }
        assert!(
            lines
                .iter()
                .any(|line| line.contains("inside a live range")),
            "{lines:?}"
        );
        host.destroy_buffer(buffer);
    }
    let mut total = Duration::ZERO;
    for round in 0..6 {
        let start = Instant::now();
        for _ in 0..ROUND {
            let buffer = host.create_buffer(&desc).unwrap();
            host.destroy_buffer(buffer);
        }
        // The first warms up.
        if round > 0 {
            total += start.elapsed();
        }
    }
    println!(
        "address report {}: {:.2} us to make and destroy a buffer",
        if report.is_some() { "on" } else { "off" },
        total.as_secs_f64() * 1e6 / f64::from(ROUND * 5)
    );
}
