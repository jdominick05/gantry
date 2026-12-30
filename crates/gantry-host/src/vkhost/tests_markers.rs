//! The submission markers on a device. Like the conformance suite, only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`). The lists are empty; nothing
//! here faults, hangs or loses the device.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::{CommandListId, HostGpu};

use super::markers::{marks_between, Markers};
use super::VkHost;
use crate::context::Context;

static DEVICE_LOCK: Mutex<()> = Mutex::new(());

fn host() -> Option<(VkHost, MutexGuard<'static, ()>)> {
    host_with(true)
}

/// Without the validation layer for what measures a cost.
fn host_with(validation: bool) -> Option<(VkHost, MutexGuard<'static, ()>)> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the marker tests did not run");
        return None;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let context = Context::new(validation, device, None).expect("a headless Vulkan device");
    Some((VkHost::new(context).expect("a VkHost"), guard))
}

fn empty_lists(host: &VkHost, count: usize) -> Vec<CommandListId> {
    (0..count)
        .map(|_| {
            let list = host.create_command_list(CommandListKind::Graphics).unwrap();
            host.begin_command_list(list).unwrap();
            host.end_command_list(list).unwrap();
            list
        })
        .collect()
}

#[test]
fn each_submission_of_lists_leaves_a_start_and_an_end_mark() {
    let Some((host, _device)) = host() else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let lists = empty_lists(&host, 8);
    for &list in &lists {
        host.submit(&SubmitDesc::new(&[list])).unwrap();
    }
    host.wait_idle().unwrap();
    let marked = host.markers.read();
    assert!(marked.len() >= lists.len(), "{marked:?}");
    assert!(
        marked
            .iter()
            .all(|(_, started, ended, _)| *started && *ended),
        "{marked:?}"
    );
    for list in lists {
        host.destroy_command_list(list);
    }
}

/// Prints what a submission of four lists costs the CPU with no marks, with the two at its
/// ends, and with one after each list as well, in turn.
#[test]
fn what_the_marks_between_lists_cost() {
    const ROUND: usize = 250;
    let Some((mut host, _device)) = host_with(false) else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let mut totals = [Duration::ZERO; 3];
    for round in 0..18 {
        let kind = round % 3;
        host.wait_idle().unwrap();
        host.markers.destroy(&host.context.device, &host.allocator);
        host.context.submit_markers_per_list = kind == 2;
        if kind != 0 {
            host.markers = Markers::new(&host.context, &host.allocator);
        }
        let lists = empty_lists(&host, ROUND * 4);
        let start = Instant::now();
        for four in lists.chunks(4) {
            host.submit(&SubmitDesc::new(four)).unwrap();
        }
        let submitted = start.elapsed();
        host.wait_idle().unwrap();
        for list in lists {
            host.destroy_command_list(list);
        }
        if kind == 2 {
            // The words themselves: once the queue is idle the end mark alone already says
            // that every list ended.
            let marked = host.markers.set_between_lists();
            let fours = marked.iter().filter(|(record, _)| record.lists == 4);
            assert_eq!(fours.clone().count(), ROUND, "{marked:?}");
            assert!(
                fours.clone().all(|(_, set)| *set == marks_between(4)),
                "{marked:?}"
            );
        }
        // The first three warm up.
        if round >= 3 {
            totals[kind] += submitted;
        }
    }
    for (name, total) in ["no marks", "marks at the ends", "marks after each list"]
        .iter()
        .zip(totals)
    {
        println!(
            "{name}: {:.2} us to submit four lists",
            total.as_secs_f64() * 1e6 / (ROUND * 5) as f64
        );
    }
}

/// Prints, for rounds with and without markers in turn, what a submission of one empty list
/// costs the CPU and how long the queue takes to drain.
#[test]
fn what_markers_cost_a_submission() {
    const ROUND: usize = 500;
    let Some((mut host, _device)) = host_with(false) else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let mut totals = [(Duration::ZERO, Duration::ZERO); 2];
    for round in 0..12 {
        let with = round % 2 == 0;
        host.wait_idle().unwrap();
        host.markers.destroy(&host.context.device, &host.allocator);
        if with {
            host.markers = Markers::new(&host.context, &host.allocator);
        }
        let lists = empty_lists(&host, ROUND);
        let start = Instant::now();
        for &list in &lists {
            host.submit(&SubmitDesc::new(&[list])).unwrap();
        }
        let submitted = start.elapsed();
        host.wait_idle().unwrap();
        let drained = start.elapsed();
        for list in lists {
            host.destroy_command_list(list);
        }
        // The first pair warms up.
        if round >= 2 {
            totals[usize::from(with)].0 += submitted;
            totals[usize::from(with)].1 += drained;
        }
    }
    for (with, (submitted, drained)) in totals.iter().enumerate() {
        let count = (ROUND * 5) as f64;
        println!(
            "markers {}: submit {:.2} us each, submit to idle {:.2} us each",
            if with == 1 { "on" } else { "off" },
            submitted.as_secs_f64() * 1e6 / count,
            drained.as_secs_f64() * 1e6 / count,
        );
    }
}
