//! (#62) The lock split, on a device: the fence registry and the swapchain
//! registry are separate from the submission lock, so a thread parked behind
//! one of them (an acquire waits in the driver under the swapchain registry's
//! write lock) never holds up the others.
//!
//! These tests hold a lock themselves, which only this module can reach, and
//! show that the calls that must not take it finish anyway. They need a
//! device, so like the conformance suite they run only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`).

use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use gantry_host_api::command::SubmitDesc;
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage};
use gantry_host_api::HostGpu;

use super::VkHost;
use crate::context::{validation_errors, Context};

/// One test on the device at a time.
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

/// A host over a fresh headless context with validation on, or `None` when
/// the device tests are not enabled.
fn host() -> Option<(Arc<VkHost>, MutexGuard<'static, ()>)> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the lock tests did not run");
        return None;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let context = Context::new(true, device, None).expect("a headless Vulkan device");
    Some((Arc::new(VkHost::new(context).expect("a VkHost")), guard))
}

/// Run `work` on its own thread and fail unless it finishes: a call that
/// waits for a lock the test holds would never return.
fn finishes<T: Send + 'static>(what: &str, work: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(work());
    });
    receiver
        .recv_timeout(Duration::from_secs(30))
        .unwrap_or_else(|_| panic!("{what} waited for a lock it must not take"))
}

#[test]
fn fence_calls_do_not_wait_for_the_submission_lock() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    // A submit, a present or an acquire's bookkeeping holds this lock.
    let held = host.submission();
    let other = Arc::clone(&host);
    let (first, second, waited, second_fence) = finishes("a fence query or wait", move || {
        let second_fence = other.create_fence(7).unwrap();
        (
            other.fence_value(fence).unwrap(),
            other.fence_value(second_fence).unwrap(),
            other.wait_fence(fence, 1, Some(1_000_000_000)),
            second_fence,
        )
    });
    assert_eq!((first, second), (1, 7));
    assert_eq!(waited, Ok(()));
    drop(held);

    host.destroy_fence(second_fence);
    host.destroy_fence(fence);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn submission_and_textures_do_not_wait_for_the_swapchain_registry() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let fence = host.create_fence(0).unwrap();

    // An acquire holds this write lock for as long as the driver waits.
    let held = host.swapchains_write();
    let other = Arc::clone(&host);
    let (value, texture) = finishes("a submit, a texture or an idle wait", move || {
        let desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        let texture = other.create_texture(&desc).unwrap();
        other
            .submit(&SubmitDesc::new(&[]).signalling(fence, 1))
            .unwrap();
        other.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
        other.wait_idle().unwrap();
        (other.fence_value(fence).unwrap(), texture)
    });
    assert_eq!(value, 1);
    drop(held);

    host.destroy_texture(texture);
    host.destroy_fence(fence);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}
