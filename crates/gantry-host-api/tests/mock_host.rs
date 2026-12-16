//! V4: the conformance suite against the CPU mock host, as the policy oracle.
//!
//! The cases live in `gantry_host_api::conformance` so every adapter runs
//! the same ones. The mock is the oracle they were written against: it runs all
//! 25 cases, the MockHost-policy cases included, with every exact assertion
//! (the Vulkan identity, both shader formats, the full pipeline and swapchain
//! paths, every exact error) and, because it keeps descriptor-flush and
//! submission counts, the counter assertions too. `tests/forwarding_host.rs`
//! covers the documented-contract oracle.

use gantry_host_api::conformance::{Fixtures, MinimalSpirv};
use gantry_host_api::mock::MockHost;
use gantry_host_api::swapchain::SurfaceTarget;
use gantry_host_api::{conformance_with_counters, conformance_with_fixtures};

#[test]
fn the_mock_host_passes_every_conformance_case() {
    conformance_with_counters(|| Box::new(MockHost::new()));
}

#[test]
fn the_mock_host_passes_the_contract_cases_with_valid_spirv_and_a_caller_surface() {
    // The same contract cases a real host runs with its fixtures: the mock is
    // a Vulkan host, so every stage is a built-in SPIR-V module, and the
    // swapchain case presents to the caller's handles.
    let fixtures = Fixtures::new(&MinimalSpirv).with_surface(SurfaceTarget::win32(0x31, 0x32));
    conformance_with_fixtures(|| Box::new(MockHost::new()), &fixtures);
}
