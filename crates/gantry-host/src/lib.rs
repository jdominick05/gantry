//! Vulkan host for D3D12-family runtimes.
//!
//! [`context`] owns the instance, device and validation; [`resources`] the
//! memory, buffers and images; [`sync`] timeline frames and barriers;
//! [`pipeline`] and [`descriptors`] the shader-visible resource model;
//! [`texture`] the fixed image and sampler set of RFC 0005; [`barriers`]
//! translates D3D12 resource states; [`graphics`] draws through dynamic
//! rendering; [`command`] records copies, clears, passes and submissions over
//! a frame slot; [`vkhost`] serves the neutral `HostGpu` trait over the
//! context and the allocator; [`display`] holds the platform-neutral DPI and
//! resize math; on macOS the `macos` module (compiled only there) provides the
//! `NSApplication`/`NSWindow`/`CAMetalLayer` window over the raw Objective-C
//! runtime (RFC 0022).

pub mod diagnostics;
pub mod platform;

mod address_log;
pub mod barriers;
mod buffer_addresses;
pub mod command;
pub mod context;
pub mod descriptors;
pub mod display;
pub mod graphics;
#[cfg(target_os = "macos")]
pub mod macos;
pub mod pipeline;
pub mod pipeline_binary;
pub mod resources;
mod retired;
pub mod sync;
pub mod texture;
pub mod vkhost;
