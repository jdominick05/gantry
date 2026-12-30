//! V4: neutral resources - memory classes, formats, buffers, textures, views
//! and the mapped range of a host-visible buffer.
//!
//! Everything here is plain old data: `Copy` or owning `String`-free structs
//! with public fields, no driver types and no layout an implementation has to
//! agree on. A format the boot/menu path does not use is not in [`Format`];
//! adding one is a later slice, and the host must answer
//! [`GpuError::Unsupported`] for anything outside
//! the set instead of guessing.

mod buffer;
mod format;
mod mapped;
mod memory;
mod texture;

#[cfg(test)]
mod tests;

#[cfg(doc)]
use crate::error::GpuError;

pub use buffer::{BufferDesc, BufferUsage, ResourceState};
pub use format::{Format, TextureAspect, aspect_compatible, copy_compatible, format_compatible};
pub use mapped::{HostToken, MappedRange};
pub use memory::{GpuAddress, MemoryClass, MemoryHeapDesc, MemoryRequirements};
pub use texture::{
    ComponentMapping, ComponentSelect, SubresourceRange, TextureDesc, TextureDimension,
    TextureUsage, TextureViewDesc, TextureViewDimension,
};
