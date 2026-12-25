//! S5e1: the fixed texture ABI's host half (RFC 0005).
//!
//! A translated console shader selects its images at run time, so the host
//! cannot bind one image per binding. RFC 0005's answer keeps the descriptor
//! buffer: one runtime-owned set with a `SAMPLED_IMAGE` runtime array at
//! binding 0 and a `SAMPLER` runtime array at binding 1, both
//! `PARTIALLY_BOUND`. The runtime writes the image's array slot into the
//! translated T#'s word 0, which is the only T# field a Vulkan shader cannot
//! use; the shader loads the T# from memory and indexes the array with it.
//!
//! This module owns the fixed numbers, the T# and S# encode/decode (the
//! translation the runtime performs, stood in for here), the layout, and the
//! device feature gate. The descriptor writes go through [`crate::descriptors`].
//!
//! S5e1 covers `image_load`: one mip, one layer, a 2D float image, an identity
//! `DST_SEL` and linear data. S5e2 adds `image_sample`: word 0 of the S# in
//! `sampler` indexes the sampler array, the runtime decodes the original word 0
//! (address modes, filter mode, compare, unnormalized flag) into a `VkSampler`
//! before it overwrites it with the slot, and words 1-3 stay as the title wrote
//! them. The shader reads only word 0.

mod binding;
mod image;
mod layout;
mod sampler;
mod slots;
#[cfg(test)]
mod tests;

pub use binding::{check_features, select_binding, TextureBindingCaps, TextureBindingPath};
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use image::image_words;
pub(crate) use image::{
    image_words_shaped, FORMAT_R32_UINT, FORMAT_SINT_UNKNOWN, FORMAT_STENCIL_UINT,
    FORMAT_UINT_UNKNOWN, STORAGE_IMAGE_FLAG,
};
pub use image::{TranslatedImageDescriptor, FORMAT_RGBA8_UNORM, NULL_SLOT};
pub use layout::{fixed_layout_legacy, layout, layout_counts, legacy_bindings, STAGES};
pub use sampler::{SamplerState, TranslatedSamplerDescriptor};
pub use slots::{fit_counts, fit_counts_legacy, slot_budget, BindingOffsets, SlotCounts};
