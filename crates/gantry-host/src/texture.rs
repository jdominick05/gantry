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

use anyhow::{anyhow, ensure, Result};
use ash::vk;

use crate::context::{Context, Features, PortabilitySubset, UpdateAfterBindLimits};
use crate::descriptors::{DescriptorBuffer, DescriptorSizes};
use crate::pipeline::{Binding, BindingKind, DescriptorLayout};
use gfx10_spv::spirv::TextureReflection;

/// GFX10 `SQ_IMG_RSRC_WORD0` slot of the null image: a safety sentinel the
/// runtime writes so an untranslated zero descriptor cannot fault.
pub const NULL_SLOT: u32 = 0;

/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` for `VK_FORMAT_R8G8B8A8_UNORM`:
/// `IMG_FORMAT_8_8_8_8_UNORM` is 0x38 in `gfx10-rsrc.json`. The GFX9-era
/// value 4 is `IMG_FORMAT_8_SSCALED` on GFX10, not RGBA8.
pub const FORMAT_RGBA8_UNORM: u32 = 0x38;

/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` for `VK_FORMAT_R32_UINT`:
/// `IMG_FORMAT_32_UINT` (`NUM_FORMAT = UINT`) is 0x14.
pub(crate) const FORMAT_R32_UINT: u32 = 0x14;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` for non-`R32Uint` unsigned integer views
/// (`IMG_FORMAT_8_8_8_8_UINT`).
pub(crate) const FORMAT_UINT_UNKNOWN: u32 = 0x3C;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` for stencil-only views
/// (`IMG_FORMAT_8_UINT`).
pub(crate) const FORMAT_STENCIL_UINT: u32 = 0x05;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` for signed integer views
/// (`IMG_FORMAT_32_SINT`).
pub(crate) const FORMAT_SINT_UNKNOWN: u32 = 0x15;

/// Bit 29 of `SQ_IMG_RSRC_WORD1`, set on `VkHost` storage (`binding 2`) T#
/// records so `gfx10-spv` routes `image_load`, `image_load_mip`, and
/// `image_get_resinfo` to binding 2 instead of sampled binding 0.
/// `FORMAT` occupies bits `[28:20]` and `WIDTH_LO` occupies bits `[31:30]`.
pub(crate) const STORAGE_IMAGE_FLAG: u32 = 1 << 29;

/// GFX10 `SQ_IMG_RSRC_WORD3` for the supported form: identity `DST_SEL` 4/5/6/7,
/// base and last level 0, `SW_MODE` 0 (linear), and `TYPE` 9 (2D).
const WORD3_2D_LINEAR: u32 = 0x9000_0FAC;

/// `SQ_IMG_SAMP_WORD0` for clamp-to-edge on X, Y and Z with no anisotropy,
/// no compare and blend-only filtering: `CLAMP_X`/`CLAMP_Y`/`CLAMP_Z` are 2
/// (`SQ_TEX_CLAMP_LAST`) and every other field is 0.
const SAMP_WORD0_CLAMP_LAST: u32 = 2 | (2 << 3) | (2 << 6);

/// `RESOURCE_LEVEL` bit of word 2, which GFX10 requires to be 1.
const WORD2_RESOURCE_LEVEL: u32 = 1 << 31;

/// The words of a translated T# for a 2D image of one mip and one layer in
/// `slot`, `width` x `height` texels (each in `1..=16384`; the caller checks),
/// with `format` in the 9-bit `FORMAT` field: base address high byte 0,
/// `MIN_LOD` 0, the extent as `n - 1` (`WIDTH_LO` word 1 [31:30], `WIDTH_HI`
/// word 2 [13:0], `HEIGHT` word 2 [29:14]), `RESOURCE_LEVEL` 1, identity
/// `DST_SEL`, one level, linear `SW_MODE` and `TYPE` 9 (RFC 0005 section 4.4).
/// (#177) `VkHost`'s heap records pass `format` 0, because they are built from
/// a view whose format is authoritative and no shader reads the field (RFC
/// 0008 section 4).
pub(crate) fn image_words(slot: u32, format: u32, width: u32, height: u32) -> [u32; 8] {
    image_words_shaped(slot, format, 9, width, height, 1)
}

/// The words of a translated T# for any GFX10 `TYPE` (8=1D, 9=2D, 10=3D,
/// 11=Cube, 12=1DArray, 13=2DArray), with `depth_or_layers - 1` in
/// `SQ_IMG_RSRC_WORD4[12:0]` (`BASE_ARRAY = 0`).
pub(crate) fn image_words_shaped(
    slot: u32,
    format: u32,
    rsrc_type: u32,
    width: u32,
    height: u32,
    depth_or_layers: u32,
) -> [u32; 8] {
    let width_minus_one = width - 1;
    let height_minus_one = height - 1;
    let depth_minus_one = depth_or_layers.saturating_sub(1) & 0x1FFF;
    let word3 = (WORD3_2D_LINEAR & !(0xF << 28)) | ((rsrc_type & 0xF) << 28);
    [
        slot,
        // Base address high byte zero, MIN_LOD 0, FORMAT, and the top two
        // bits of `width - 1`.
        ((width_minus_one & 3) << 30) | ((format & 0x1FF) << 20),
        // `width - 1` bits 13:2, `height - 1`, and RESOURCE_LEVEL.
        ((width_minus_one >> 2) & 0xFFF) | (height_minus_one << 14) | WORD2_RESOURCE_LEVEL,
        word3,
        depth_minus_one,
        0,
        0,
        0,
    ]
}

/// A translated T#: the 8-dword console image descriptor whose word 0 is the
/// image-array slot (RFC 0005 section 4.2).
///
/// The runtime replaces only the base address, because the `VkImageView` owns
/// the memory and its extent and format are authoritative; every field that
/// describes the image survives. The demo stands in for the runtime by
/// building the words with [`new`](Self::new).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslatedImageDescriptor {
    words: [u32; 8],
    slot: u32,
    format: u32,
    width: u32,
    height: u32,
}

impl TranslatedImageDescriptor {
    /// The translated words for an RGBA8 2D image in `slot`.
    ///
    /// `width` and `height` are in texels; both extent fields are stored as
    /// `n - 1` and the image has one mip and one layer. The words are exactly
    /// the RFC 0005 section 8 example shape.
    pub fn new(slot: u32, format: u32, width: u32, height: u32) -> Result<Self> {
        ensure!(
            slot != NULL_SLOT,
            "slot {NULL_SLOT} is the null image sentinel, not a translated image"
        );
        ensure!(
            (1..=(1 << 14)).contains(&width),
            "texture width {width} is outside 1..=16384"
        );
        ensure!(
            (1..=(1 << 14)).contains(&height),
            "texture height {height} is outside 1..=16384"
        );
        // `FORMAT` is a 9-bit field (RFC 0005 section 4.4). Refuse the value
        // here rather than shifting it into word 1: a format like `0x238`
        // would otherwise set reserved bit 29 and decode back as RGBA8,
        // silently building a valid descriptor for the wrong format.
        ensure!(
            format == FORMAT_RGBA8_UNORM,
            "texture format {format} is not RGBA8 UNORM"
        );
        Self::decode(image_words(slot, format, width, height))
    }

    /// Decode and validate a translated T#.
    ///
    /// Refuses, by name, everything S5e1 does not support: a null or mutable
    /// format, any non-RGBA8 format, a base address that was not cleared, a
    /// mip level, a tiled `SW_MODE`, a `TYPE` that is not plain 2D (1D, 3D,
    /// cube, arrays, MSAA), an extra layer or custom pitch, and a non-identity
    /// `DST_SEL` swizzle. Words 6-7 are not decoded, as the RFC records.
    pub fn decode(words: [u32; 8]) -> Result<Self> {
        let [slot, word1, word2, word3, word4, word5, _, _] = words;
        ensure!(slot != NULL_SLOT, "null texture descriptor");
        let format = (word1 >> 20) & 0x1FF;
        ensure!(format != 0, "mutable texture format");
        ensure!(
            format == FORMAT_RGBA8_UNORM,
            "texture format {format} is not RGBA8 UNORM"
        );
        ensure!(
            word1 & 0xFF == 0,
            "translated T# still carries a base address"
        );
        ensure!((word1 >> 8) & 0xFFF == 0, "texture minimum LOD");
        ensure!(
            word2 & WORD2_RESOURCE_LEVEL != 0,
            "texture resource level is not 1"
        );
        ensure!(
            word3 & 0xFFF == (WORD3_2D_LINEAR & 0xFFF),
            "non-identity texture dst_sel"
        );
        ensure!((word3 >> 12) & 0xFF == 0, "texture mip levels");
        ensure!((word3 >> 20) & 0x1F == 0, "tiled texture");
        let ty = (word3 >> 28) & 0xF;
        match ty {
            9 => {}
            1 => {
                return Err(anyhow!("texture type 1 is not the GFX10 2D form 9"));
            }
            other => {
                return Err(anyhow!(
                    "{} (texture type {other})",
                    texture_type_name(other)
                ));
            }
        }
        ensure!(word4 == 0, "texture layers or custom pitch");
        ensure!(word5 & 0xF == 0, "texture array pitch");
        ensure!((word5 >> 4) & 0xF == 0, "texture mip levels");
        // `SQ_IMG_RSRC_WORD6`/`WORD7` are compression metadata and the
        // metadata address. S5e does not decode compression, and a compressed
        // image would fetch wrong texels, so any nonzero word is refused.
        ensure!(
            words[6] == 0 && words[7] == 0,
            "compressed texture metadata"
        );
        // `SQ_IMG_RSRC_WORD2`: WIDTH_LO is word 1 [31:30], WIDTH_HI word 2
        // [13:0] and HEIGHT word 2 [29:14]. S5e supports extents up to 16384.
        let width_minus_one = ((word1 >> 30) & 3) | ((word2 & 0x3FFF) << 2);
        let height_minus_one = (word2 >> 14) & 0xFFFF;
        ensure!(
            width_minus_one < 1 << 14 && height_minus_one < 1 << 14,
            "texture extent {}x{} exceeds 16384",
            width_minus_one + 1,
            height_minus_one + 1
        );
        Ok(Self {
            words,
            slot,
            format,
            width: width_minus_one + 1,
            height: height_minus_one + 1,
        })
    }

    /// The 8 dwords the shader loads.
    pub fn words(&self) -> [u32; 8] {
        self.words
    }

    /// The image-array slot the shader reads from word 0.
    pub fn slot(&self) -> u32 {
        self.slot
    }

    pub fn format(&self) -> u32 {
        self.format
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The `VkFormat` for the decoded `DATA_FORMAT`.
    pub fn vk_format(&self) -> vk::Format {
        debug_assert_eq!(self.format, FORMAT_RGBA8_UNORM);
        vk::Format::R8G8B8A8_UNORM
    }

    /// RFC 0005 section 6: the T# extent must equal the view's, and the view
    /// is one layer of one mip.
    pub fn matches_extent(&self, extent: vk::Extent3D) -> bool {
        self.width == extent.width && self.height == extent.height && extent.depth == 1
    }
}

/// The sampler state RFC 0005 section 4.4 supports, decoded from the title's
/// S# before word 0 is overwritten with the sampler-array slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerState {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address_u: vk::SamplerAddressMode,
    pub address_v: vk::SamplerAddressMode,
    pub address_w: vk::SamplerAddressMode,
    pub border_color: vk::BorderColor,
    /// `MIN_LOD`/`MAX_LOD` as the GFX10 U4.8 fixed-point values, in levels.
    pub min_lod: f32,
    pub max_lod: f32,
    /// `LOD_BIAS` as the GFX10 S6.8 fixed-point value, in levels.
    pub mip_lod_bias: f32,
    /// `FILTER_MODE` \[30:29\] (Table 46): 0 blend is the weighted average, 1
    /// is `MIN` and 2 is `MAX` (RFC 0012 section 16). Min and max need
    /// `Features::sampler_reduction`; [`TranslatedSamplerDescriptor::create_sampler`]
    /// refuses them without it.
    pub reduction_mode: vk::SamplerReductionMode,
}

/// A translated S#: the 4-dword console sampler descriptor whose word 0 is
/// the sampler-array slot (RFC 0005 section 4.2).
///
/// The runtime decodes the original word 0 (clamp modes, filter mode, compare
/// and unnormalized flags) into a `VkSampler`, then replaces it with the slot;
/// words 1-3 stay as the title wrote them. The shader reads only word 0. This
/// type keeps both word arrays and the decoded state, so a copy of the
/// translated words still names the same slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TranslatedSamplerDescriptor {
    original: [u32; 4],
    words: [u32; 4],
    slot: u32,
    state: SamplerState,
}

impl TranslatedSamplerDescriptor {
    /// Decode a console S# and translate it to `slot`.
    ///
    /// Everything S5e2 cannot express exactly is refused by name: anisotropy,
    /// depth compare/shadow, the reserved `FILTER_MODE` 3, unnormalized
    /// coordinates, a mirror-once/mirror-border address mode, half-border
    /// modes, table border colours, reserved filters, a secondary LOD bias,
    /// and the reserved tuning/compatibility fields.
    pub fn new(slot: u32, words: [u32; 4]) -> Result<Self> {
        ensure!(
            slot != NULL_SLOT,
            "slot {NULL_SLOT} is the null sampler sentinel, not a translated sampler"
        );
        let state = Self::decode(words)?;
        let mut translated = words;
        translated[0] = slot;
        Ok(Self {
            original: words,
            words: translated,
            slot,
            state,
        })
    }

    /// A nearest-filter, clamp-to-edge, one-mip sampler in `slot`: the RFC 0005
    /// section 8 nearest case.
    pub fn nearest_clamp(slot: u32) -> Result<Self> {
        Self::new(slot, [SAMP_WORD0_CLAMP_LAST, 0, 0, 0])
    }

    /// A bilinear-filter, clamp-to-edge, one-mip sampler in `slot`.
    pub fn bilinear_clamp(slot: u32) -> Result<Self> {
        // `XY_MAG_FILTER` [21:20] and `XY_MIN_FILTER` [23:22] are 1 (bilinear).
        Self::new(slot, [SAMP_WORD0_CLAMP_LAST, 0, (1 << 20) | (1 << 22), 0])
    }

    /// Decode and validate the title's S#. The shader never reads any of this;
    /// the runtime maps it to a `VkSampler`.
    pub fn decode(words: [u32; 4]) -> Result<SamplerState> {
        let [word0, word1, word2, word3] = words;
        let address = |shift: u32| -> Result<vk::SamplerAddressMode> {
            match (word0 >> shift) & 7 {
                0 => Ok(vk::SamplerAddressMode::REPEAT),
                1 => Ok(vk::SamplerAddressMode::MIRRORED_REPEAT),
                2 => Ok(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                3 => Err(anyhow!("sampler mirror-once address mode")),
                4 | 5 => Err(anyhow!("sampler half-border address mode")),
                6 => Ok(vk::SamplerAddressMode::CLAMP_TO_BORDER),
                _ => Err(anyhow!("sampler mirror-border address mode")),
            }
        };
        let address_u = address(0)?;
        let address_v = address(3)?;
        let address_w = address(6)?;
        // `MAX_ANISO_RATIO` [11:9], `DEPTH_COMPARE_FUNC` [14:12],
        // `FORCE_UNNORMALIZED` [15], the tuning fields [28:16], `FILTER_MODE`
        // [30:29] (read below: 0 blend, 1 min, 2 max; RFC 0012 SX2) and
        // `COMPAT_MODE` [31].
        ensure!((word0 >> 9) & 7 == 0, "sampler anisotropy");
        ensure!((word0 >> 12) & 7 == 0, "sampler compare");
        ensure!((word0 >> 15) & 1 == 0, "unnormalized sampler coordinates");
        ensure!((word0 >> 16) & 0x1FFF == 0, "sampler tuning field");
        let reduction_mode = match (word0 >> 29) & 3 {
            0 => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            1 => vk::SamplerReductionMode::MIN,
            2 => vk::SamplerReductionMode::MAX,
            _ => return Err(anyhow!("sampler min/max filter")),
        };
        ensure!((word0 >> 31) & 1 == 0, "sampler compatibility mode");
        // `MIN_LOD` [11:0] and `MAX_LOD` [23:12] are U4.8 fixed point and map
        // to `minLod`/`maxLod`. The view has one mip and the shader samples at
        // an explicit LOD 0, so the clamp cannot request a level the T# does
        // not have; an inverted clamp is not a legal sampler.
        let min_lod = (word1 & 0xFFF) as f32 / 256.0;
        let max_lod = ((word1 >> 12) & 0xFFF) as f32 / 256.0;
        ensure!(max_lod >= min_lod, "inverted sampler LOD clamp");
        // `LOD_BIAS` [13:0] is S6.8 fixed point; `LOD_BIAS_SEC` [19:14] is a
        // second, anisotropic bias S5e2 does not map.
        let bias = ((word2 & 0x3FFF) as i32) << 18 >> 18;
        let mip_lod_bias = bias as f32 / 256.0;
        ensure!((word2 >> 14) & 0x3F == 0, "sampler LOD bias");
        let mag_filter = sampler_filter((word2 >> 20) & 3)?;
        let min_filter = sampler_filter((word2 >> 22) & 3)?;
        let mipmap_mode = match (word2 >> 26) & 3 {
            0 | 1 => vk::SamplerMipmapMode::NEAREST,
            2 => vk::SamplerMipmapMode::LINEAR,
            _ => return Err(anyhow!("sampler mip filter")),
        };
        // `BORDER_COLOR_PTR` [11:0] is ignored for the built-in colours; the
        // bits between it and `BORDER_COLOR_TYPE` [31:30] are reserved.
        ensure!(word3 & 0x3FFF_F000 == 0, "sampler tuning field");
        let border_color = match (word3 >> 30) & 3 {
            0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => return Err(anyhow!("sampler border color table")),
        };
        Ok(SamplerState {
            mag_filter,
            min_filter,
            mipmap_mode,
            address_u,
            address_v,
            address_w,
            border_color,
            min_lod,
            max_lod,
            mip_lod_bias,
            reduction_mode,
        })
    }

    /// The 4 dwords the shader loads (word 0 is the sampler-array slot).
    pub fn words(&self) -> [u32; 4] {
        self.words
    }

    /// The title's S# before translation.
    pub fn original_words(&self) -> [u32; 4] {
        self.original
    }

    /// The sampler-array slot the shader reads from word 0.
    pub fn slot(&self) -> u32 {
        self.slot
    }

    /// The decoded state the runtime creates the `VkSampler` from.
    pub fn state(&self) -> SamplerState {
        self.state
    }

    /// The `VkSamplerCreateInfo` RFC 0005 section 4.5 builds from the S#.
    /// Compare and anisotropy are always off; the decode refused their fields.
    /// The reduction mode is a `pNext` struct the caller must keep alive, so
    /// it is not chained here: [`create_sampler`](Self::create_sampler) adds
    /// it, and [`SamplerState::reduction_mode`] says which one.
    pub fn create_info(&self) -> vk::SamplerCreateInfo<'static> {
        vk::SamplerCreateInfo::default()
            .mag_filter(self.state.mag_filter)
            .min_filter(self.state.min_filter)
            .mipmap_mode(self.state.mipmap_mode)
            .address_mode_u(self.state.address_u)
            .address_mode_v(self.state.address_v)
            .address_mode_w(self.state.address_w)
            .mip_lod_bias(self.state.mip_lod_bias)
            .anisotropy_enable(false)
            .max_anisotropy(1.0)
            .compare_enable(false)
            .compare_op(vk::CompareOp::NEVER)
            .min_lod(self.state.min_lod)
            .max_lod(self.state.max_lod)
            .border_color(self.state.border_color)
            .unnormalized_coordinates(false)
    }

    /// Create the `VkSampler` this S# names. The caller destroys it with
    /// `vkDestroySampler` after the GPU is done with every descriptor that
    /// references it.
    pub fn create_sampler(&self, context: &Context) -> Result<vk::Sampler> {
        check_sampler_lod_bias(
            self.state.mip_lod_bias,
            context.limits.max_sampler_lod_bias,
            &context.features.portability_subset,
        )?;
        let mut reduction =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(self.state.reduction_mode);
        let mut info = self.create_info();
        if self.state.reduction_mode != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
            // RFC 0012 section 13.2: min/max filtering needs both halves.
            ensure!(
                context.features.sampler_reduction(),
                "sampler min/max filter"
            );
            info = info.push_next(&mut reduction);
        }
        unsafe { context.device.create_sampler(&info, None) }
            .map_err(|error| anyhow!("vkCreateSampler failed: {error}"))
    }

    /// The sampler-array slot a translated S# names: word 0, the only field
    /// the shader reads. A copy of the 16 translated bytes keeps the slot.
    pub fn translated_slot(words: [u32; 4]) -> Result<u32> {
        ensure!(words[0] != NULL_SLOT, "null sampler descriptor");
        Ok(words[0])
    }
}

/// The legacy S# path's sampler LOD bias row. A device with
/// `VK_KHR_portability_subset` enabled and `samplerMipLodBias` unsupported
/// accepts only zero, even if its raw `maxSamplerLodBias` is non-zero; both
/// the raw limit and the portability bit must allow a non-zero bias.
fn check_sampler_lod_bias(
    bias: f32,
    max_lod_bias: f32,
    portability: &PortabilitySubset,
) -> Result<()> {
    let effective = portability.effective_max_sampler_lod_bias(max_lod_bias);
    ensure!(
        bias.abs() <= effective,
        "sampler lod bias {} exceeds effective maxSamplerLodBias {}",
        bias,
        effective
    );
    Ok(())
}

/// `XY_MAG_FILTER`/`XY_MIN_FILTER`: 0 point, 1 bilinear.
fn sampler_filter(value: u32) -> Result<vk::Filter> {
    match value {
        0 => Ok(vk::Filter::NEAREST),
        1 => Ok(vk::Filter::LINEAR),
        _ => Err(anyhow!("sampler filter")),
    }
}

/// Name the `TYPE` field a refusal is about, so a 1D, 3D, cube, array or MSAA
/// descriptor is refused as that shape rather than as a number.
fn texture_type_name(ty: u32) -> &'static str {
    // TYPE 8..15 repeat 0..7 with the depth bit set; 9 is the supported 2D
    // form and 1 its depth-less spelling (refused separately).
    match ty & 7 {
        0 => "1D texture",
        2 => "3D texture",
        3 => "cube texture",
        4 => "1D array texture",
        5 => "2D array texture",
        6 | 7 => "MSAA texture",
        _ => "texture type",
    }
}

/// The selected backend for RFC 0005's fixed texture set (RFC 0023).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureBindingPath {
    /// `VK_EXT_descriptor_buffer` heap + descriptor-buffer set layout.
    DescriptorBuffer,
    /// Ordinary descriptor set from an update-after-bind pool, with
    /// `PARTIALLY_BOUND | UPDATE_AFTER_BIND` runtime-array bindings.
    LegacyUpdateAfterBind,
}

/// Device capabilities that decide the fixed texture set's backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureBindingCaps {
    pub descriptor_buffer: bool,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub descriptor_binding_partially_bound: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_write_without_format: bool,
    pub descriptor_binding_sampled_image_update_after_bind: bool,
    pub descriptor_binding_storage_image_update_after_bind: bool,
}

impl TextureBindingCaps {
    pub fn from_features(features: &Features) -> Self {
        Self {
            descriptor_buffer: features.descriptor_buffer,
            descriptor_indexing: features.descriptor_indexing,
            runtime_descriptor_array: features.runtime_descriptor_array,
            descriptor_binding_partially_bound: features.descriptor_binding_partially_bound,
            shader_sampled_image_array_non_uniform_indexing: features
                .shader_sampled_image_array_non_uniform_indexing,
            shader_storage_image_array_non_uniform_indexing: features
                .shader_storage_image_array_non_uniform_indexing,
            shader_storage_image_write_without_format: features
                .shader_storage_image_write_without_format,
            descriptor_binding_sampled_image_update_after_bind: features
                .descriptor_binding_sampled_image_update_after_bind,
            descriptor_binding_storage_image_update_after_bind: features
                .descriptor_binding_storage_image_update_after_bind,
        }
    }
}

/// Choose RFC 0005's fixed-set backend from advertised capabilities and
/// update-after-bind limits (RFC 0023).
///
/// Descriptor buffers are preferred whenever enabled, preserving the existing
/// Windows/Linux path. Otherwise the legacy update-after-bind path is chosen
/// only when every required feature and a usable fit (at least two slots per
/// array: the sentinel plus one usable slot) are present. The error string
/// names each missing feature or limiting field; nothing is approximated.
pub fn select_binding(
    caps: &TextureBindingCaps,
    limits: &vk::PhysicalDeviceLimits,
    uab: &UpdateAfterBindLimits,
    wanted: SlotCounts,
) -> std::result::Result<(TextureBindingPath, SlotCounts), String> {
    let mut missing = Vec::new();
    for (present, name) in [
        (caps.descriptor_indexing, "descriptorIndexing"),
        (caps.runtime_descriptor_array, "runtimeDescriptorArray"),
        (
            caps.descriptor_binding_partially_bound,
            "descriptorBindingPartiallyBound",
        ),
        (
            caps.shader_sampled_image_array_non_uniform_indexing,
            "shaderSampledImageArrayNonUniformIndexing",
        ),
        (
            caps.shader_storage_image_array_non_uniform_indexing,
            "shaderStorageImageArrayNonUniformIndexing",
        ),
        (
            caps.shader_storage_image_write_without_format,
            "shaderStorageImageWriteWithoutFormat",
        ),
    ] {
        if !present {
            missing.push(name);
        }
    }
    if caps.descriptor_buffer {
        if missing.is_empty() {
            return Ok((TextureBindingPath::DescriptorBuffer, wanted));
        }
        return Err(format!(
            "needs {}, which the device does not offer",
            missing.join(", ")
        ));
    }
    for (present, name) in [
        (
            caps.descriptor_binding_sampled_image_update_after_bind,
            "descriptorBindingSampledImageUpdateAfterBind",
        ),
        (
            caps.descriptor_binding_storage_image_update_after_bind,
            "descriptorBindingStorageImageUpdateAfterBind",
        ),
    ] {
        if !present {
            missing.push(name);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "needs {} (VK_EXT_descriptor_buffer is not enabled), which the device does not offer",
            missing.join(", ")
        ));
    }
    let fit = fit_counts_legacy(limits, uab, wanted);
    if fit.images < 2 || fit.samplers < 2 || fit.storage_images < 2 {
        return Err(format!(
            "needs at least two slots per array under update-after-bind limits \
             (requested {} images / {} samplers / {} storage images, fitted {} / {} / {}; \
             maxPerStageDescriptorUpdateAfterBindSampledImages={}, \
             maxPerStageDescriptorUpdateAfterBindSamplers={}, \
             maxPerStageDescriptorUpdateAfterBindStorageImages={}, \
             maxDescriptorSetUpdateAfterBindSampledImages={}, \
             maxDescriptorSetUpdateAfterBindSamplers={}, \
             maxDescriptorSetUpdateAfterBindStorageImages={}, \
             maxSamplerAllocationCount={}, maxPerStageUpdateAfterBindResources={}, \
             maxUpdateAfterBindDescriptorsInAllPools={}, maxPerSetDescriptors={})",
            wanted.images,
            wanted.samplers,
            wanted.storage_images,
            fit.images,
            fit.samplers,
            fit.storage_images,
            uab.max_per_stage_descriptor_sampled_images,
            uab.max_per_stage_descriptor_samplers,
            uab.max_per_stage_descriptor_storage_images,
            uab.max_descriptor_set_sampled_images,
            uab.max_descriptor_set_samplers,
            uab.max_descriptor_set_storage_images,
            limits.max_sampler_allocation_count,
            uab.max_per_stage_resources,
            uab.max_descriptors_in_all_pools,
            uab.max_per_set_descriptors,
        ));
    }
    Ok((TextureBindingPath::LegacyUpdateAfterBind, fit))
}

/// Refuse a device that offers neither the descriptor-buffer path nor the
/// legacy update-after-bind path with usable limits.
///
/// The descriptor-buffer path keeps RFC 0005's seven features and is
/// preferred whenever enabled; the legacy path requires the indexing features
/// plus the two update-after-bind features and a fit of at least two slots per
/// array (RFC 0023).
pub fn check_features(context: &Context) -> Result<()> {
    let caps = TextureBindingCaps::from_features(&context.features);
    select_binding(
        &caps,
        &context.limits,
        &context.update_after_bind,
        SlotCounts::BINDLESS,
    )
    .map(|_| ())
    .map_err(|why| anyhow!("texture binding on {}: {why}", context.name))
}

/// How many slots each array of the fixed set holds (RFC 0013 section 8.3).
///
/// The three arrays have separate budgets: a bindless heap names far more
/// images than samplers (D3D12 caps a shader-visible sampler heap at 2,048
/// and equal descriptions share one slot), and a sampled-image slot and a
/// storage-image slot are not interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotCounts {
    /// Binding 0, the `SAMPLED_IMAGE` array.
    pub images: u32,
    /// Binding 1, the `SAMPLER` array.
    pub samplers: u32,
    /// Binding 2, the `STORAGE_IMAGE` array.
    pub storage_images: u32,
}

impl SlotCounts {
    /// What `VkHost` asks of the device: 65,536 sampled-image slots, 2,049
    /// sampler slots (slot 0, the null sampler, plus D3D12's 2,048-sampler
    /// heap), and 32,768 storage-image slots. The proposal is not a floor
    /// this host enforces: the device lowers each count to what its limits
    /// hold, and [`Self::shortfalls`] names the arrays that fell short.
    pub const BINDLESS: Self = Self {
        images: 65_536,
        samplers: 2_049,
        storage_images: 32_768,
    };

    /// The same count for every array.
    pub const fn uniform(count: u32) -> Self {
        Self {
            images: count,
            samplers: count,
            storage_images: count,
        }
    }

    /// The smallest of the three counts.
    pub fn least(self) -> u32 {
        self.images.min(self.samplers).min(self.storage_images)
    }

    /// The arrays holding fewer slots than `target`, by the name the
    /// refusal of that array's exhaustion uses (`"image slots exhausted"`,
    /// `"sampler slots exhausted"`, `"storage slots exhausted"`). Empty when
    /// the device reaches the target.
    pub fn shortfalls(self, target: Self) -> Vec<&'static str> {
        let mut short = Vec::new();
        if self.images < target.images {
            short.push("image slots exhausted");
        }
        if self.samplers < target.samplers {
            short.push("sampler slots exhausted");
        }
        if self.storage_images < target.storage_images {
            short.push("storage slots exhausted");
        }
        short
    }
}

/// The byte offsets of the three bindings in the set layout, which the driver
/// reports (`vkGetDescriptorSetLayoutBindingOffsetEXT`) and which count
/// against each array's descriptor-buffer range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindingOffsets {
    pub images: u64,
    pub samplers: u64,
    pub storage_images: u64,
}

/// `wanted`, clamped by the per-stage limits and by the descriptor-buffer
/// ranges.
///
/// A descriptor-buffer range is measured from the address the buffer was bound
/// at, so a binding's own layout offset
/// (`image_offset`/`sampler_offset`/`storage_image_offset`, from
/// `vkGetDescriptorSetLayoutBindingOffsetEXT`) counts against its array: the
/// last slot ends at `offset + count * descriptor_size`.
pub fn slot_budget(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: u32,
    image_offset: u64,
    sampler_offset: u64,
    storage_image_offset: u64,
) -> Result<u32> {
    let budget = fitting_slots(
        limits,
        sizes,
        wanted,
        image_offset,
        sampler_offset,
        storage_image_offset,
    );
    ensure!(
        budget > 0,
        "the device has no room for one sampled image, sampler and storage image slot"
    );
    u32::try_from(budget).map_err(|_| anyhow!("texture slot budget overflows"))
}

/// The slot count that fits, or 0 when the binding offsets leave no room.
///
/// One slot costs one sampled image, one sampler and one storage image; each
/// array's last slot ends at `binding_offset + count * descriptor_size`.
fn fitting_slots(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: u32,
    image_offset: u64,
    sampler_offset: u64,
    storage_image_offset: u64,
) -> u64 {
    let fit = fit_counts(
        limits,
        sizes,
        SlotCounts::uniform(wanted),
        BindingOffsets {
            images: image_offset,
            samplers: sampler_offset,
            storage_images: storage_image_offset,
        },
    );
    u64::from(fit.least())
}

/// What each array holds of `wanted` (RFC 0013 section 8.3), each count
/// lowered by its own limits and 0 when the offsets leave no room:
///
/// - sampled images: `maxPerStageDescriptorSampledImages` and the resource
///   descriptor-buffer range;
/// - samplers: `maxPerStageDescriptorSamplers`, `maxSamplerAllocationCount`
///   (every slot is one live `VkSampler`, so the array can never hold more
///   than the device allows at once) and the sampler descriptor-buffer range;
/// - storage images: `maxPerStageDescriptorStorageImages` and the resource
///   range.
///
/// Each array's last slot ends at `binding_offset + count * descriptor_size`.
pub fn fit_counts(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: SlotCounts,
    offsets: BindingOffsets,
) -> SlotCounts {
    let room = |range: u64, offset: u64, size: u64| range.saturating_sub(offset) / size.max(1);
    let clamp = |wanted: u32, limit: u64, room: u64| -> u32 {
        u64::from(wanted).min(limit).min(room) as u32
    };
    let mut images = clamp(
        wanted.images,
        u64::from(limits.max_per_stage_descriptor_sampled_images),
        room(
            sizes.max_resource_range,
            offsets.images,
            sizes.sampled_image,
        ),
    );
    let samplers = clamp(
        wanted.samplers,
        u64::from(limits.max_per_stage_descriptor_samplers)
            .min(u64::from(limits.max_sampler_allocation_count)),
        room(sizes.max_sampler_range, offsets.samplers, sizes.sampler),
    );
    let mut storage_images = clamp(
        wanted.storage_images,
        u64::from(limits.max_per_stage_descriptor_storage_images),
        room(
            sizes.max_resource_range,
            offsets.storage_images,
            sizes.storage_image,
        ),
    );
    // VUID-VkPipelineLayoutCreateInfo-pSetLayouts-00293: the sum of sampled
    // and storage images in one stage must fit `maxPerStageResources` when the
    // limit is reported (> 0). Scale proportionally so both keep >= 1 slot.
    cap_images_and_storage(
        &mut images,
        &mut storage_images,
        limits.max_per_stage_resources,
    );
    SlotCounts {
        images,
        samplers,
        storage_images,
    }
}

/// Cap `images + storage_images` to `cap` when it is reported (`> 0`), scaling
/// proportionally and keeping both nonzero when `cap >= 2`.
fn cap_images_and_storage(images: &mut u32, storage_images: &mut u32, cap: u32) {
    let cap = u64::from(cap);
    let total = u64::from(*images) + u64::from(*storage_images);
    if cap == 0 || total <= cap {
        return;
    }
    if cap >= 2 && *images > 0 && *storage_images > 0 {
        *images = ((u64::from(*images) * cap) / total).clamp(1, cap - 1) as u32;
        *storage_images = (cap - u64::from(*images)).min(u64::from(*storage_images)) as u32;
    } else {
        *images = u64::from(*images).min(cap) as u32;
        *storage_images = (cap - u64::from(*images)).min(u64::from(*storage_images)) as u32;
    }
}

/// Fit `wanted` against the update-after-bind limits of RFC 0023's legacy
/// fixed-set layout. Each array is bounded by its per-stage and per-set
/// update-after-bind limits (and samplers by `maxSamplerAllocationCount`);
/// `images + storage_images` is capped by `maxPerStageUpdateAfterBindResources`;
/// and the total is capped by
/// `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`.
/// `maxPerSetDescriptors` is the Maintenance3 per-set total descriptor limit
/// (1,212 on MoltenVK 1.4.2, which is below the requested slot total);
/// `maxUpdateAfterBindDescriptorsInAllPools` bounds the update-after-bind pool.
///
/// Proportional scaling keeps at least two slots per array whenever the total
/// cap is at least six and each per-array count is at least two; otherwise a
/// smaller floor is used so selection refuses arrays that cannot hold a
/// sentinel plus one usable slot. Counts never rise, the result never sums
/// above the cap, and a zero limit leaves zero counts so selection refuses by
/// name.
pub fn fit_counts_legacy(
    limits: &vk::PhysicalDeviceLimits,
    uab: &UpdateAfterBindLimits,
    wanted: SlotCounts,
) -> SlotCounts {
    let zero = SlotCounts {
        images: 0,
        samplers: 0,
        storage_images: 0,
    };
    let clamp = |wanted: u32, caps: &[u32]| -> u32 {
        caps.iter().fold(wanted, |count, &cap| count.min(cap))
    };
    let mut images = clamp(
        wanted.images,
        &[
            uab.max_per_stage_descriptor_sampled_images,
            uab.max_descriptor_set_sampled_images,
        ],
    );
    let samplers = clamp(
        wanted.samplers,
        &[
            uab.max_per_stage_descriptor_samplers,
            uab.max_descriptor_set_samplers,
            limits.max_sampler_allocation_count,
        ],
    );
    let mut storage_images = clamp(
        wanted.storage_images,
        &[
            uab.max_per_stage_descriptor_storage_images,
            uab.max_descriptor_set_storage_images,
        ],
    );
    cap_images_and_storage(
        &mut images,
        &mut storage_images,
        uab.max_per_stage_resources,
    );
    let total_cap = u64::from(
        uab.max_per_set_descriptors
            .min(uab.max_descriptors_in_all_pools),
    );
    let total = u64::from(images) + u64::from(samplers) + u64::from(storage_images);
    if total == 0 {
        return zero;
    }
    if total_cap == 0 {
        return zero;
    }
    if total <= total_cap {
        return SlotCounts {
            images,
            samplers,
            storage_images,
        };
    }
    let counts = [images, samplers, storage_images];
    if counts.contains(&0) || total_cap < 3 {
        return zero;
    }
    // Keep a sentinel + one usable slot for every array when the total cap
    // can hold six descriptors and every array's own counts allow it.
    let floor = if total_cap >= 6 && counts.iter().all(|&count| count >= 2) {
        2u64
    } else {
        1u64
    };
    if 3 * floor > total_cap {
        return zero;
    }
    let total_extra = total - 3 * floor;
    let extra_budget = total_cap - 3 * floor;
    let mut scaled = [0u64; 3];
    let mut remainders = [0u64; 3];
    for index in 0..3 {
        let extra = u64::from(counts[index]) - floor;
        let product = extra * extra_budget;
        scaled[index] = floor + product / total_extra;
        remainders[index] = product % total_extra;
    }
    let mut used: u64 = scaled.iter().sum();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| remainders[b].cmp(&remainders[a]).then(a.cmp(&b)));
    for index in order {
        if used >= total_cap {
            break;
        }
        if scaled[index] < u64::from(counts[index]) {
            scaled[index] += 1;
            used += 1;
        }
    }
    SlotCounts {
        images: scaled[0] as u32,
        samplers: scaled[1] as u32,
        storage_images: scaled[2] as u32,
    }
}

/// The counts the next trial layout is built with, after one trial of `want`
/// fit as `fit` (which is not `want`). An array that fit some slots takes that
/// count. The bindings follow one another in binding order, so an array's
/// offset grows with every array before it: when one fit nothing, it and every
/// array before it halve, because shrinking the arrays ahead of it is what
/// moves its offset back inside its range. The counts only shrink, so the
/// trials end.
fn shrink(want: SlotCounts, fit: SlotCounts) -> Result<SlotCounts> {
    let (want, fit) = (
        [want.images, want.samplers, want.storage_images],
        [fit.images, fit.samplers, fit.storage_images],
    );
    let last_empty = fit.iter().rposition(|&count| count == 0);
    let mut next = [0; 3];
    for (index, next) in next.iter_mut().enumerate() {
        *next = match last_empty {
            Some(last) if index <= last => want[index] / 2,
            _ => fit[index],
        };
    }
    ensure!(
        next.iter().all(|&count| count > 0),
        "the device has no room for one sampled image, sampler and storage image slot"
    );
    Ok(SlotCounts {
        images: next[0],
        samplers: next[1],
        storage_images: next[2],
    })
}

/// Build trial layouts until one fits its own binding offsets: `build` makes a
/// layout for the counts and reports its offsets, `discard` destroys a trial
/// that did not fit. Each count starts at `wanted` lowered by the limits, and
/// never rises.
fn settle<L>(
    limits: &vk::PhysicalDeviceLimits,
    sizes: DescriptorSizes,
    wanted: SlotCounts,
    mut build: impl FnMut(SlotCounts) -> Result<(L, BindingOffsets)>,
    mut discard: impl FnMut(L),
) -> Result<(SlotCounts, L)> {
    // The limits alone, with no offsets, bound the first trial.
    let mut want = fit_counts(limits, sizes, wanted, BindingOffsets::default());
    want = SlotCounts {
        images: want.images.max(1),
        samplers: want.samplers.max(1),
        storage_images: want.storage_images.max(1),
    };
    loop {
        let (layout, offsets) = build(want)?;
        let fit = fit_counts(limits, sizes, want, offsets);
        if fit == want {
            return Ok((want, layout));
        }
        discard(layout);
        want = shrink(want, fit)?;
    }
}

/// The slot count and the fixed set layout: binding 0 a `SAMPLED_IMAGE` runtime
/// array, binding 1 a `SAMPLER` runtime array, binding 2 a `STORAGE_IMAGE`
/// runtime array, all `PARTIALLY_BOUND`, on a descriptor buffer.
///
/// Every translated texture module uses these numbers
/// ([`TextureReflection`]); the module's reflection record names the same
/// constants. The count comes from [`slot_budget`], but the binding offsets
/// are only known once a layout exists, so a count that does not fit after the
/// offsets is reduced and the layout rebuilt (at most a few times, since the
/// count only shrinks).
pub fn layout(
    device: &ash::Device,
    descriptor_buffer: &DescriptorBuffer,
    limits: &vk::PhysicalDeviceLimits,
    wanted: u32,
) -> Result<(u32, DescriptorLayout)> {
    let sizes = descriptor_buffer.sizes();
    let mut budget = wanted
        .min(limits.max_per_stage_descriptor_sampled_images)
        .min(limits.max_per_stage_descriptor_samplers)
        .min(limits.max_per_stage_descriptor_storage_images)
        .max(1);
    loop {
        let layout = fixed_layout(device, STAGES, budget, budget, budget)?;
        let image_offset =
            descriptor_buffer.binding_offset(layout.layout, TextureReflection::IMAGE_BINDING);
        let sampler_offset =
            descriptor_buffer.binding_offset(layout.layout, TextureReflection::SAMPLER_BINDING);
        let storage_image_offset = descriptor_buffer
            .binding_offset(layout.layout, TextureReflection::STORAGE_IMAGE_BINDING);
        let fit = fitting_slots(
            limits,
            sizes,
            budget,
            image_offset,
            sampler_offset,
            storage_image_offset,
        );
        if fit == u64::from(budget) {
            return Ok((budget, layout));
        }
        layout.destroy(device);
        // A trial whose offsets exhaust a range may still shrink into a
        // fitting layout, because the offsets move with the count. Zero
        // therefore halves the trial rather than proving the device has no
        // room for any texture slot.
        budget = if fit == 0 {
            budget / 2
        } else {
            u32::try_from(fit).map_err(|_| anyhow!("texture slot budget overflows"))?
        };
        ensure!(
            budget > 0,
            "the device has no room for one sampled image, sampler and storage image slot"
        );
    }
}

/// The fixed set layout with a separate count per array (RFC 0013 section
/// 8.3), visible to `stages` (the device's
/// [`Features::pipeline_stages`](crate::context::Features::pipeline_stages):
/// [`STAGES`] and, where the device enabled it, the mesh stage), and the counts it holds: each of `wanted` lowered by the device's
/// limits and by the descriptor-buffer ranges, never raised. The device's
/// answer is returned, not refused: a device that holds fewer than
/// [`SlotCounts::BINDLESS`] still gets a working set, and the caller reads
/// [`SlotCounts::shortfalls`] to say which array fell short. It fails only
/// when an array cannot hold one slot.
///
/// The offsets of the bindings are only known once a layout exists, and they
/// move with the counts (the sampler array starts after the image array), so
/// a trial that does not fit its own offsets is rebuilt smaller.
pub fn layout_counts(
    device: &ash::Device,
    descriptor_buffer: &DescriptorBuffer,
    limits: &vk::PhysicalDeviceLimits,
    wanted: SlotCounts,
    stages: vk::ShaderStageFlags,
) -> Result<(SlotCounts, DescriptorLayout)> {
    settle(
        limits,
        descriptor_buffer.sizes(),
        wanted,
        |counts| {
            let layout = fixed_layout(
                device,
                stages,
                counts.images,
                counts.samplers,
                counts.storage_images,
            )?;
            let offsets = BindingOffsets {
                images: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::IMAGE_BINDING),
                samplers: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::SAMPLER_BINDING),
                storage_images: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::STORAGE_IMAGE_BINDING),
            };
            Ok((layout, offsets))
        },
        |layout| layout.destroy(device),
    )
}

/// The stages the fixed set is visible to on a device without mesh shaders:
/// every stage the host builds a vertex, fragment or compute pipeline for.
/// S5e's modules are compute-only, but `VkHost`'s graphics pipelines read the
/// same set (#168), and a layout may name stages a pipeline does not use; the
/// per-stage slot limits apply to each stage alike. A device that enabled
/// `VK_EXT_mesh_shader` adds the mesh stage
/// ([`Features::pipeline_stages`](crate::context::Features::pipeline_stages),
/// RFC 0014 section 7.2).
pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

/// The three bindings of the fixed set for the legacy update-after-bind
/// backend: runtime-array counts are the fitted slot counts, and all three
/// carry `PARTIALLY_BOUND | UPDATE_AFTER_BIND` (RFC 0023).
pub fn legacy_bindings(stages: vk::ShaderStageFlags, counts: SlotCounts) -> [Binding; 3] {
    [
        Binding::new(TextureReflection::IMAGE_BINDING, BindingKind::SampledImage)
            .count(counts.images)
            .stages(stages)
            .partially_bound()
            .update_after_bind(),
        Binding::new(TextureReflection::SAMPLER_BINDING, BindingKind::Sampler)
            .count(counts.samplers)
            .stages(stages)
            .partially_bound()
            .update_after_bind(),
        Binding::new(
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
        )
        .count(counts.storage_images)
        .stages(stages)
        .partially_bound()
        .update_after_bind(),
    ]
}

/// The fixed layout for the legacy update-after-bind backend (RFC 0023).
pub fn fixed_layout_legacy(
    device: &ash::Device,
    stages: vk::ShaderStageFlags,
    counts: SlotCounts,
) -> Result<DescriptorLayout> {
    ensure!(
        counts.images > 0 && counts.samplers > 0 && counts.storage_images > 0,
        "the fixed texture set needs at least one image, sampler and storage image slot"
    );
    let bindings = legacy_bindings(stages, counts);
    DescriptorLayout::new_update_after_bind(device, &bindings)
}

/// The fixed layout at exactly these counts.
fn fixed_layout(
    device: &ash::Device,
    stages: vk::ShaderStageFlags,
    images: u32,
    samplers: u32,
    storage_images: u32,
) -> Result<DescriptorLayout> {
    ensure!(
        images > 0 && samplers > 0 && storage_images > 0,
        "the fixed texture set needs at least one image, sampler and storage image slot"
    );
    let bindings = [
        Binding::new(TextureReflection::IMAGE_BINDING, BindingKind::SampledImage)
            .count(images)
            .stages(stages)
            .partially_bound(),
        Binding::new(TextureReflection::SAMPLER_BINDING, BindingKind::Sampler)
            .count(samplers)
            .stages(stages)
            .partially_bound(),
        Binding::new(
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
        )
        .count(storage_images)
        .stages(stages)
        .partially_bound(),
    ];
    DescriptorLayout::new_descriptor_buffer(device, &bindings)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The RFC 0005 section 8 example for a 4x4 RGBA8 image at slot 1.
    #[test]
    fn the_rfc_example_t_sharp_round_trips() {
        let descriptor = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).unwrap();
        assert_eq!(
            descriptor.words(),
            [
                1,
                (3 << 30) | (0x38 << 20),
                (3 << 14) | WORD2_RESOURCE_LEVEL,
                WORD3_2D_LINEAR,
                0,
                0,
                0,
                0,
            ]
        );
        assert_eq!(descriptor.slot(), 1);
        assert_eq!(descriptor.width(), 4);
        assert_eq!(descriptor.height(), 4);
        assert_eq!(descriptor.vk_format(), vk::Format::R8G8B8A8_UNORM);
        // The words decode back to the same fields.
        let decoded = TranslatedImageDescriptor::decode(descriptor.words()).unwrap();
        assert_eq!(decoded, descriptor);
    }

    #[test]
    fn the_extent_fields_reach_their_full_range() {
        for (width, height) in [(1, 1), (3, 7), (4, 4), (1 << 14, 1 << 14), (255, 256)] {
            let descriptor =
                TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, width, height).unwrap();
            let decoded = TranslatedImageDescriptor::decode(descriptor.words()).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (width, height));
        }
        // One past the 14-bit fields.
        assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 1 << 14 | 1, 4).is_err());
        assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 1 << 14 | 1).is_err());
        assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 0, 4).is_err());
        assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 0).is_err());
        assert!(TranslatedImageDescriptor::new(0, FORMAT_RGBA8_UNORM, 4, 4).is_err());
    }

    /// `new` takes the 9-bit `FORMAT` field, not an arbitrary u32. A value
    /// whose low nine bits are RGBA8 but whose bit 29 is set used to be
    /// shifted into the reserved bit and decode back as a valid RGBA8 T#,
    /// silently ignoring the format the caller asked for.
    #[test]
    fn the_t_sharp_writer_refuses_a_format_outside_the_field() {
        for format in [0, 1, 4, 0x100, 0x200, 0x238, 0x438, u32::MAX] {
            let error = TranslatedImageDescriptor::new(1, format, 4, 4)
                .unwrap_err()
                .to_string();
            assert_eq!(error, format!("texture format {format} is not RGBA8 UNORM"));
        }
        assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).is_ok());
    }

    /// Every field the runtime validates is refused by name.
    #[test]
    fn unsupported_t_sharps_are_refused_by_name() {
        let words = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4)
            .unwrap()
            .words();
        let with = |index: usize, value: u32| {
            let mut changed = words;
            changed[index] = value;
            TranslatedImageDescriptor::decode(changed)
                .unwrap_err()
                .to_string()
        };
        // Null and mutable descriptors.
        assert_eq!(with(0, NULL_SLOT), "null texture descriptor");
        assert_eq!(with(1, words[1] & !(0x1FF << 20)), "mutable texture format");
        // Integer, depth, compressed or typed: any other format is not exact.
        // GFX9's RGBA8 value 4 is 8_SSCALED on GFX10 and is refused too.
        for format in [1, 2, 3, 4, 5, 10, 13, 0x7F] {
            let message = with(1, (words[1] & !(0x1FF << 20)) | (format << 20));
            assert_eq!(
                message,
                format!("texture format {format} is not RGBA8 UNORM")
            );
        }
        // The base address high byte must be cleared.
        assert_eq!(
            with(1, words[1] | 0x40),
            "translated T# still carries a base address"
        );
        // MIN_LOD, BASE_LEVEL/LAST_LEVEL, MAX_MIP and words 4/5 are one mip.
        assert_eq!(with(1, words[1] | (1 << 8)), "texture minimum LOD");
        assert_eq!(with(3, words[3] | (1 << 12)), "texture mip levels");
        assert_eq!(with(5, words[5] | (1 << 4)), "texture mip levels");
        assert_eq!(
            with(2, words[2] & !WORD2_RESOURCE_LEVEL),
            "texture resource level is not 1"
        );
        assert_eq!(with(4, 1), "texture layers or custom pitch");
        // ARRAY_PITCH is word 5 [3:0]; MAX_MIP is [7:4]. Every bit of both
        // fields is a field the runtime refuses, not just their low bit.
        for bit in 0..4 {
            assert_eq!(with(5, 1 << bit), "texture array pitch", "bit {bit}");
        }
        for bit in 4..8 {
            assert_eq!(with(5, 1 << bit), "texture mip levels", "bit {bit}");
        }
        assert_eq!(with(6, 1), "compressed texture metadata");
        assert_eq!(with(6, u32::MAX), "compressed texture metadata");
        assert_eq!(with(7, 1), "compressed texture metadata");
        assert_eq!(with(7, u32::MAX), "compressed texture metadata");
        // Tiled data and a non-identity swizzle.
        assert_eq!(with(3, words[3] | (1 << 20)), "tiled texture");
        assert_eq!(with(3, words[3] & !0x800), "non-identity texture dst_sel");
        // TYPE: 1D, 3D, cube, arrays and MSAA are named shapes.
        for (ty, name) in [
            (0, "1D texture"),
            (10, "3D texture"),
            (3, "cube texture"),
            (11, "cube texture"),
            (4, "1D array texture"),
            (5, "2D array texture"),
            (13, "2D array texture"),
            (6, "MSAA texture"),
            (15, "MSAA texture"),
        ] {
            let message = with(3, (words[3] & !(0xF << 28)) | (ty << 28));
            assert_eq!(message, format!("{name} (texture type {ty})"), "type {ty}");
        }
        // TYPE 1 is 2D without the depth bit; the RFC still requires 9.
        assert_eq!(
            with(3, (words[3] & !(0xF << 28)) | (1 << 28)),
            "texture type 1 is not the GFX10 2D form 9"
        );
    }

    /// A translated T# has a slot in word 0, not a console base address. A
    /// base whose high byte is nonzero is still a base, including one at the
    /// top of the 48-bit space; a base plus an offset that wraps back to zero
    /// would otherwise look like a small slot, so the high byte is the
    /// marker the runtime checks.
    #[test]
    fn a_translated_t_sharp_refuses_a_console_base_address() {
        let words = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4)
            .unwrap()
            .words();
        for high in [1u32, 0x7F, 0x80, 0xFF] {
            let mut changed = words;
            changed[1] |= high;
            assert_eq!(
                TranslatedImageDescriptor::decode(changed)
                    .unwrap_err()
                    .to_string(),
                "translated T# still carries a base address",
                "base high byte {high:#x}"
            );
        }
        // The low half of the address is word 0. With the base high byte set
        // (an address at the 48-bit edge) and a wrapping low half it is still
        // a base, not a slot: the high byte refuses it before the slot is
        // used.
        let mut wrapped = words;
        wrapped[0] = u32::MAX;
        wrapped[1] |= 0xFF;
        assert_eq!(
            TranslatedImageDescriptor::decode(wrapped)
                .unwrap_err()
                .to_string(),
            "translated T# still carries a base address"
        );
        // The same low half with a cleared high byte is the largest slot the
        // shader can name; the host writer, not the decoder, bounds it.
        let largest_slot = TranslatedImageDescriptor::new(u32::MAX, FORMAT_RGBA8_UNORM, 4, 4)
            .expect("the decoder does not know the array count");
        assert_eq!(largest_slot.slot(), u32::MAX);
    }

    #[test]
    fn a_t_sharp_must_match_the_view_extent() {
        let descriptor = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).unwrap();
        let extent = |width, height, depth| vk::Extent3D {
            width,
            height,
            depth,
        };
        assert!(descriptor.matches_extent(extent(4, 4, 1)));
        assert!(!descriptor.matches_extent(extent(8, 4, 1)));
        assert!(!descriptor.matches_extent(extent(4, 8, 1)));
        assert!(!descriptor.matches_extent(extent(4, 4, 2)), "one layer");
    }

    #[test]
    fn slot_budget_is_clamped_by_the_limits_and_ranges() {
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.max_per_stage_descriptor_sampled_images = 16;
        limits.max_per_stage_descriptor_samplers = 8;
        limits.max_per_stage_descriptor_storage_images = 12;
        limits.max_sampler_allocation_count = u32::MAX;
        let sizes = DescriptorSizes {
            alignment: 1,
            storage_buffer: 32,
            uniform_buffer: 32,
            sampled_image: 16,
            storage_image: 16,
            combined_image_sampler: 32,
            sampler: 16,
            max_bindings: 8,
            max_resource_range: 1 << 20,
            max_sampler_range: 1 << 20,
        };
        assert_eq!(slot_budget(&limits, sizes, 4, 0, 0, 0).unwrap(), 4);
        assert_eq!(
            slot_budget(&limits, sizes, 64, 0, 0, 0).unwrap(),
            8,
            "samplers cap it"
        );
        limits.max_per_stage_descriptor_samplers = 0;
        assert!(slot_budget(&limits, sizes, 4, 0, 0, 0).is_err());
        limits.max_per_stage_descriptor_samplers = 16;
        assert_eq!(
            slot_budget(&limits, sizes, 64, 0, 0, 0).unwrap(),
            12,
            "storage images cap it"
        );
        limits.max_per_stage_descriptor_storage_images = 0;
        assert!(slot_budget(&limits, sizes, 4, 0, 0, 0).is_err());
        limits.max_per_stage_descriptor_samplers = 8;
        limits.max_per_stage_descriptor_storage_images = 12;
        let tight = DescriptorSizes {
            max_resource_range: 16 * 3,
            ..sizes
        };
        assert_eq!(slot_budget(&limits, tight, 4, 0, 0, 0).unwrap(), 3);
        let no_images = DescriptorSizes {
            max_resource_range: 15,
            ..sizes
        };
        assert!(slot_budget(&limits, no_images, 1, 0, 0, 0).is_err());

        // The binding offsets are measured from the bound base, so they shrink
        // the room an array has: (80 - 32) / 16 = 3 image slots,
        // (100 - 52) / 16 = 3 sampler slots, and (80 - 48) / 16 = 2 storage
        // image slots.
        let bounded = DescriptorSizes {
            sampled_image: 16,
            storage_image: 16,
            sampler: 16,
            max_resource_range: 80,
            max_sampler_range: 100,
            ..sizes
        };
        assert_eq!(slot_budget(&limits, bounded, 8, 0, 0, 0).unwrap(), 5);
        // Three slots fit when storage images start at 32: 32 + 3*16 == 80.
        assert_eq!(slot_budget(&limits, bounded, 8, 0, 52, 32).unwrap(), 3);
        // Storage images starting at 48 leave room for only 2 slots.
        assert_eq!(slot_budget(&limits, bounded, 8, 0, 52, 48).unwrap(), 2);
        let one_past = DescriptorSizes {
            max_resource_range: 79,
            max_sampler_range: 99,
            ..bounded
        };
        assert_eq!(slot_budget(&limits, one_past, 8, 32, 52, 0).unwrap(), 2);
        // A binding offset at or past the range leaves no slot.
        assert!(slot_budget(&limits, bounded, 8, 80, 0, 0).is_err());
        assert!(slot_budget(&limits, bounded, 8, 0, 100, 0).is_err());
        assert!(slot_budget(&limits, bounded, 8, 0, 0, 80).is_err());
        // A trial whose offset exhausts a range fits nothing, but the same
        // layout built with fewer slots can still fit (the offsets move with
        // the count); `layout` retries with half the trial.
        let sampler_bound = DescriptorSizes {
            sampler: 16,
            max_sampler_range: 64,
            ..sizes
        };
        assert_eq!(fitting_slots(&limits, sampler_bound, 4, 0, 64, 0), 0);
        assert_eq!(fitting_slots(&limits, sampler_bound, 4, 0, 32, 0), 2);
        let storage_bound = DescriptorSizes {
            storage_image: 16,
            max_resource_range: 64,
            ..sizes
        };
        assert_eq!(fitting_slots(&limits, storage_bound, 4, 0, 0, 64), 0);
        assert_eq!(fitting_slots(&limits, storage_bound, 4, 0, 0, 32), 2);
    }

    fn bindless_limits() -> (vk::PhysicalDeviceLimits, DescriptorSizes) {
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.max_per_stage_descriptor_sampled_images = 1 << 20;
        limits.max_per_stage_descriptor_samplers = 1 << 20;
        limits.max_per_stage_descriptor_storage_images = 1 << 20;
        limits.max_sampler_allocation_count = 1 << 20;
        let sizes = DescriptorSizes {
            alignment: 1,
            storage_buffer: 16,
            uniform_buffer: 16,
            sampled_image: 32,
            storage_image: 32,
            combined_image_sampler: 64,
            sampler: 16,
            max_bindings: 8,
            max_resource_range: 1 << 30,
            max_sampler_range: 1 << 30,
        };
        (limits, sizes)
    }

    /// (RFC 0013 section 8.3) Each array has its own budget: a limit on one
    /// array lowers that array alone, and the sampler array is also held to
    /// `maxSamplerAllocationCount`, because every slot is a live `VkSampler`.
    #[test]
    fn each_array_is_lowered_by_its_own_limits() {
        let (mut limits, sizes) = bindless_limits();
        let none = BindingOffsets::default();
        assert_eq!(
            fit_counts(&limits, sizes, SlotCounts::BINDLESS, none),
            SlotCounts::BINDLESS
        );
        limits.max_per_stage_descriptor_sampled_images = 5_000;
        limits.max_sampler_allocation_count = 2_000;
        let fit = fit_counts(&limits, sizes, SlotCounts::BINDLESS, none);
        assert_eq!(
            fit,
            SlotCounts {
                images: 5_000,
                samplers: 2_000,
                storage_images: SlotCounts::BINDLESS.storage_images,
            }
        );
        // Only the arrays that fell short are named, by their refusal.
        assert_eq!(
            fit.shortfalls(SlotCounts::BINDLESS),
            ["image slots exhausted", "sampler slots exhausted"]
        );
        assert!(SlotCounts::BINDLESS
            .shortfalls(SlotCounts::BINDLESS)
            .is_empty());
        assert_eq!(fit.least(), 2_000);
        // A range holds `(range - offset) / size` descriptors of its array,
        // and the resource range is shared by images and storage images but
        // measured from each binding's own offset.
        let ranged = DescriptorSizes {
            max_resource_range: 32 * 1_000,
            max_sampler_range: 16 * 100,
            ..sizes
        };
        let fit = fit_counts(
            &bindless_limits().0,
            ranged,
            SlotCounts::BINDLESS,
            BindingOffsets {
                images: 32 * 200,
                samplers: 16 * 40,
                storage_images: 0,
            },
        );
        assert_eq!(
            fit,
            SlotCounts {
                images: 800,
                samplers: 60,
                storage_images: 1_000
            }
        );
    }

    /// A model of the driver's layout: the three bindings follow one another
    /// in binding order, so the sampler binding starts after the whole image
    /// array and the storage-image binding after the sampler array.
    fn modelled_offsets(sizes: DescriptorSizes, counts: SlotCounts) -> BindingOffsets {
        let samplers = u64::from(counts.images) * sizes.sampled_image;
        BindingOffsets {
            images: 0,
            samplers,
            storage_images: samplers + u64::from(counts.samplers) * sizes.sampler,
        }
    }

    /// (RFC 0013 section 8.3) A trial that does not fit its own offsets is
    /// rebuilt smaller until it does, and the result is exactly what its
    /// layout holds: the counts only shrink, a count the offsets left no room
    /// for halves, and a device that holds the whole proposal gets it.
    #[test]
    fn a_layout_settles_on_counts_that_fit_their_own_offsets() {
        let (limits, sizes) = bindless_limits();
        let counts = |wanted: SlotCounts, sizes: DescriptorSizes| {
            let mut trials = Vec::new();
            let settled = settle(
                &limits,
                sizes,
                wanted,
                |counts| {
                    trials.push(counts);
                    Ok(((), modelled_offsets(sizes, counts)))
                },
                |()| {},
            );
            (settled.map(|(counts, ())| counts), trials)
        };

        // Room for everything: one trial, the whole proposal.
        let (settled, trials) = counts(SlotCounts::BINDLESS, sizes);
        assert_eq!(settled.unwrap(), SlotCounts::BINDLESS);
        assert_eq!(trials, [SlotCounts::BINDLESS]);

        // The sampler range ends 2,000 samplers into the layout, and the
        // image array alone is 16,384 * 32 bytes: the first trial's sampler
        // binding starts past the range, so images shrink until it fits.
        let tight = DescriptorSizes {
            max_sampler_range: 16 * 2_000 + 32 * 1_000,
            ..sizes
        };
        let (settled, trials) = counts(SlotCounts::BINDLESS, tight);
        let settled = settled.unwrap();
        // Whatever it settled on fits its own offsets exactly ...
        assert_eq!(
            fit_counts(&limits, tight, settled, modelled_offsets(tight, settled)),
            settled
        );
        // ... never exceeds the request, and every trial is no larger than
        // the one before.
        assert!(trials.iter().all(|trial| {
            trial.images <= SlotCounts::BINDLESS.images
                && trial.samplers <= SlotCounts::BINDLESS.samplers
                && trial.storage_images <= SlotCounts::BINDLESS.storage_images
        }));
        assert!(trials.windows(2).all(|pair| {
            pair[1].images <= pair[0].images
                && pair[1].samplers <= pair[0].samplers
                && pair[1].storage_images <= pair[0].storage_images
                && pair[1] != pair[0]
        }));
        assert!(settled.samplers >= 1 && settled.images >= 1 && settled.storage_images >= 1);
        // The image array is what pushed the sampler binding out of its
        // range, so the images are what shrank, and the last trial is the
        // layout that was kept.
        assert!(settled.images < SlotCounts::BINDLESS.images, "{settled:?}");
        assert_eq!(trials.last(), Some(&settled));

        // `max_per_stage_resources` caps `images + storage_images` proportionally.
        let mut capped = limits;
        capped.max_per_stage_resources = 65_536;
        let fit = fit_counts(
            &capped,
            sizes,
            SlotCounts::BINDLESS,
            BindingOffsets::default(),
        );
        assert!(fit.images + fit.storage_images <= 65_536, "{fit:?}");
        assert!(fit.images >= 1 && fit.storage_images >= 1, "{fit:?}");

        // A device that cannot hold one slot of an array is refused.
        let mut no_samplers = limits;
        no_samplers.max_per_stage_descriptor_samplers = 0;
        let refused = settle(
            &no_samplers,
            sizes,
            SlotCounts::BINDLESS,
            |counts| Ok(((), modelled_offsets(sizes, counts))),
            |()| {},
        );
        assert!(refused.is_err());
    }

    /// The RFC 0005 section 8 S#: nearest, clamp-to-edge, one mip, word 0
    /// overwritten by the slot.
    #[test]
    fn the_rfc_example_s_sharp_round_trips() {
        let descriptor = TranslatedSamplerDescriptor::nearest_clamp(1).unwrap();
        assert_eq!(
            descriptor.original_words(),
            [SAMP_WORD0_CLAMP_LAST, 0, 0, 0]
        );
        assert_eq!(descriptor.words(), [1, 0, 0, 0]);
        assert_eq!(descriptor.slot(), 1);
        let state = descriptor.state();
        assert_eq!(state.mag_filter, vk::Filter::NEAREST);
        assert_eq!(state.min_filter, vk::Filter::NEAREST);
        assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!(state.address_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(state.address_v, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(state.address_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(state.border_color, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        assert_eq!((state.min_lod, state.max_lod), (0.0, 0.0));
        let info = descriptor.create_info();
        assert_eq!(info.mag_filter, vk::Filter::NEAREST);
        assert_eq!(info.min_filter, vk::Filter::NEAREST);
        assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!(info.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.address_mode_v, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.border_color, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        assert_eq!(info.anisotropy_enable, vk::FALSE);
        assert_eq!(info.compare_enable, vk::FALSE);
        assert_eq!(info.unnormalized_coordinates, vk::FALSE);
        assert_eq!((info.min_lod, info.max_lod), (0.0, 0.0));
        // The decode is device-free and sees the same state.
        assert_eq!(
            TranslatedSamplerDescriptor::decode(descriptor.original_words()).unwrap(),
            state
        );
    }

    #[test]
    fn every_supported_sampler_field_maps_to_the_vk_sampler() {
        // Repeat U, mirrored V, clamp-to-border W; bilinear mag/min, linear
        // mip; opaque white border.
        let words = [
            (0 << 0) | (1 << 3) | (6 << 6),
            0,
            (1 << 20) | (1 << 22) | (2 << 26),
            2 << 30,
        ];
        let state = TranslatedSamplerDescriptor::decode(words).unwrap();
        assert_eq!(state.address_u, vk::SamplerAddressMode::REPEAT);
        assert_eq!(state.address_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
        assert_eq!(state.address_w, vk::SamplerAddressMode::CLAMP_TO_BORDER);
        assert_eq!(state.mag_filter, vk::Filter::LINEAR);
        assert_eq!(state.min_filter, vk::Filter::LINEAR);
        assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
        assert_eq!(state.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        // Mip filter 0 (none) and 1 (point) are both nearest for one mip.
        for mip in [0, 1] {
            let state =
                TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, mip << 26, 0])
                    .unwrap();
            assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        }
        // MIN_LOD/MAX_LOD and LOD_BIAS are U4.8/S6.8 fixed point.
        let state =
            TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0x456_123, 0x3FF2, 0])
                .unwrap();
        assert_eq!(state.min_lod, 0x123 as f32 / 256.0);
        assert_eq!(state.max_lod, 0x456 as f32 / 256.0);
        assert_eq!(state.mip_lod_bias, -14.0 / 256.0);
        for (border, want) in [
            (0, vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            (1, vk::BorderColor::FLOAT_OPAQUE_BLACK),
            (2, vk::BorderColor::FLOAT_OPAQUE_WHITE),
        ] {
            let state =
                TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, 0, border << 30])
                    .unwrap();
            assert_eq!(state.border_color, want, "border {border}");
        }
        // The bilinear demo descriptor carries linear mag/min.
        let bilinear = TranslatedSamplerDescriptor::bilinear_clamp(2).unwrap();
        assert_eq!(bilinear.words(), [2, 0, (1 << 20) | (1 << 22), 0]);
        assert_eq!(bilinear.state().mag_filter, vk::Filter::LINEAR);
        assert_eq!(bilinear.state().min_filter, vk::Filter::LINEAR);
    }

    /// (RFC 0012 SX1) `XY_MAG_FILTER` and `XY_MIN_FILTER` are separate fields
    /// and reach the `VkSampler` separately.
    #[test]
    fn separate_min_and_mag_filters_reach_the_vk_sampler() {
        for (mag, min) in [(0u32, 1u32), (1, 0)] {
            let words = [SAMP_WORD0_CLAMP_LAST, 0, (mag << 20) | (min << 22), 0];
            let descriptor = TranslatedSamplerDescriptor::new(3, words).unwrap();
            let filter = |bits| {
                if bits == 0 {
                    vk::Filter::NEAREST
                } else {
                    vk::Filter::LINEAR
                }
            };
            let state = descriptor.state();
            assert_eq!(
                (state.mag_filter, state.min_filter),
                (filter(mag), filter(min))
            );
            let info = descriptor.create_info();
            assert_eq!(
                (info.mag_filter, info.min_filter),
                (filter(mag), filter(min))
            );
        }
    }

    /// (RFC 0012 SX2) `FILTER_MODE` [30:29] (Table 46) maps 0 to the weighted
    /// average, 1 to `MIN` and 2 to `MAX`, independently of every other field;
    /// 3 is reserved.
    #[test]
    fn filter_mode_maps_to_the_reduction_mode() {
        for (mode, want) in [
            (0u32, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
            (1, vk::SamplerReductionMode::MIN),
            (2, vk::SamplerReductionMode::MAX),
        ] {
            for extra in [0u32, (1 << 20) | (1 << 22)] {
                let words = [SAMP_WORD0_CLAMP_LAST | (mode << 29), 0, extra, 0];
                let state = TranslatedSamplerDescriptor::decode(words).unwrap();
                assert_eq!(state.reduction_mode, want, "FILTER_MODE {mode}");
                // Nothing else in the state moves with the mode.
                let plain =
                    TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, extra, 0])
                        .unwrap();
                assert_eq!(
                    SamplerState {
                        reduction_mode: plain.reduction_mode,
                        ..state
                    },
                    plain
                );
                // The translated words keep the title's mode; only word 0's
                // slot is replaced by the sampler array's.
                let descriptor = TranslatedSamplerDescriptor::new(3, words).unwrap();
                assert_eq!(descriptor.state(), state);
                assert_eq!(descriptor.original_words(), words);
            }
        }
    }

    /// Every field S5e2 cannot express exactly is refused by name.
    #[test]
    fn unsupported_s_sharps_are_refused_by_name() {
        let base = TranslatedSamplerDescriptor::nearest_clamp(1)
            .unwrap()
            .original_words();
        let with = |index: usize, value: u32| {
            let mut changed = base;
            changed[index] = value;
            TranslatedSamplerDescriptor::decode(changed)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(with(0, base[0] | (1 << 9)), "sampler anisotropy");
        assert_eq!(with(0, base[0] | (7 << 9)), "sampler anisotropy");
        assert_eq!(with(0, base[0] | (1 << 12)), "sampler compare");
        assert_eq!(with(0, base[0] | (7 << 12)), "sampler compare");
        assert_eq!(
            with(0, base[0] | (1 << 15)),
            "unnormalized sampler coordinates"
        );
        assert_eq!(with(0, base[0] | (1 << 16)), "sampler tuning field");
        assert_eq!(with(0, base[0] | (1 << 28)), "sampler tuning field");
        assert_eq!(with(0, base[0] | (1 << 31)), "sampler compatibility mode");
        // `FILTER_MODE` 3 is reserved; 1 and 2 are the min and max reductions.
        assert_eq!(
            with(0, base[0] | (3 << 29)),
            "sampler min/max filter",
            "filter mode 3"
        );
        // The four supported address modes reach the `VkSampler` and the
        // shader's coordinate is wrapped before the texel is selected.
        for (mode, want) in [
            (0, vk::SamplerAddressMode::REPEAT),
            (1, vk::SamplerAddressMode::MIRRORED_REPEAT),
            (2, vk::SamplerAddressMode::CLAMP_TO_EDGE),
            (6, vk::SamplerAddressMode::CLAMP_TO_BORDER),
        ] {
            let descriptor =
                TranslatedSamplerDescriptor::new(1, [mode | (mode << 3) | (mode << 6), 0, 0, 0])
                    .unwrap();
            assert_eq!(descriptor.create_info().address_mode_u, want);
            assert_eq!(descriptor.create_info().address_mode_v, want);
            assert_eq!(descriptor.create_info().address_mode_w, want);
        }
        // Address modes: 3 is mirror-once, 4/5 half-border, 7 mirror-border.
        for (mode, name) in [
            (3, "sampler mirror-once address mode"),
            (4, "sampler half-border address mode"),
            (5, "sampler half-border address mode"),
            (7, "sampler mirror-border address mode"),
        ] {
            for shift in [0, 3, 6] {
                let changed = (base[0] & !(7 << shift)) | (mode << shift);
                assert_eq!(with(0, changed), name, "mode {mode} shift {shift}");
            }
        }
        // One mip: the clamp and bias map, but an inverted clamp is not a
        // legal `VkSamplerCreateInfo`. `LOD_BIAS_SEC` is not mapped.
        assert_eq!(with(1, (1 << 12) | 2), "inverted sampler LOD clamp");
        assert_eq!(with(2, 1 << 14), "sampler LOD bias");
        // Point and bilinear are the only filters.
        assert_eq!(with(2, 2 << 20), "sampler filter");
        assert_eq!(with(2, 3 << 22), "sampler filter");
        assert_eq!(with(2, 3 << 26), "sampler mip filter");
        // Table border colours and the reserved word 3 bits.
        assert_eq!(with(3, 3 << 30), "sampler border color table");
        assert_eq!(with(3, 1 << 12), "sampler tuning field");
        // Slot 0 is the null sentinel, not a translated sampler.
        assert_eq!(
            TranslatedSamplerDescriptor::nearest_clamp(NULL_SLOT)
                .unwrap_err()
                .to_string(),
            "slot 0 is the null sampler sentinel, not a translated sampler"
        );
        assert_eq!(
            TranslatedSamplerDescriptor::translated_slot([NULL_SLOT, 0, 0, 0])
                .unwrap_err()
                .to_string(),
            "null sampler descriptor"
        );
    }

    /// A copy of the translated 16 bytes names the same sampler slot: the slot
    /// lives in word 0, so a table copy still points at the runtime's sampler.
    #[test]
    fn a_copied_sampler_descriptor_keeps_its_slot() {
        let descriptor = TranslatedSamplerDescriptor::bilinear_clamp(2).unwrap();
        let copy = descriptor.words();
        assert_eq!(
            TranslatedSamplerDescriptor::translated_slot(copy).unwrap(),
            descriptor.slot()
        );
        assert_eq!(copy[1..], descriptor.original_words()[1..]);
    }

    /// (#12) The legacy S# path consults the effective
    /// `maxSamplerLodBias`: a portability device without `samplerMipLodBias`
    /// accepts only zero even when the raw device limit is non-zero.
    #[test]
    fn legacy_sampler_lod_bias_follows_the_portability_subset() {
        let restricted = PortabilitySubset {
            extension: true,
            ..PortabilitySubset::default()
        };
        assert!(check_sampler_lod_bias(0.0, 16.0, &restricted).is_ok());
        let error = check_sampler_lod_bias(1.0 / 256.0, 16.0, &restricted)
            .unwrap_err()
            .to_string();
        assert!(error.contains("sampler lod bias"), "{error}");
        assert!(error.contains("effective maxSamplerLodBias 0"), "{error}");

        let allowed = PortabilitySubset {
            sampler_mip_lod_bias: true,
            ..restricted
        };
        assert!(check_sampler_lod_bias(1.0 / 256.0, 16.0, &allowed).is_ok());
        assert!(check_sampler_lod_bias(17.0, 16.0, &allowed).is_err());

        // No extension means the raw device limit alone; extension=false
        // ignores a raw false bit.
        let plain = PortabilitySubset::default();
        assert!(check_sampler_lod_bias(16.0, 16.0, &plain).is_ok());
        assert!(check_sampler_lod_bias(17.0, 16.0, &plain).is_err());
    }

    fn moltenvk_caps() -> TextureBindingCaps {
        TextureBindingCaps {
            descriptor_buffer: false,
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            descriptor_binding_partially_bound: true,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_storage_image_write_without_format: true,
            descriptor_binding_sampled_image_update_after_bind: true,
            descriptor_binding_storage_image_update_after_bind: true,
        }
    }

    fn moltenvk_uab() -> UpdateAfterBindLimits {
        UpdateAfterBindLimits {
            max_per_stage_descriptor_samplers: 500_000,
            max_per_stage_descriptor_sampled_images: 1_000_000,
            max_per_stage_descriptor_storage_images: 1_000_000,
            max_per_stage_resources: 500_000,
            max_descriptor_set_samplers: 500_000,
            max_descriptor_set_sampled_images: 1_000_000,
            max_descriptor_set_storage_images: 1_000_000,
            max_descriptors_in_all_pools: 1_073_741_824,
            max_per_set_descriptors: u32::MAX,
        }
    }

    fn moltenvk_limits() -> vk::PhysicalDeviceLimits {
        let mut limits = vk::PhysicalDeviceLimits::default();
        // Non-update-after-bind limits are tiny on MoltenVK; the legacy fit
        // must ignore them.
        limits.max_per_stage_descriptor_samplers = 16;
        limits.max_per_stage_descriptor_sampled_images = 256;
        limits.max_per_stage_descriptor_storage_images = 256;
        limits.max_sampler_allocation_count = 1_048_576;
        limits
    }

    #[test]
    fn descriptor_buffer_is_preferred_when_available() {
        let caps = TextureBindingCaps {
            descriptor_buffer: true,
            ..moltenvk_caps()
        };
        let (path, counts) = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap();
        assert_eq!(path, TextureBindingPath::DescriptorBuffer);
        assert_eq!(counts, SlotCounts::BINDLESS);
    }

    #[test]
    fn moltenvk_without_descriptor_buffer_selects_the_legacy_path() {
        let (path, counts) = select_binding(
            &moltenvk_caps(),
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap();
        assert_eq!(path, TextureBindingPath::LegacyUpdateAfterBind);
        assert_eq!(counts, SlotCounts::BINDLESS);
    }

    #[test]
    fn missing_features_are_named_by_selection() {
        let mut caps = moltenvk_caps();
        caps.descriptor_indexing = false;
        let err = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(err.contains("descriptorIndexing"), "{err}");
        assert!(err.contains("VK_EXT_descriptor_buffer"), "{err}");

        let mut caps = moltenvk_caps();
        caps.descriptor_binding_sampled_image_update_after_bind = false;
        let err = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(
            err.contains("descriptorBindingSampledImageUpdateAfterBind"),
            "{err}"
        );

        let mut caps = moltenvk_caps();
        caps.descriptor_binding_storage_image_update_after_bind = false;
        let err = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(
            err.contains("descriptorBindingStorageImageUpdateAfterBind"),
            "{err}"
        );

        // A descriptor-buffer device missing a common feature names only that
        // feature, not the legacy-only UAB features.
        let caps = TextureBindingCaps {
            descriptor_buffer: true,
            ..moltenvk_caps()
        };
        let mut caps = caps;
        caps.runtime_descriptor_array = false;
        let err = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(err.contains("runtimeDescriptorArray"), "{err}");
        assert!(!err.contains("UpdateAfterBind"), "{err}");
    }

    #[test]
    fn legacy_fit_clamps_each_array_and_refuses_unusable_limits() {
        let mut uab = moltenvk_uab();
        let limits = moltenvk_limits();
        let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
        assert_eq!(fit, SlotCounts::BINDLESS);

        // Non-UAB limits do not clamp the legacy path.
        let fit = fit_counts_legacy(
            &moltenvk_limits(),
            &uab,
            SlotCounts {
                images: 1000,
                samplers: 1000,
                storage_images: 1000,
            },
        );
        assert_eq!(
            fit,
            SlotCounts {
                images: 1000,
                samplers: 1000,
                storage_images: 1000
            }
        );

        uab.max_per_stage_descriptor_sampled_images = 100;
        uab.max_descriptor_set_sampled_images = 80;
        uab.max_per_stage_descriptor_samplers = 10;
        uab.max_descriptor_set_samplers = 12;
        uab.max_descriptor_set_storage_images = 60;
        let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
        assert_eq!(
            fit,
            SlotCounts {
                images: 80,
                samplers: 10,
                storage_images: 60
            }
        );
        assert_eq!(
            fit.shortfalls(SlotCounts::BINDLESS),
            [
                "image slots exhausted",
                "sampler slots exhausted",
                "storage slots exhausted"
            ]
        );

        // One live sampler per slot: maxSamplerAllocationCount clamps samplers.
        let mut small_sampler = moltenvk_uab();
        small_sampler.max_per_stage_descriptor_samplers = 500_000;
        let mut limits = moltenvk_limits();
        limits.max_sampler_allocation_count = 5;
        let fit = fit_counts_legacy(&limits, &small_sampler, SlotCounts::BINDLESS);
        assert_eq!(fit.samplers, 5);

        // Per-stage resource cap scales sampled + storage images.
        let mut tight_resources = moltenvk_uab();
        tight_resources.max_per_stage_resources = 100;
        let fit = fit_counts_legacy(
            &limits,
            &tight_resources,
            SlotCounts {
                images: 1000,
                samplers: 10,
                storage_images: 1000,
            },
        );
        assert!(fit.images + fit.storage_images <= 100, "{fit:?}");
        assert!(fit.images >= 1 && fit.storage_images >= 1, "{fit:?}");

        // All-pools cap scales all three and never raises a count.
        let mut tight_pool = moltenvk_uab();
        tight_pool.max_descriptors_in_all_pools = 100;
        let fit = fit_counts_legacy(
            &limits,
            &tight_pool,
            SlotCounts {
                images: 1000,
                samplers: 1000,
                storage_images: 1000,
            },
        );
        assert!(
            fit.images + fit.samplers + fit.storage_images <= 100,
            "{fit:?}"
        );
        assert!(fit.images >= 1 && fit.samplers >= 1 && fit.storage_images >= 1);

        // Zero limits or fewer than two slots per array make the path
        // unusable and selection refuses by name.
        let mut no_samplers = moltenvk_uab();
        no_samplers.max_per_stage_descriptor_samplers = 1;
        let fit = fit_counts_legacy(&limits, &no_samplers, SlotCounts::BINDLESS);
        assert_eq!(fit.samplers, 1);
        let err = select_binding(
            &moltenvk_caps(),
            &limits,
            &no_samplers,
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(err.contains("at least two slots per array"), "{err}");
        assert!(
            err.contains("maxPerStageDescriptorUpdateAfterBind"),
            "{err}"
        );

        let mut zero_pool = moltenvk_uab();
        zero_pool.max_descriptors_in_all_pools = 0;
        let fit = fit_counts_legacy(&limits, &zero_pool, SlotCounts::BINDLESS);
        assert_eq!(fit.least(), 0);
        assert!(
            select_binding(&moltenvk_caps(), &limits, &zero_pool, SlotCounts::BINDLESS).is_err()
        );
    }

    #[test]
    fn legacy_fit_respects_max_per_set_descriptors() {
        let limits = moltenvk_limits();
        let mut uab = moltenvk_uab();
        // MoltenVK 1.4.2 reports maxPerSetDescriptors = 1212 while its
        // update-after-bind limits and all-pools budget are huge. The total
        // must be scaled down to 1212, keeping every array usable.
        uab.max_per_set_descriptors = 1212;
        let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
        let total = fit.images + fit.samplers + fit.storage_images;
        assert_eq!(total, 1212, "{fit:?}");
        assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);
        assert!(fit.images <= SlotCounts::BINDLESS.images);
        assert!(fit.samplers <= SlotCounts::BINDLESS.samplers);
        assert!(fit.storage_images <= SlotCounts::BINDLESS.storage_images);
        assert_eq!(
            fit.shortfalls(SlotCounts::BINDLESS),
            [
                "image slots exhausted",
                "sampler slots exhausted",
                "storage slots exhausted"
            ]
        );
        let (path, selected) =
            select_binding(&moltenvk_caps(), &limits, &uab, SlotCounts::BINDLESS).unwrap();
        assert_eq!(path, TextureBindingPath::LegacyUpdateAfterBind);
        assert_eq!(selected, fit);

        // The effective total cap is the smaller of maxPerSetDescriptors and
        // maxUpdateAfterBindDescriptorsInAllPools.
        let mut pool_limited = uab;
        pool_limited.max_descriptors_in_all_pools = 500;
        let fit = fit_counts_legacy(&limits, &pool_limited, SlotCounts::BINDLESS);
        assert_eq!(
            fit.images + fit.samplers + fit.storage_images,
            500,
            "{fit:?}"
        );
        assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);

        let mut set_limited = moltenvk_uab();
        set_limited.max_per_set_descriptors = 500;
        let fit = fit_counts_legacy(&limits, &set_limited, SlotCounts::BINDLESS);
        assert_eq!(
            fit.images + fit.samplers + fit.storage_images,
            500,
            "{fit:?}"
        );
        assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);

        // A skewed request still keeps two slots for the tiny array when the
        // cap allows six descriptors.
        let mut skewed = moltenvk_uab();
        skewed.max_per_set_descriptors = 1212;
        let fit = fit_counts_legacy(
            &limits,
            &skewed,
            SlotCounts {
                images: 100_000,
                samplers: 3,
                storage_images: 100_000,
            },
        );
        assert_eq!(fit.samplers, 2, "{fit:?}");
        assert!(fit.images >= 2 && fit.storage_images >= 2, "{fit:?}");
        assert!(
            fit.images + fit.samplers + fit.storage_images <= 1212,
            "{fit:?}"
        );

        // Six descriptors is the smallest total that gives every array a
        // sentinel plus one usable slot; smaller caps refuse by name.
        let mut six = moltenvk_uab();
        six.max_per_set_descriptors = 6;
        let fit = fit_counts_legacy(&limits, &six, SlotCounts::BINDLESS);
        assert_eq!(
            fit,
            SlotCounts {
                images: 2,
                samplers: 2,
                storage_images: 2
            }
        );
        assert!(select_binding(&moltenvk_caps(), &limits, &six, SlotCounts::BINDLESS).is_ok());

        let mut five = moltenvk_uab();
        five.max_per_set_descriptors = 5;
        let fit = fit_counts_legacy(&limits, &five, SlotCounts::BINDLESS);
        assert!(
            fit.images + fit.samplers + fit.storage_images <= 5,
            "{fit:?}"
        );
        let err =
            select_binding(&moltenvk_caps(), &limits, &five, SlotCounts::BINDLESS).unwrap_err();
        assert!(err.contains("at least two slots per array"), "{err}");
        assert!(err.contains("maxPerSetDescriptors=5"), "{err}");

        let mut two = moltenvk_uab();
        two.max_per_set_descriptors = 2;
        let fit = fit_counts_legacy(&limits, &two, SlotCounts::BINDLESS);
        assert_eq!(fit.least(), 0);
        assert!(select_binding(&moltenvk_caps(), &limits, &two, SlotCounts::BINDLESS).is_err());

        let mut zero = moltenvk_uab();
        zero.max_per_set_descriptors = 0;
        let fit = fit_counts_legacy(&limits, &zero, SlotCounts::BINDLESS);
        assert_eq!(fit.least(), 0);
        assert!(select_binding(&moltenvk_caps(), &limits, &zero, SlotCounts::BINDLESS).is_err());
    }

    #[test]
    fn default_features_offer_no_fixed_set_backend() {
        let caps = TextureBindingCaps::from_features(&crate::context::Features::default());
        let err = select_binding(
            &caps,
            &moltenvk_limits(),
            &moltenvk_uab(),
            SlotCounts::BINDLESS,
        )
        .unwrap_err();
        assert!(err.contains("descriptorIndexing"), "{err}");
        assert!(err.contains("runtimeDescriptorArray"), "{err}");
        assert!(
            err.contains("descriptorBindingSampledImageUpdateAfterBind"),
            "{err}"
        );
        assert!(
            err.contains("descriptorBindingStorageImageUpdateAfterBind"),
            "{err}"
        );
        assert!(err.contains("VK_EXT_descriptor_buffer"), "{err}");
    }

    #[test]
    fn legacy_bindings_are_partially_bound_and_update_after_bind() {
        let counts = SlotCounts {
            images: 8,
            samplers: 3,
            storage_images: 5,
        };
        let bindings = legacy_bindings(STAGES, counts);
        assert_eq!(bindings[0].binding, TextureReflection::IMAGE_BINDING);
        assert_eq!(bindings[0].kind, BindingKind::SampledImage);
        assert_eq!(bindings[0].count, 8);
        assert_eq!(bindings[1].binding, TextureReflection::SAMPLER_BINDING);
        assert_eq!(bindings[1].kind, BindingKind::Sampler);
        assert_eq!(bindings[1].count, 3);
        assert_eq!(
            bindings[2].binding,
            TextureReflection::STORAGE_IMAGE_BINDING
        );
        assert_eq!(bindings[2].kind, BindingKind::StorageImage);
        assert_eq!(bindings[2].count, 5);
        for binding in bindings {
            assert_eq!(binding.stages, STAGES);
            assert!(binding.partially_bound);
            assert!(binding.update_after_bind);
        }
    }
}
