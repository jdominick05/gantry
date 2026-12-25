use anyhow::{anyhow, ensure, Result};
use ash::vk;

use crate::context::{Context, PortabilitySubset};

use super::image::NULL_SLOT;

/// `SQ_IMG_SAMP_WORD0` for clamp-to-edge on X, Y and Z with no anisotropy,
/// no compare and blend-only filtering: `CLAMP_X`/`CLAMP_Y`/`CLAMP_Z` are 2
/// (`SQ_TEX_CLAMP_LAST`) and every other field is 0.
pub(super) const SAMP_WORD0_CLAMP_LAST: u32 = 2 | (2 << 3) | (2 << 6);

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
pub(super) fn check_sampler_lod_bias(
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
