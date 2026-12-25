use anyhow::{anyhow, ensure, Result};
use ash::vk;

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
pub(super) const WORD3_2D_LINEAR: u32 = 0x9000_0FAC;

/// `RESOURCE_LEVEL` bit of word 2, which GFX10 requires to be 1.
pub(super) const WORD2_RESOURCE_LEVEL: u32 = 1 << 31;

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
