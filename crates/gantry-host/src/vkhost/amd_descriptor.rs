//! AMD GFX10+ hardware image resource descriptor (`SQ_IMG_RSRC`) address
//! decoder for post-loss fault attribution.
//!
//! # Public specification
//!
//! Layout follows the publicly documented 256-bit (8-dword, 32-byte) Image
//! Resource Descriptor (`SQ_IMG_RSRC_WORD0`..`SQ_IMG_RSRC_WORD7`) in:
//! - *AMD RDNA 2 Instruction Set Architecture Reference Guide* (also *AMD
//!   RDNA 1.0* and *AMD RDNA 3 Instruction Set Architecture Reference Guides*),
//!   Image Resource Constant (`T#`) bitfield definitions:
//!   - `WORD0[31:0]`: `BASE_ADDRESS` = `base_address[39:8]` (256-byte aligned).
//!   - `WORD1[7:0]`: `BASE_ADDRESS_HI` = `base_address[47:40]`.
//!   - `WORD3[15:12]`: `BASE_LEVEL` (4-bit first mip level).
//!   - `WORD4[25:13]`: `BASE_ARRAY` (13-bit first array slice).
//!   - `WORD6[2]`: `COMPRESSION_EN` (DCC/HTILE compression enabled).
//!   - `WORD6[31:24]` and `WORD7[31:0]`: `META_DATA_ADDRESS_LO` /
//!     `META_DATA_ADDRESS_HI` (compression metadata surface address).
//!
//! Decoding is performed **only** for PCI vendor ID `0x1002` (AMD). Every
//! other vendor returns an explicit unavailability reason without guessing.

use gantry_host_api::loss::ImageStartCaveat;

/// PCI vendor ID for AMD.
pub(crate) const AMD_VENDOR_ID: u32 = 0x1002;

/// Minimum byte length of a hardware GFX10+ image resource descriptor (8 dwords).
pub(crate) const IMAGE_DESCRIPTOR_MIN_BYTES: usize = 32;

const WORD1_BASE_ADDRESS_HI_MASK: u32 = 0xFF;
const WORD3_BASE_LEVEL_SHIFT: u32 = 12;
const WORD3_BASE_LEVEL_MASK: u32 = 0xF;
const WORD4_BASE_ARRAY_SHIFT: u32 = 13;
const WORD4_BASE_ARRAY_MASK: u32 = 0x1FFF;
const WORD6_COMPRESSION_EN_BIT: u32 = 1 << 2;
const WORD6_META_ADDR_LO_SHIFT: u32 = 24;

/// Context of the Vulkan image view from which descriptor bytes were captured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewContext {
    pub(crate) base_mip: u32,
    pub(crate) base_layer: u32,
    /// `true` when the view targets only the stencil plane of a combined
    /// depth/stencil image.
    pub(crate) stencil_plane_of_combined: bool,
}

/// Decoded base address and exactness flags from one AMD image descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedImageDescriptor {
    pub(crate) address: u64,
    pub(crate) exact_start: bool,
    pub(crate) caveats: Vec<ImageStartCaveat>,
}

/// Return `Ok(())` when `vendor_id` is AMD (`0x1002`), otherwise an explicit
/// unavailability reason.
pub(crate) fn check_vendor(vendor_id: u32) -> Result<(), String> {
    if vendor_id == AMD_VENDOR_ID {
        Ok(())
    } else {
        Err(format!(
            "unsupported vendor {vendor_id:#06x} (only AMD {AMD_VENDOR_ID:#06x} is decoded)"
        ))
    }
}

/// Decode the GPU virtual base address from raw `VK_EXT_descriptor_buffer`
/// image descriptor bytes on AMD GFX10+ (`vendor_id == 0x1002`).
///
/// Never guesses on any other vendor, short buffer, or zero base address.
pub(crate) fn decode_image_descriptor(
    vendor_id: u32,
    bytes: &[u8],
    view: ViewContext,
) -> Result<DecodedImageDescriptor, String> {
    check_vendor(vendor_id)?;
    if bytes.len() < IMAGE_DESCRIPTOR_MIN_BYTES {
        return Err(format!(
            "image descriptor is {} bytes (need at least {IMAGE_DESCRIPTOR_MIN_BYTES})",
            bytes.len()
        ));
    }

    let word = |index: usize| -> u32 {
        let start = index * 4;
        u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])
    };

    let w0 = word(0);
    let w1 = word(1);
    let w3 = word(3);
    let w4 = word(4);
    let w6 = word(6);
    let w7 = word(7);

    let base_256 = (u64::from(w1 & WORD1_BASE_ADDRESS_HI_MASK) << 32) | u64::from(w0);
    let address = base_256 << 8;
    if address == 0 {
        return Err("descriptor base address is zero".to_owned());
    }

    let mut caveats = Vec::new();
    if view.base_mip != 0 {
        caveats.push(ImageStartCaveat::NonZeroBaseMip);
    }
    if view.base_layer != 0 {
        caveats.push(ImageStartCaveat::NonZeroBaseLayer);
    }
    if view.stencil_plane_of_combined {
        caveats.push(ImageStartCaveat::StencilPlaneOffset);
    }
    let desc_base_level = (w3 >> WORD3_BASE_LEVEL_SHIFT) & WORD3_BASE_LEVEL_MASK;
    let desc_base_array = (w4 >> WORD4_BASE_ARRAY_SHIFT) & WORD4_BASE_ARRAY_MASK;
    if desc_base_level != 0 || desc_base_array != 0 {
        caveats.push(ImageStartCaveat::DescriptorBaseOffset);
    }
    let compressed = (w6 & WORD6_COMPRESSION_EN_BIT) != 0;
    let has_meta_addr = (w6 >> WORD6_META_ADDR_LO_SHIFT) != 0 || w7 != 0;
    if compressed || has_meta_addr {
        caveats.push(ImageStartCaveat::CompressedOrMetadata);
    }

    Ok(DecodedImageDescriptor {
        address,
        exact_start: caveats.is_empty(),
        caveats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_words(words: [u32; 8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn descriptor_with_address(addr: u64) -> [u32; 8] {
        assert_eq!(addr & 0xFF, 0, "AMD image base addresses are 256B aligned");
        let shifted = addr >> 8;
        let w0 = shifted as u32;
        let w1 = ((shifted >> 32) as u32) & 0xFF;
        // Set typical non-address bits in word 1/2/3/5 to ensure they do not
        // corrupt address extraction or falsely mark the start inexact.
        let w1 = w1 | (0x38 << 20) | (3 << 30);
        let w2 = (1 << 31) | (255 << 14) | 63;
        let w3 = (9 << 28) | (0x15 << 20) | 0x0FAC;
        let w5 = 1 << 25; // PRT_DEFAULT
        [w0, w1, w2, w3, 0, w5, 0, 0]
    }

    #[test]
    fn decodes_48bit_amd_gfx10_base_address_exact() {
        let addr = 0x0000_AB12_3456_7800;
        let bytes = encode_words(descriptor_with_address(addr));
        let decoded = decode_image_descriptor(AMD_VENDOR_ID, &bytes, ViewContext::default())
            .expect("AMD GFX10 descriptor must decode");
        assert_eq!(decoded.address, addr);
        assert!(decoded.exact_start);
        assert!(decoded.caveats.is_empty());

        // Larger driver descriptors (e.g. 64 bytes with trailing metadata)
        // still decode the leading 32-byte SQ_IMG_RSRC cleanly.
        let mut padded = vec![0xEEu8; 64];
        padded[..32].copy_from_slice(&bytes);
        let decoded64 = decode_image_descriptor(AMD_VENDOR_ID, &padded, ViewContext::default())
            .expect("64-byte AMD descriptor must decode");
        assert_eq!(decoded64.address, addr);
        assert!(decoded64.exact_start);
    }

    #[test]
    fn refuses_all_non_amd_vendors_without_guessing() {
        let bytes = encode_words(descriptor_with_address(0x0000_0001_0000_0000));
        for vendor in [0x0000, 0x10DE, 0x8086, 0x106B, 0x10005, 0x13B5] {
            let err = decode_image_descriptor(vendor, &bytes, ViewContext::default())
                .expect_err("non-AMD vendor must be refused");
            assert!(err.contains("unsupported vendor"), "{vendor:#x}: {err}");
        }
    }

    #[test]
    fn refuses_short_descriptors_and_zero_address() {
        let short = [0u8; 28];
        let err = decode_image_descriptor(AMD_VENDOR_ID, &short, ViewContext::default())
            .expect_err("short buffer must fail");
        assert!(err.contains("28 bytes"), "{err}");

        let zero = encode_words([0, 0x38 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let err = decode_image_descriptor(AMD_VENDOR_ID, &zero, ViewContext::default())
            .expect_err("zero base address must fail");
        assert!(err.contains("zero"), "{err}");
    }

    #[test]
    fn marks_inexact_for_nonzero_mip_layer_stencil_compression_and_desc_offsets() {
        let addr = 0x0000_0040_1234_5600;
        let base_words = descriptor_with_address(addr);

        let mip = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(base_words),
            ViewContext {
                base_mip: 2,
                base_layer: 0,
                stencil_plane_of_combined: false,
            },
        )
        .unwrap();
        assert_eq!(mip.address, addr);
        assert!(!mip.exact_start);
        assert_eq!(mip.caveats, vec![ImageStartCaveat::NonZeroBaseMip]);

        let layer = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(base_words),
            ViewContext {
                base_mip: 0,
                base_layer: 3,
                stencil_plane_of_combined: false,
            },
        )
        .unwrap();
        assert!(!layer.exact_start);
        assert_eq!(layer.caveats, vec![ImageStartCaveat::NonZeroBaseLayer]);

        let stencil = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(base_words),
            ViewContext {
                base_mip: 0,
                base_layer: 0,
                stencil_plane_of_combined: true,
            },
        )
        .unwrap();
        assert!(!stencil.exact_start);
        assert_eq!(stencil.caveats, vec![ImageStartCaveat::StencilPlaneOffset]);

        // Descriptor COMPRESSION_EN bit set in word 6.
        let mut comp_words = base_words;
        comp_words[6] |= WORD6_COMPRESSION_EN_BIT;
        let comp = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(comp_words),
            ViewContext::default(),
        )
        .unwrap();
        assert!(!comp.exact_start);
        assert_eq!(comp.caveats, vec![ImageStartCaveat::CompressedOrMetadata]);

        // Descriptor metadata address present in word 7 without bit 2.
        let mut meta_words = base_words;
        meta_words[7] = 0x0000_0001;
        let meta = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(meta_words),
            ViewContext::default(),
        )
        .unwrap();
        assert!(!meta.exact_start);
        assert_eq!(meta.caveats, vec![ImageStartCaveat::CompressedOrMetadata]);

        // Descriptor BASE_LEVEL / BASE_ARRAY non-zero in word 3 / word 4.
        let mut lvl_words = base_words;
        lvl_words[3] |= 1 << WORD3_BASE_LEVEL_SHIFT;
        let lvl = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(lvl_words),
            ViewContext::default(),
        )
        .unwrap();
        assert!(!lvl.exact_start);
        assert_eq!(lvl.caveats, vec![ImageStartCaveat::DescriptorBaseOffset]);

        let mut arr_words = base_words;
        arr_words[4] |= 2 << WORD4_BASE_ARRAY_SHIFT;
        let arr = decode_image_descriptor(
            AMD_VENDOR_ID,
            &encode_words(arr_words),
            ViewContext::default(),
        )
        .unwrap();
        assert!(!arr.exact_start);
        assert_eq!(arr.caveats, vec![ImageStartCaveat::DescriptorBaseOffset]);
    }
}
