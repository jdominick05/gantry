//! An address range without memory, for descriptors that a shader reads as the wrong kind.
//!
//! The translated T# holds an image slot where the hardware's holds an address. A shader that
//! takes its heap index from data can land on such a record and read a buffer through it; the
//! hardware returns zero for the wrong type, while the slot number, used as an address, lies in
//! the first pages of the device's address space and faults. So the unused high half of the
//! address points into a sparse buffer that never gets memory: with `residencyNonResidentStrict`
//! reads there return zero and writes are dropped.

use ash::vk;

use crate::context::Context;

/// Addresses with one high half.
const HALF: u64 = 1 << 32;
/// The range has to reach this far past an address whose low half is zero: a buffer access adds
/// an offset of 32 bits.
const REACH: u64 = HALF;
/// A size in which such an address lies wherever the range starts.
const WANTED: u64 = HALF + REACH;
/// Most buffers to make: a device may allow only small ones, and they need not lie side by side.
const MOST: usize = 12;

pub(super) struct EmptyRange {
    /// The buffers that make up the range.
    buffers: Vec<vk::Buffer>,
    high: u32,
}

/// The high half of the first address in `[start, start + size)` that has a low half of zero and
/// [`REACH`] bytes behind it, when a V# can hold it.
fn high_half(start: u64, size: u64) -> Option<u32> {
    let base = start.checked_next_multiple_of(HALF)?;
    let fits = base.checked_add(REACH)? <= start.checked_add(size)?;
    let high = u32::try_from(base >> 32).ok()?;
    (fits && (1..=0x7FFF).contains(&high)).then_some(high)
}

/// The first fitting high half in `pieces` of `(start, size)`, taking pieces that touch as one.
fn high_half_of(pieces: &[(u64, u64)]) -> Option<u32> {
    let mut sorted = pieces.to_vec();
    sorted.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (start, size) in sorted {
        match joined.last_mut() {
            Some(last) if last.0.checked_add(last.1) == Some(start) => last.1 += size,
            _ => joined.push((start, size)),
        }
    }
    joined
        .into_iter()
        .find_map(|(start, size)| high_half(start, size))
}

impl EmptyRange {
    /// `None` where the device has no such buffers or none that lies right.
    pub(super) fn new(context: &Context, max_buffer: u64) -> Option<Self> {
        let features = &context.features;
        if !features.sparse_buffers || !features.residency_non_resident_strict {
            return None;
        }
        let device = &context.device;
        let size = WANTED.min(max_buffer) & !((64 << 10) - 1);
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            );
        let mut buffers = Vec::new();
        let mut pieces = Vec::new();
        while buffers.len() < MOST {
            // SAFETY: the device enables sparse binding and residency for buffers.
            let Ok(buffer) = (unsafe { device.create_buffer(&info, None) }) else {
                break;
            };
            buffers.push(buffer);
            let named = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: a live buffer with the address usage; a sparse one needs no memory for it.
            let start = unsafe { device.get_buffer_device_address(&named) };
            eprintln!("[gantry-host] empty range piece {start:#x} + {size:#x}");
            pieces.push((start, size));
            if let Some(high) = high_half_of(&pieces) {
                return Some(Self { buffers, high });
            }
        }
        for buffer in buffers {
            // SAFETY: created above and never used.
            unsafe { device.destroy_buffer(buffer, None) };
        }
        None
    }

    /// What word 1 of a T# holds in its address bits.
    pub(super) fn high(&self) -> u32 {
        self.high
    }

    /// # Safety
    /// No submission that may read a descriptor is pending.
    pub(super) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller's promise.
        for &buffer in &self.buffers {
            unsafe { device.destroy_buffer(buffer, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{high_half, high_half_of, HALF, REACH, WANTED};

    #[test]
    fn an_address_with_a_zero_low_half_is_found_wherever_the_buffer_starts() {
        assert_eq!(high_half(HALF, REACH), Some(1));
        assert_eq!(high_half(HALF, REACH - 1), None);
        for start in [
            1,
            0x1_0000,
            HALF - 0x1_0000,
            HALF + 0x1_0000,
            7 * HALF + 0x1234_0000,
        ] {
            let high = high_half(start, WANTED).expect("a range");
            let base = u64::from(high) << 32;
            assert!(base >= start && base + REACH <= start + WANTED);
        }
    }

    #[test]
    fn an_address_that_a_descriptor_cannot_hold_or_that_is_null_is_refused() {
        assert_eq!(high_half(0, WANTED), None);
        assert_eq!(high_half(0x8000 << 32, WANTED), None);
        assert_eq!(high_half(u64::MAX - 5, WANTED), None);
    }

    #[test]
    fn pieces_that_touch_count_as_one() {
        const PIECE: u64 = 2 << 30;
        // The third half starts shortly before the end of the first piece.
        let first = 3 * HALF - PIECE + 0x1_0000;
        let piece = |index: u64| (first + index * PIECE, PIECE);
        assert_eq!(high_half_of(&[piece(0), piece(1)]), None);
        assert_eq!(high_half_of(&[piece(2), piece(0), piece(1)]), Some(3));
        // A gap ends the range.
        let apart = (piece(2).0 + 0x1_0000, PIECE);
        assert_eq!(high_half_of(&[apart, piece(0), piece(1)]), None);
    }
}
