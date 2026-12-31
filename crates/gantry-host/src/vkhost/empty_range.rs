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
/// The range has to reach this far past an address whose low half is zero: a scalar load adds an
/// offset of 32 bits to the slot and to an immediate of 21 bits, and reads up to 64 bytes.
const REACH: u64 = HALF + (4 << 20);
/// A size in which such an address lies wherever the range starts.
const WANTED: u64 = HALF + REACH;
/// Most buffers to make: a device may allow only small ones, and they need not lie side by side.
const MOST: usize = 12;

pub(super) struct EmptyRange {
    /// The buffers that make up the range.
    buffers: Vec<vk::Buffer>,
    /// Their sizes together: sparse address space that nothing else can have.
    bytes: u64,
    high: u32,
}

/// The size of each buffer and how many may be made, so that they take at most half of the
/// device's sparse address space. `None` when they cannot make up a range.
fn plan(max_buffer: u64, sparse_space: u64) -> Option<(u64, usize)> {
    let size = WANTED.min(max_buffer) & !((64 << 10) - 1);
    let count = (sparse_space / 2).checked_div(size)?.min(MOST as u64);
    (size * count >= REACH).then_some((size, count as usize))
}

/// Whether a piece lies in the range that starts at the high half `high`.
fn is_part(high: u32, (start, size): (u64, u64)) -> bool {
    let base = u64::from(high) << 32;
    start < base + REACH && start + size > base
}

/// The high half of the first address in `[start, start + size)` that has a low half of zero and
/// [`REACH`] bytes behind it, when a V# can hold it.
fn high_half(start: u64, size: u64) -> Option<u32> {
    let base = start.checked_next_multiple_of(HALF)?;
    let fits = base.checked_add(REACH)? <= start.checked_add(size)?;
    let high = u32::try_from(base >> 32).ok()?;
    (fits && (1..=0x7FFE).contains(&high)).then_some(high)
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
    ///
    /// The caller destroys it with [`Self::destroy`], also when it gives up on the host.
    pub(super) fn new(context: &Context, max_buffer: u64) -> Option<Self> {
        let features = &context.features;
        if !features.sparse_buffers || !features.residency_non_resident_strict {
            return None;
        }
        let device = &context.device;
        let (size, count) = plan(max_buffer, context.limits.sparse_address_space_size)?;
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            );
        let mut buffers = Vec::new();
        let mut pieces = Vec::new();
        let mut found = None;
        while found.is_none() && buffers.len() < count {
            // SAFETY: the device enables sparse binding and residency for buffers.
            let Ok(buffer) = (unsafe { device.create_buffer(&info, None) }) else {
                break;
            };
            buffers.push(buffer);
            let named = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: a live buffer with the address usage; a sparse one needs no memory for it.
            let start = unsafe { device.get_buffer_device_address(&named) };
            pieces.push((start, size));
            found = high_half_of(&pieces);
        }
        let mut kept = Vec::new();
        for (buffer, piece) in buffers.into_iter().zip(pieces) {
            if found.is_some_and(|high| is_part(high, piece)) {
                kept.push(buffer);
            } else {
                // SAFETY: created above and never used.
                unsafe { device.destroy_buffer(buffer, None) };
            }
        }
        found.map(|high| Self {
            bytes: size * kept.len() as u64,
            buffers: kept,
            high,
        })
    }

    /// The sparse address space it takes.
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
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
    use super::{high_half, high_half_of, is_part, plan, HALF, MOST, REACH, WANTED};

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
        assert_eq!(high_half(0x7FFE << 32, WANTED), Some(0x7FFE));
        assert_eq!(high_half(0x7FFF << 32, WANTED), None);
        assert_eq!(high_half(u64::MAX - 5, WANTED), None);
    }

    #[test]
    fn pieces_that_touch_count_as_one() {
        const PIECE: u64 = 2 << 30;
        // The third half starts shortly before the end of the first piece.
        let first = 3 * HALF - PIECE + 0x100_0000;
        let piece = |index: u64| (first + index * PIECE, PIECE);
        assert_eq!(high_half_of(&[piece(0), piece(1)]), None);
        assert_eq!(high_half_of(&[piece(2), piece(0), piece(1)]), Some(3));
        // A gap ends the range.
        let apart = (piece(2).0 + 0x1_0000, PIECE);
        assert_eq!(high_half_of(&[apart, piece(0), piece(1)]), None);
        // Only what lies in the range is kept.
        assert!([piece(0), piece(1), piece(2)]
            .iter()
            .all(|&p| is_part(3, p)));
        assert!(!is_part(3, (piece(0).0 - PIECE, PIECE)));
        assert!(!is_part(3, (3 * HALF + REACH, PIECE)));
    }

    #[test]
    fn a_device_with_too_little_room_gets_no_buffers() {
        const GIB: u64 = 1 << 30;
        assert_eq!(plan(1 << 40, 1 << 46), Some((WANTED, MOST)));
        assert_eq!(plan(2 * GIB, 1 << 46), Some((2 * GIB, MOST)));
        // At most half of the sparse address space.
        assert_eq!(plan(2 * GIB, 16 * GIB), Some((2 * GIB, 4)));
        assert_eq!(plan(2 * GIB, 8 * GIB), None);
        // Twelve of the smallest allowed maximum do not reach far enough.
        assert_eq!(plan(GIB / 4, 1 << 46), None);
        assert_eq!(plan(0xFFFF, 1 << 46), None);
        assert_eq!(plan(0, 0), None);
    }
}
