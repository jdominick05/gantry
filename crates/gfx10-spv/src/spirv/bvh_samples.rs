//! Byte layout and decoder for software BVH ray samples
//! ([`BvhTelemetry::CountersAndRaySamplesAt`]).
//!
//! # Region
//!
//! The region starts `sample_offset` bytes after the counter block's device
//! address and is [`REGION_BYTES`] long, all little-endian `u32` words:
//!
//! - a [`HEADER_BYTES`] header ([`header_word`]): the *arm word*
//!   ([`arm_word`]), the *stride*, the *asked* count and the *only* tag;
//! - [`MAX_RAYS`] rays of [`MAX_STEPS`] records of [`RECORD_BYTES`] each, ray
//!   major ([`record_offset`]).
//!
//! # Arming
//!
//! The host zeroes the whole region before its first use. A zero arm word
//! records nothing. To sample, store [`header`] with a generation that differs
//! from the previous one; records need no clearing, because each names its
//! generation and [`decode`] drops the others. Zero the region again before
//! reusing a generation, including when it wraps past [`MAX_GENERATION`].
//! The store must be visible to the dispatch like any other shader input, and
//! the region is read back after the submission's fence has signalled, behind
//! a shader-write to host or transfer barrier.
//!
//! Write the stride, the asked count and the tag before the arm word, and if earlier
//! work may still be running, write a zero arm word before those. A shader
//! that reads a half-written header can space its rays wrongly or miscount for
//! that arming. It stays in bounds and cannot record under a generation it did
//! not claim, because the slot and the generation both come from one atomic
//! add to the arm word, and the stride and the count never reach an address.
//! Work armed earlier keeps writing under its own generation, and a slot it
//! shares with a new ray decodes as torn. An invocation that is claiming while
//! the host re-arms can use up a slot of the new arming without recording, so
//! fewer than `n` rays can appear.
//!
//! Arming `n` rays uses slots `0..n`; the order of the slots says nothing
//! about which ray claimed first. The shader also counts claims in the arm
//! word, and invocations that ask at the same time can carry that count past
//! [`MAX_RAYS`], so it does not say how many rays were recorded.
//!
//! # Which rays
//!
//! One invocation is one ray. An invocation decides at the first
//! `image_bvh*_intersect_ray` it executes on an EXEC-active lane, keeps the
//! decision until it ends, and, when it got a ray slot, records its first
//! [`MAX_STEPS`] intersections from all of its ray queries in execution order
//! ([`Step::site`] tells the queries apart). Shaders that share a region and a
//! generation share the slots and the asked count.
//!
//! While armed, every invocation takes the next *number* from the asked count
//! at that first intersection. With a stride `n` of 2 or more, only numbers
//! 0, `n`, `2n`, ... ask for a slot, so the recorded rays are `n` asks apart.
//! With a stride of 0 or 1 every invocation asks, and slots go to whichever
//! come first, so the active lanes of one wave can take them all. Numbers
//! follow the order of the atomic, which within a dispatch need not be the
//! order of invocation ids. The choice never reads the ray.
//!
//! # One shader
//!
//! Slots are shared, so the shader that runs first can take all of them. To
//! sample one shader, store its tag in [`header_word::ONLY`]: invocations of
//! other shaders then take no number, are not counted and record nothing, and
//! the stride spreads over that shader's invocations alone. 0 samples every
//! shader, so a shader whose tag is 0 cannot be selected.
//!
//! # The asked count
//!
//! [`asked_count`] is the number of invocations that reached an intersection
//! under the arming (of the selected shader, if one is), whether or not a slot
//! was left, and counting goes on
//! until the host disarms or re-arms. It is exact when no work that uses the
//! region was running while the header was written, all of it has finished
//! when the region is read, and fewer than 2^32 invocations asked. Otherwise:
//! work still running from before a re-arm adds its first intersections to the
//! new count; a count store that lands after the arm word loses what was
//! counted before it; and past 2^32 the count wraps, which also shortens one
//! gap when the stride is not a power of two. Fragment helper invocations are
//! not counted.
//!
//! # Record words
//!
//! | Word | Content |
//! |---|---|
//! | 0 | [`record_checksum`] of the other words, written last |
//! | 1 | generation |
//! | 2 | shader tag |
//! | 3 | ray slot |
//! | 4 | step |
//! | 5 | byte offset of the intersect instruction in its program |
//! | 6 | [`flag`] bits |
//! | 7 | node type |
//! | 8..10 | node pointer as given to the instruction |
//! | 10..14 | resource descriptor |
//! | 14..16 | node address before translation |
//! | 16..18 | node address after translation, 0 when the node was not read |
//! | 18 | ray extent |
//! | 19..22 | origin |
//! | 22..25 | direction |
//! | 25..28 | inverse direction |
//! | 28..32 | returned result |
//! | 32..64 | first words of the node at the translated address |
//!
//! Words 8 to 16 are values from before guest address translation
//! (`BvhAddressMode::GuestVaHook`); words 16, 17 and 32 to 48 are from after
//! it. The node words are a second read, made only for a recorded step. A
//! box32 node is read to its size, any other to the smallest node size of the
//! specification.
//!
//! [`BvhTelemetry::CountersAndRaySamplesAt`]: super::BvhTelemetry::CountersAndRaySamplesAt

/// Ray slots in a region. A power of two.
pub const MAX_RAYS: u32 = 16;
/// Intersections recorded per ray. A power of two.
pub const MAX_STEPS: u32 = 32;
/// Bytes before the first record.
pub const HEADER_BYTES: u32 = 16;
/// `u32` words in one record.
pub const RECORD_DWORDS: usize = 64;
/// Bytes in one record.
pub const RECORD_BYTES: u32 = RECORD_DWORDS as u32 * 4;
/// Bytes in the whole region.
pub const REGION_BYTES: u32 = HEADER_BYTES + MAX_RAYS * MAX_STEPS * RECORD_BYTES;
/// Smallest `sample_offset`: the counter block comes first.
pub const MIN_SAMPLE_OFFSET: u32 = 64;
/// Largest generation; 0 means disarmed.
pub const MAX_GENERATION: u32 = 0xFFF;
/// Node words kept per record: a whole box32 node.
pub const NODE_WORDS: usize = 32;

/// Bit position of the generation in the arm word. The bits below it count
/// claimed slots.
pub(super) const ARM_GENERATION_SHIFT: u32 = 20;
pub(super) const ARM_COUNT_MASK: u32 = (1 << ARM_GENERATION_SHIFT) - 1;
pub(super) const CHECKSUM_SEED: u32 = 0x811C_9DC5;
pub(super) const CHECKSUM_PRIME: u32 = 0x0100_0193;

/// Word indices of the header.
pub mod header_word {
    pub const ARM: usize = 0;
    /// Asks between recorded rays; 0 and 1 record the first to ask.
    pub const STRIDE: usize = 1;
    /// Invocations counted since the host last wrote this word.
    pub const ASKED: usize = 2;
    /// Shader tag to sample; 0 samples every shader.
    pub const ONLY: usize = 3;
}

/// Word indices inside a record.
pub mod word {
    pub const CHECKSUM: usize = 0;
    pub const GENERATION: usize = 1;
    pub const SHADER_TAG: usize = 2;
    pub const RAY: usize = 3;
    pub const STEP: usize = 4;
    pub const SITE: usize = 5;
    pub const FLAGS: usize = 6;
    pub const NODE_TYPE: usize = 7;
    pub const NODE_POINTER: usize = 8;
    pub const DESCRIPTOR: usize = 10;
    pub const GUEST_ADDRESS: usize = 14;
    pub const RESOLVED_ADDRESS: usize = 16;
    pub const EXTENT: usize = 18;
    pub const ORIGIN: usize = 19;
    pub const DIRECTION: usize = 22;
    pub const INVERSE_DIRECTION: usize = 25;
    pub const RESULT: usize = 28;
    pub const NODE: usize = 32;
}

/// Bits of the [`word::FLAGS`] word.
pub mod flag {
    /// Every guard passed, so the instruction tested the node.
    pub const NODE_VALID: u32 = 1;
    /// The node was read: valid, and translation gave a nonzero address.
    pub const NODE_READ: u32 = 1 << 1;
    /// The shader translates node addresses through the guest address hook.
    pub const ADDRESS_HOOK: u32 = 1 << 2;
    /// The descriptor's type field is the BVH type.
    pub const DESCRIPTOR_TYPE_OK: u32 = 1 << 3;
    /// The node type is a box or triangle type.
    pub const NODE_TYPE_KNOWN: u32 = 1 << 4;
    /// The node lies inside the descriptor's size.
    pub const IN_SIZE: u32 = 1 << 5;
    /// The node address range neither wraps nor leaves 48 bits.
    pub const IN_ADDRESS_RANGE: u32 = 1 << 6;
}

/// The arm word for `rays` ray slots (clamped to [`MAX_RAYS`]) under
/// `generation`, or `None` when the generation is 0 or above
/// [`MAX_GENERATION`]. With 0 rays, invocations are counted and none is
/// recorded. [`header`] also sets the stride and clears the asked count.
pub const fn arm_word(generation: u32, rays: u32) -> Option<u32> {
    if generation == 0 || generation > MAX_GENERATION {
        return None;
    }
    let rays = if rays > MAX_RAYS { MAX_RAYS } else { rays };
    Some((generation << ARM_GENERATION_SHIFT) | (MAX_RAYS - rays))
}

/// The whole header: [`arm_word`] of `generation` and `rays`, `stride`, a
/// zero asked count and no [`header_word::ONLY`] tag, in [`header_word`] order. Store the words little-endian
/// at the start of the region, the arm word last.
pub const fn header(
    generation: u32,
    rays: u32,
    stride: u32,
) -> Option<[u32; HEADER_BYTES as usize / 4]> {
    match arm_word(generation, rays) {
        Some(arm) => Some([arm, stride, 0, 0]),
        None => None,
    }
}

/// The asked count in a read-back header or region. See the module
/// documentation for when it is exact.
pub fn asked_count(region: &[u8]) -> Result<u32, DecodeError> {
    if region.len() < HEADER_BYTES as usize {
        return Err(DecodeError::TooShort {
            bytes: region.len(),
        });
    }
    let at = header_word::ASKED * 4;
    Ok(u32::from_le_bytes(std::array::from_fn(|b| region[at + b])))
}

/// Byte offset of a record from the start of the region.
pub const fn record_offset(ray: u32, step: u32) -> Option<u32> {
    if ray >= MAX_RAYS || step >= MAX_STEPS {
        return None;
    }
    Some(HEADER_BYTES + (ray * MAX_STEPS + step) * RECORD_BYTES)
}

/// The value the shader stores in [`word::CHECKSUM`].
pub fn record_checksum(record: &[u32; RECORD_DWORDS]) -> u32 {
    record[1..].iter().fold(CHECKSUM_SEED, |hash, &w| {
        (hash ^ w).wrapping_mul(CHECKSUM_PRIME)
    })
}

/// One recorded intersection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub step: u32,
    pub shader_tag: u32,
    /// Byte offset of the intersect instruction in its program.
    pub site: u32,
    /// [`flag`] bits.
    pub flags: u32,
    pub node_type: u32,
    /// The pointer as given to the instruction; the 32-bit form is
    /// zero-extended.
    pub node_pointer: u64,
    pub descriptor: [u32; 4],
    /// Node address before translation, computed even for a rejected node.
    pub guest_address: u64,
    /// Node address after translation; `None` when the node was not read.
    pub resolved_address: Option<u64>,
    pub extent: f32,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub inverse_direction: [f32; 3],
    pub result: [u32; 4],
    /// First words of the node, `None` when it was not read. Words the
    /// recorder does not read (see the module documentation) are 0.
    pub node_words: Option<[u32; NODE_WORDS]>,
}

impl Step {
    /// Base address the descriptor names.
    pub fn base_address(&self) -> u64 {
        (u64::from(self.descriptor[0]) | (u64::from(self.descriptor[1] & 0xFF) << 32)) << 8
    }

    /// The descriptor's size field, in node granules minus one.
    pub fn size(&self) -> u64 {
        u64::from(self.descriptor[2]) | (u64::from(self.descriptor[3] & 0x3FF) << 32)
    }

    fn from_record(r: &[u32; RECORD_DWORDS]) -> Self {
        let wide = |at: usize| u64::from(r[at]) | (u64::from(r[at + 1]) << 32);
        let floats = |at: usize| std::array::from_fn(|i| f32::from_bits(r[at + i]));
        let read = r[word::FLAGS] & flag::NODE_READ != 0;
        Self {
            step: r[word::STEP],
            shader_tag: r[word::SHADER_TAG],
            site: r[word::SITE],
            flags: r[word::FLAGS],
            node_type: r[word::NODE_TYPE],
            node_pointer: wide(word::NODE_POINTER),
            descriptor: std::array::from_fn(|i| r[word::DESCRIPTOR + i]),
            guest_address: wide(word::GUEST_ADDRESS),
            resolved_address: read.then(|| wide(word::RESOLVED_ADDRESS)),
            extent: f32::from_bits(r[word::EXTENT]),
            origin: floats(word::ORIGIN),
            direction: floats(word::DIRECTION),
            inverse_direction: floats(word::INVERSE_DIRECTION),
            result: std::array::from_fn(|i| r[word::RESULT + i]),
            node_words: read.then(|| std::array::from_fn(|i| r[word::NODE + i])),
        }
    }
}

/// The recorded steps of one ray slot.
#[derive(Clone, Debug, PartialEq)]
pub struct RaySample {
    pub ray: u32,
    /// Complete records in step order.
    pub steps: Vec<Step>,
    /// Steps whose record carries the generation but is not complete: the
    /// shader did not finish it, or two writers shared the slot.
    pub torn: Vec<u32>,
}

/// Why a region could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Fewer bytes than the call reads: [`REGION_BYTES`] for [`decode`],
    /// [`HEADER_BYTES`] for [`asked_count`].
    TooShort { bytes: usize },
    /// A generation [`arm_word`] does not produce.
    BadGeneration(u32),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort { bytes } => {
                write!(f, "ray sample region is too short: {bytes} bytes")
            }
            Self::BadGeneration(generation) => {
                write!(f, "invalid ray sample generation {generation}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Decode the records of `generation` from a read-back region. Rays with no
/// record of that generation are omitted.
pub fn decode(region: &[u8], generation: u32) -> Result<Vec<RaySample>, DecodeError> {
    if generation == 0 || generation > MAX_GENERATION {
        return Err(DecodeError::BadGeneration(generation));
    }
    if region.len() < REGION_BYTES as usize {
        return Err(DecodeError::TooShort {
            bytes: region.len(),
        });
    }
    let records =
        region[HEADER_BYTES as usize..REGION_BYTES as usize].chunks_exact(RECORD_BYTES as usize);
    let mut rays: Vec<RaySample> = Vec::new();
    for (index, bytes) in records.enumerate() {
        let record: [u32; RECORD_DWORDS] =
            std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|b| bytes[i * 4 + b])));
        if record[word::GENERATION] != generation {
            continue;
        }
        let (ray, step) = (index as u32 / MAX_STEPS, index as u32 % MAX_STEPS);
        if rays.last().is_none_or(|last| last.ray != ray) {
            rays.push(RaySample {
                ray,
                steps: Vec::new(),
                torn: Vec::new(),
            });
        }
        let Some(sample) = rays.last_mut() else {
            continue;
        };
        if record[word::CHECKSUM] == record_checksum(&record)
            && record[word::RAY] == ray
            && record[word::STEP] == step
        {
            sample.steps.push(Step::from_record(&record));
        } else {
            sample.torn.push(step);
        }
    }
    Ok(rays)
}
