//! RFC 0008 push-constant root block layout and user-SGPR bindings.

use crate::ShaderError;

/// Which descriptor heap a heap root names (RFC 0013 section 6.1). The block
/// field is the same for both; the kind is the caller's record of what the
/// heap holds (32-byte view records or 16-byte sampler records).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeapKind {
    /// The CBV/SRV/UAV heap.
    Resource,
    /// The sampler heap.
    Sampler,
}

/// Which user-data SGPR carries what of a [`RootField::Heap`] field (RFC 0013
/// section 6.3). The layout entry's SGPR count selects the form: one SGPR is
/// [`HeapBinding::Ptr32`], two are [`HeapBinding::Lo`] and [`HeapBinding::Hi`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeapBinding {
    /// The only user-data SGPR of the heap root: a 32-bit value that is the
    /// low half of an SMEM base pair whose high SGPR the program sets to a
    /// constant. The host's address is the base; the console value is never
    /// copied into the block.
    Ptr32 { field: usize },
    /// The low SGPR of a two-SGPR heap root (the host address's low half).
    Lo { field: usize },
    /// The high SGPR of a two-SGPR heap root (the host address's high half).
    Hi { field: usize },
}

/// One root parameter shape in a [`RootBlock`] (RFC 0008 section 2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RootShape {
    /// Inline 32-bit constants (`count >= 1`).
    Constants(u32),
    /// A 4-dword buffer descriptor (`V#`, `uvec4`).
    Descriptor,
    /// A descriptor table of `ranges` contiguous `uvec2` range addresses (`ranges >= 1`).
    Table(u32),
    /// A descriptor-heap root: a V#-shaped `uvec4` (heap address, heap size in
    /// bytes) the emitter bounds-checks every SMEM read through (RFC 0013
    /// section 6.2).
    Heap(HeapKind),
}

/// One placed root field inside a [`RootBlock`], in dwords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RootField {
    /// `count` `u32` constants starting at dword `at`.
    Constants { at: u32, count: u32 },
    /// A 4-dword `uvec4` descriptor starting at dword `at` (multiple of 4).
    Descriptor { at: u32 },
    /// `ranges` `uvec2` addresses starting at dword `at` (even).
    Table { at: u32, ranges: u32 },
    /// A 4-dword `uvec4` heap root starting at dword `at` (multiple of 4):
    /// words 0-1 the heap's address (bits 47:32 in word 1's low half, stride
    /// zero), word 2 its size in bytes, word 3 zero.
    Heap { at: u32, kind: HeapKind },
}

/// The SPIR-V type of one push-constant block member (RFC 0008 section 6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootMember {
    U32,
    UVec2,
    UVec4,
}

/// A shader stage's RFC 0008 push-constant block layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootBlock {
    pub fields: Vec<RootField>,
    pub sampler_table: Option<u32>,
    pub dwords: u32,
}

/// Explicit mapping from one user-data SGPR to a [`RootBlock`] field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SgprBinding {
    /// Dword `dword` of a [`RootField::Constants`] field (`0..count`).
    Constant { field: usize, dword: u32 },
    /// Lane `dword` of a [`RootField::Descriptor`] `uvec4` (`0..4`).
    Descriptor { field: usize, dword: u32 },
    /// Low 32 bits (`.x`) of range `range`'s `uvec2` in a [`RootField::Table`].
    TableLo { field: usize, range: u32 },
    /// High 32 bits (`.y`) of range `range`'s `uvec2` in a [`RootField::Table`].
    TableHi { field: usize, range: u32 },
    /// 1-SGPR 32-bit descriptor-table base pointer for `(field, range)`.
    TablePtr32 { field: usize, range: u32 },
    /// Low 32 bits (`.x`) of [`RootBlock::sampler_table`].
    SamplerTableLo,
    /// High 32 bits (`.y`) of [`RootBlock::sampler_table`].
    SamplerTableHi,
    /// 1-SGPR 32-bit static-sampler table base pointer.
    SamplerTablePtr32,
    /// A user-data SGPR of a [`RootField::Heap`] field (RFC 0013 section 6.3).
    Heap(HeapBinding),
    /// One dword of a static sampler's 4-dword S# group (#372): the SGPRs
    /// `s[n..n + 4]` are bound with `dword` 0..4, the same `index` and
    /// `count`, and the emitter reads the sampler slot from the S# table at
    /// `sampler_table + 16 * index` (RFC 0008 section 5) at each image
    /// instruction whose sampler operand is that group. No SGPR carries the
    /// descriptor: the group's values are never read as data (a read by
    /// anything other than that exact sampler operand — including the same
    /// instruction's T# operand — is `"static sampler read"`, an operand
    /// that overlaps the group without being it is
    /// `"static sampler partially bound"`), `index` is the entry's position
    /// in the signature's `static_samplers` and `count` the table's entry
    /// count (`index >= count` is `"static sampler index"`).
    ///
    /// The contract is per register group, not per instruction: a bound
    /// group **is** that static sampler at every image use, and the
    /// program's writes to it are ignored for sampling purposes. A program
    /// that builds a dynamic S# in those registers must not bind them (and
    /// a program that needs the same registers for a dynamic S# at some
    /// uses and a static sampler at others cannot bind them at all).
    /// `count` is caller-supplied and is not checked against the signature
    /// or the host's table — a wrong count passes the index check while
    /// the load itself trusts `index` (the known limitation, RFC 0008
    /// section 5).
    StaticSampler { index: u32, count: u32, dword: u32 },
}

/// A [`RootBlock`] paired with its user-SGPR bindings for root-signature
/// stage emission (such as [`super::emit_compute_root`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageRoot<'a> {
    pub block: &'a RootBlock,
    pub bindings: &'a [(u8, SgprBinding)],
}

/// Backwards-compatible alias for [`StageRoot`].
pub type ComputeRoot<'a> = StageRoot<'a>;

/// Resolved push-constant source for one bound user-data SGPR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PushSource {
    /// Direct `u32` member at `member_index`.
    Scalar { member_index: usize },
    /// Lane `lane` extracted from the `uvec2`/`uvec4` member at `member_index`.
    Extract { member_index: usize, lane: u32 },
    /// 1-SGPR 32-bit table pointer resolved to the `uvec2` member at `member_index`.
    TablePtr { member_index: usize },
    /// The low SGPR of a heap root (`Ptr32` or `Lo`): a heap pointer resolved
    /// to the `uvec4` member at `member_index`.
    HeapPtr { member_index: usize },
    /// The high SGPR of a two-SGPR heap root, resolved to the same member.
    HeapHi { member_index: usize },
    /// One dword of a static sampler's S# group (#372), resolved to the
    /// sampler-table member at `member_index` and table entry `index`. The
    /// SGPR itself is defined as a zero placeholder on entry; the slot is
    /// loaded from the table at the image instruction.
    StaticSampler { member_index: usize, index: u32 },
}

/// Which part of a heap root one bound SGPR is, for the width check.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HeapPart {
    Ptr32,
    Lo,
    Hi,
}

/// Maximum root block size in dwords such that every byte offset (`4 * dword`)
/// and total byte size (`4 * dwords`) fits in `u32`.
const MAX_ROOT_DWORDS: u32 = u32::MAX / 4;

fn checked_root_dwords(at: u64) -> Result<u32, ShaderError> {
    u32::try_from(at)
        .ok()
        .filter(|&d| d <= MAX_ROOT_DWORDS)
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "root block size",
        })
}

impl RootBlock {
    /// Lay out `parameters` and optional trailing `static_samplers` address
    /// following RFC 0008 section 2.2.
    pub fn layout(parameters: &[RootShape], static_samplers: bool) -> Result<Self, ShaderError> {
        let mut fields = Vec::with_capacity(parameters.len());
        let mut at = 0u64;
        for &parameter in parameters {
            match parameter {
                RootShape::Constants(count) => {
                    if count == 0 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root constants size",
                        });
                    }
                    let start = checked_root_dwords(at)?;
                    fields.push(RootField::Constants { at: start, count });
                    at += u64::from(count);
                }
                RootShape::Descriptor => {
                    at = at.next_multiple_of(4);
                    let start = checked_root_dwords(at)?;
                    fields.push(RootField::Descriptor { at: start });
                    at += 4;
                }
                RootShape::Table(ranges) => {
                    if ranges == 0 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "empty descriptor table",
                        });
                    }
                    at = at.next_multiple_of(2);
                    let start = checked_root_dwords(at)?;
                    fields.push(RootField::Table { at: start, ranges });
                    at += 2 * u64::from(ranges);
                }
                RootShape::Heap(kind) => {
                    at = at.next_multiple_of(4);
                    let start = checked_root_dwords(at)?;
                    fields.push(RootField::Heap { at: start, kind });
                    at += 4;
                }
            }
        }
        let sampler_table = if static_samplers {
            at = at.next_multiple_of(2);
            let start = checked_root_dwords(at)?;
            at += 2;
            Some(start)
        } else {
            None
        };
        let dwords = checked_root_dwords(at)?;
        Ok(Self {
            fields,
            sampler_table,
            dwords,
        })
    }

    /// Push-constant block members as `(byte offset, type)` in offset order.
    /// Padding has no member; an empty block emits one `U32` at offset 0.
    pub fn members(&self) -> Vec<(u32, RootMember)> {
        let byte_offset = |dword: u64| dword.checked_mul(4).and_then(|b| u32::try_from(b).ok());
        let mut members = Vec::new();
        for field in &self.fields {
            match *field {
                RootField::Constants { at, count } => {
                    members.extend((0..u64::from(count)).map_while(|i| {
                        u64::from(at)
                            .checked_add(i)
                            .and_then(byte_offset)
                            .map(|off| (off, RootMember::U32))
                    }));
                }
                RootField::Descriptor { at } | RootField::Heap { at, .. } => {
                    if let Some(off) = byte_offset(u64::from(at)) {
                        members.push((off, RootMember::UVec4));
                    }
                }
                RootField::Table { at, ranges } => {
                    members.extend((0..u64::from(ranges)).map_while(|i| {
                        u64::from(at)
                            .checked_add(i.saturating_mul(2))
                            .and_then(byte_offset)
                            .map(|off| (off, RootMember::UVec2))
                    }));
                }
            }
        }
        if let Some(at) = self.sampler_table
            && let Some(off) = byte_offset(u64::from(at))
        {
            members.push((off, RootMember::UVec2));
        }
        if members.is_empty() {
            members.push((0, RootMember::U32));
        }
        members
    }

    /// Validate a manually constructed or laid-out `RootBlock`.
    pub(super) fn validate(&self) -> Result<(), ShaderError> {
        let mut cursor = 0u64;
        for field in &self.fields {
            match *field {
                RootField::Constants { at, count } => {
                    if count == 0 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root constants size",
                        });
                    }
                    if u64::from(at) < cursor {
                        return Err(ShaderError::Malformed("overlapping root block fields"));
                    }
                    cursor = u64::from(at) + u64::from(count);
                }
                RootField::Descriptor { at } => {
                    if at % 4 != 0 {
                        return Err(ShaderError::Malformed("unaligned root descriptor field"));
                    }
                    if u64::from(at) < cursor {
                        return Err(ShaderError::Malformed("overlapping root block fields"));
                    }
                    cursor = u64::from(at) + 4;
                }
                RootField::Table { at, ranges } => {
                    if ranges == 0 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "empty descriptor table",
                        });
                    }
                    if at % 2 != 0 {
                        return Err(ShaderError::Malformed("unaligned root table field"));
                    }
                    if u64::from(at) < cursor {
                        return Err(ShaderError::Malformed("overlapping root block fields"));
                    }
                    cursor = u64::from(at) + 2 * u64::from(ranges);
                }
                RootField::Heap { at, .. } => {
                    if at % 4 != 0 {
                        return Err(ShaderError::Malformed("unaligned root heap field"));
                    }
                    if u64::from(at) < cursor {
                        return Err(ShaderError::Malformed("overlapping root block fields"));
                    }
                    cursor = u64::from(at) + 4;
                }
            }
        }
        if let Some(at) = self.sampler_table {
            if at % 2 != 0 {
                return Err(ShaderError::Malformed("unaligned sampler table field"));
            }
            if u64::from(at) < cursor {
                return Err(ShaderError::Malformed("overlapping root block fields"));
            }
            cursor = u64::from(at) + 2;
        }
        if cursor > u64::from(MAX_ROOT_DWORDS) || self.dwords > MAX_ROOT_DWORDS {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "root block size",
            });
        }
        if cursor > u64::from(self.dwords) {
            return Err(ShaderError::Malformed("root block dwords too small"));
        }
        Ok(())
    }

    /// Member index of `sampler_table` inside [`Self::members`], if present.
    pub(super) fn sampler_table_member(&self) -> Option<usize> {
        self.sampler_table?;
        let mut member_index = 0usize;
        for field in &self.fields {
            match *field {
                RootField::Constants { count, .. } => member_index += count as usize,
                RootField::Descriptor { .. } | RootField::Heap { .. } => member_index += 1,
                RootField::Table { ranges, .. } => member_index += ranges as usize,
            }
        }
        Some(member_index)
    }

    /// Member indices `(lo, hi)` of a 64-bit constant pointer stored in a
    /// [`RootField::Constants`] field at `[lo_dword, lo_dword + 1]`.
    pub(super) fn constant_member_pair(&self, field: u32, lo_dword: u32) -> Option<(usize, usize)> {
        let target = field as usize;
        let RootField::Constants { count, .. } = *self.fields.get(target)? else {
            return None;
        };
        if lo_dword.checked_add(2).is_none_or(|end| end > count) {
            return None;
        }
        let mut member_index = 0usize;
        for root_field in &self.fields[..target] {
            match *root_field {
                RootField::Constants { count, .. } => member_index += count as usize,
                RootField::Descriptor { .. } | RootField::Heap { .. } => member_index += 1,
                RootField::Table { ranges, .. } => member_index += ranges as usize,
            }
        }
        let lo = member_index + lo_dword as usize;
        Some((lo, lo + 1))
    }

    /// Resolve every `SgprBinding` against `self` and check for duplicates or
    /// invalid SGPR indices.
    pub(super) fn resolve_bindings(
        &self,
        bindings: &[(u8, SgprBinding)],
    ) -> Result<Vec<(u8, PushSource)>, ShaderError> {
        self.validate()?;

        let mut field_member_starts = Vec::with_capacity(self.fields.len());
        let mut next_member = 0usize;
        for field in &self.fields {
            field_member_starts.push(next_member);
            next_member += match *field {
                RootField::Constants { count, .. } => count as usize,
                RootField::Descriptor { .. } | RootField::Heap { .. } => 1,
                RootField::Table { ranges, .. } => ranges as usize,
            };
        }
        let sampler_member = self.sampler_table_member();

        let mut seen = [false; crate::ir::VCC as usize];
        let mut heap_parts: std::collections::BTreeMap<usize, Vec<HeapPart>> =
            std::collections::BTreeMap::new();
        let mut static_parts: Vec<(u8, u32, u32, u32)> = Vec::new();
        let mut resolved = Vec::with_capacity(bindings.len());
        for &(sgpr, binding) in bindings {
            if sgpr >= crate::ir::VCC {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "sgpr binding",
                });
            }
            if seen[usize::from(sgpr)] {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "duplicate sgpr binding",
                });
            }
            seen[usize::from(sgpr)] = true;

            let source = match binding {
                SgprBinding::Constant { field, dword } => {
                    let Some(root_field) = self.fields.get(field) else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field",
                        });
                    };
                    let RootField::Constants { count, .. } = *root_field else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field kind",
                        });
                    };
                    if dword >= count {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field dword",
                        });
                    }
                    PushSource::Scalar {
                        member_index: field_member_starts[field] + dword as usize,
                    }
                }
                SgprBinding::Descriptor { field, dword } => {
                    let Some(root_field) = self.fields.get(field) else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field",
                        });
                    };
                    let RootField::Descriptor { .. } = *root_field else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field kind",
                        });
                    };
                    if dword >= 4 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field dword",
                        });
                    }
                    PushSource::Extract {
                        member_index: field_member_starts[field],
                        lane: dword,
                    }
                }
                SgprBinding::TableLo { field, range }
                | SgprBinding::TableHi { field, range }
                | SgprBinding::TablePtr32 { field, range } => {
                    let Some(root_field) = self.fields.get(field) else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field",
                        });
                    };
                    let RootField::Table { ranges, .. } = *root_field else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field kind",
                        });
                    };
                    if range >= ranges {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field range",
                        });
                    }
                    let member_index = field_member_starts[field] + range as usize;
                    match binding {
                        SgprBinding::TableLo { .. } => PushSource::Extract {
                            member_index,
                            lane: 0,
                        },
                        SgprBinding::TableHi { .. } => PushSource::Extract {
                            member_index,
                            lane: 1,
                        },
                        SgprBinding::TablePtr32 { .. } => PushSource::TablePtr { member_index },
                        _ => unreachable!(),
                    }
                }
                SgprBinding::SamplerTableLo => {
                    let Some(member_index) = sampler_member else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "sampler table",
                        });
                    };
                    PushSource::Extract {
                        member_index,
                        lane: 0,
                    }
                }
                SgprBinding::SamplerTableHi => {
                    let Some(member_index) = sampler_member else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "sampler table",
                        });
                    };
                    PushSource::Extract {
                        member_index,
                        lane: 1,
                    }
                }
                SgprBinding::SamplerTablePtr32 => {
                    let Some(member_index) = sampler_member else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "sampler table",
                        });
                    };
                    PushSource::TablePtr { member_index }
                }
                SgprBinding::StaticSampler {
                    index,
                    count,
                    dword,
                } => {
                    let Some(member_index) = sampler_member else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "sampler table",
                        });
                    };
                    if dword >= 4 {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "static sampler dword",
                        });
                    }
                    if index >= count {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "static sampler index",
                        });
                    }
                    static_parts.push((sgpr, index, count, dword));
                    PushSource::StaticSampler {
                        member_index,
                        index,
                    }
                }
                SgprBinding::Heap(heap) => {
                    let (field, part) = match heap {
                        HeapBinding::Ptr32 { field } => (field, HeapPart::Ptr32),
                        HeapBinding::Lo { field } => (field, HeapPart::Lo),
                        HeapBinding::Hi { field } => (field, HeapPart::Hi),
                    };
                    let Some(root_field) = self.fields.get(field) else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field",
                        });
                    };
                    let RootField::Heap { .. } = *root_field else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "root field kind",
                        });
                    };
                    heap_parts.entry(field).or_default().push(part);
                    let member_index = field_member_starts[field];
                    match part {
                        HeapPart::Ptr32 | HeapPart::Lo => PushSource::HeapPtr { member_index },
                        HeapPart::Hi => PushSource::HeapHi { member_index },
                    }
                }
            };
            resolved.push((sgpr, source));
        }
        // RFC 0013 section 6.3: a heap root is one SGPR (`Ptr32`) or two
        // (`Lo` and `Hi`); any other set of bindings on one field is a width
        // the console layout does not name.
        for parts in heap_parts.values() {
            let ptr32 = parts.iter().filter(|p| **p == HeapPart::Ptr32).count();
            let lo = parts.iter().filter(|p| **p == HeapPart::Lo).count();
            let hi = parts.iter().filter(|p| **p == HeapPart::Hi).count();
            if !matches!((ptr32, lo, hi), (1, 0, 0) | (0, 1, 1)) {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "root heap width",
                });
            }
        }
        // #372: a static sampler is bound as one whole 4-dword group — four
        // consecutive SGPRs whose `dword` fields are 0..4 in order, all
        // naming the same table entry. Anything else leaves part of an S#
        // static and part dynamic.
        static_parts.sort_by_key(|&(sgpr, ..)| sgpr);
        let mut groups = static_parts.chunks_exact(4);
        for group in &mut groups {
            let complete = group
                .iter()
                .enumerate()
                .all(|(i, &(sgpr, index, count, dword))| {
                    u32::from(sgpr) == u32::from(group[0].0) + i as u32
                        && dword == i as u32
                        && index == group[0].1
                        && count == group[0].2
                });
            if !complete {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "static sampler width",
                });
            }
        }
        if !groups.remainder().is_empty() {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "static sampler width",
            });
        }
        Ok(resolved)
    }
}
