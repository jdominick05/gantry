//! V5 (#159): RFC 0008 root signatures on `VkHost`, with no Vulkan call in it,
//! so every rule is unit-tested without a device.
//!
//! - [`root_layout`] maps a `RootSignatureDesc` to its push-constant field list
//!   (RFC 0008 section 2.2): inline `u32` constants at the current dword, a
//!   `uvec4` V# per root descriptor on a multiple of 4, a `uvec2` address per
//!   table range on an even dword, and the S# table address last when the
//!   signature has static samplers. It runs the shared refusals of section
//!   7.3 in their order (each parameter's rows, each static sampler's rows,
//!   register overlap, the 64-dword D3D12 cost), then VkHost's block budget.
//! - [`check_sampler`] is VkHost's static-sampler row: the RFC 0005 subset.
//!   [`check_slot_sampler`] checks the same rows for a sampler slot a caller
//!   asks for directly (#168). Both take a legacy or an extended description
//!   (RFC 0012) and run the shared rows of `SamplerDescEx::check` first.
//! - [`SamplerSlots`] and [`TextureSlots`] (#168) are RFC 0005's two arrays
//!   as slots: who holds each one, and when a slot let go may be reused.
//!   (RFC 0012 section 15) A slot is keyed by [`SamplerKey`], the canonical
//!   extended description, so a legacy sampler and its `from_legacy` form
//!   share one.
//! - [`RootState`] is one command list's CPU shadow of the block (section
//!   7.2): a pipeline bind with a different signature zeroes it and writes the
//!   S# table address, and each root binding is checked against the bound
//!   signature in `MockHost`'s words before it writes its field. (#177) A
//!   descriptor table writes each range's heap address into its `uvec2` and
//!   marks the parameter written; a draw or dispatch whose signature has an
//!   unwritten table is refused ([`Bound::unbound_table`]).
//! - [`Roots`] mints the signature and pipeline ids and retires what a
//!   submission may still use.

use std::collections::HashSet;
use std::hash::Hash;
use std::ops::Range;
use std::sync::Arc;

use gantry_host_api::command::{DescriptorTable, RootConstants, RootDescriptor};
use gantry_host_api::descriptor::{
    AddressMode, DescriptorKind, DescriptorRange, SamplerBorder, SamplerDescEx, SamplerReduction,
};
use gantry_host_api::handle::{ComputePipelineTag, GraphicsPipelineTag, RootSignatureTag};
use gantry_host_api::pipeline::{
    RootParameter, RootSignatureDesc, RootSignatureDescEx, TableRange,
};
use gantry_host_api::{
    ComputePipelineId, DescriptorHeapId, GpuError, GpuResult, GraphicsPipelineId, RootSignatureId,
};

use super::commands::Registry;

/// D3D12's root-signature size, which both hosts apply (RFC 0008 section
/// 2.3): a constant block costs its dwords, a root descriptor 2, a table 1
/// and a static sampler 0.
pub(crate) const D3D12_ROOT_DWORDS: u64 = 64;

/// The type of one push-block member (RFC 0008 section 6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Member {
    U32,
    UVec2,
    UVec4,
}

/// Where one root parameter lives in the block, in dwords.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Field {
    /// `count` `u32` constants from dword `at`.
    Constants { at: u32, count: u32 },
    /// A V# (`uvec4`) at dword `at`, a multiple of 4.
    Descriptor { at: u32 },
    /// One `uvec2` address per range, from the even dword `at`.
    Table { at: u32, ranges: Vec<TableRange> },
    /// (RFC 0013 VH1) A heap root: a V#-shaped `uvec4` at dword `at`, a
    /// multiple of 4, holding the heap's address and its size in bytes. It is
    /// written by `set_descriptor_heaps` and by every pipeline bind, never by
    /// a `set_root_*` call.
    Heap { at: u32, class: HeapClass },
}

/// Which of the two heaps a heap root names (RFC 0013 section 9.2): a
/// `Sampler` heap is the sampler heap, every other kind the resource heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeapClass {
    Resource,
    Sampler,
}

impl HeapClass {
    /// The class a heap of `kind` is bound as.
    pub(crate) fn of(kind: DescriptorKind) -> Self {
        if kind.is_sampler() {
            HeapClass::Sampler
        } else {
            HeapClass::Resource
        }
    }
}

/// A heap `set_descriptor_heaps` named, as the field of its class holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapRef {
    pub(crate) id: DescriptorHeapId,
    /// The heap's own device address.
    pub(crate) address: u64,
    /// `count * stride`, which `check_heap_ref` keeps within `u32` and the
    /// 48-bit address rule.
    pub(crate) size: u32,
}

/// The two heaps a list has set, by class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapPair {
    pub(crate) resource: Option<HeapRef>,
    pub(crate) sampler: Option<HeapRef>,
}

impl HeapPair {
    fn of(&self, class: HeapClass) -> Option<HeapRef> {
        match class {
            HeapClass::Resource => self.resource,
            HeapClass::Sampler => self.sampler,
        }
    }
}

/// (RFC 0013 section 9.2) The pair `set_descriptor_heaps` stores for `heaps`,
/// each described by `describe` (its kind, its shader visibility, its
/// address and its size in bytes, or `InvalidHandle` for a heap that is not
/// alive). Rows, in order: every heap alive and shader visible (in slice
/// order), two heaps of one class, then the 48-bit rule for each. An empty
/// slice is the empty pair, which unsets both.
pub(crate) fn heap_pair(
    heaps: &[DescriptorHeapId],
    mut describe: impl FnMut(DescriptorHeapId) -> GpuResult<(DescriptorKind, bool, u64, u64)>,
) -> GpuResult<HeapPair> {
    let mut pair = HeapPair::default();
    let mut described = Vec::with_capacity(heaps.len());
    for &id in heaps {
        let (kind, visible, address, bytes) = describe(id)?;
        if !visible {
            return Err(GpuError::InvalidArgument(
                "descriptor heap is not shader visible",
            ));
        }
        described.push((id, HeapClass::of(kind), address, bytes));
    }
    for (index, (_, class, ..)) in described.iter().enumerate() {
        if described[..index].iter().any(|(_, seen, ..)| seen == class) {
            return Err(GpuError::InvalidArgument("descriptor heaps of one kind"));
        }
    }
    for (id, class, address, bytes) in described {
        // A heap is at most `MAX_HEAP_SLOTS` (2^22) slots of 32 bytes (RFC
        // 0013 section 17.1), so the size fits a `u32`; the address and the
        // whole heap must fit within one canonical 48-bit half.
        match u32::try_from(bytes) {
            Ok(size)
                if gantry_host_api::descriptor::BufferView::is_canonical_48bit_range(
                    address, bytes,
                ) =>
            {
                let heap = Some(HeapRef { id, address, size });
                match class {
                    HeapClass::Resource => pair.resource = heap,
                    HeapClass::Sampler => pair.sampler = heap,
                }
            }
            _ => return Err(GpuError::Unsupported("buffer address above 48 bits")),
        }
    }
    Ok(pair)
}

/// A root signature's push-constant block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RootLayout {
    /// One field per root parameter, in parameter order.
    pub(crate) fields: Vec<Field>,
    /// The dword of the S# table address, when there are static samplers.
    pub(crate) sampler_table: Option<u32>,
    /// The block's size in dwords; padding included, possibly 0.
    pub(crate) dwords: u32,
}

impl RootLayout {
    /// The block's size in dwords as pushed: at least one, because a
    /// push-constant range cannot be empty (section 6.3).
    pub(crate) fn push_dwords(&self) -> u32 {
        self.dwords.max(1)
    }

    /// The members a module's push block must declare, as `(byte offset,
    /// type)` in offset order. Padding has no member; an empty layout is one
    /// `u32` at offset 0.
    pub(crate) fn members(&self) -> Vec<(u32, Member)> {
        let mut members = Vec::new();
        for field in &self.fields {
            match field {
                Field::Constants { at, count } => {
                    members.extend((*at..at + count).map(|dword| (4 * dword, Member::U32)));
                }
                Field::Descriptor { at } | Field::Heap { at, .. } => {
                    members.push((4 * at, Member::UVec4));
                }
                Field::Table { at, ranges } => {
                    members.extend(
                        (0..ranges.len() as u32).map(|i| (4 * (at + 2 * i), Member::UVec2)),
                    );
                }
            }
        }
        if let Some(at) = self.sampler_table {
            members.push((4 * at, Member::UVec2));
        }
        if members.is_empty() {
            members.push((0, Member::U32));
        }
        members
    }
}

/// A register class (RFC 0008 section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    B,
    T,
    U,
    S,
}

fn class(kind: DescriptorKind) -> GpuResult<Class> {
    match kind {
        DescriptorKind::ConstantBufferView => Ok(Class::B),
        DescriptorKind::ShaderResourceView => Ok(Class::T),
        DescriptorKind::UnorderedAccessView => Ok(Class::U),
        DescriptorKind::Sampler => Ok(Class::S),
        _ => Err(GpuError::Unsupported("descriptor kind")),
    }
}

/// One register range: class, space, first register and one past the last.
type Registers = (Class, u32, u64, u64);

fn one_register(class: Class, space: u32, register: u32) -> Registers {
    (class, space, u64::from(register), u64::from(register) + 1)
}

fn align(at: u64, to: u64) -> u64 {
    at.div_ceil(to) * to
}

/// The field list of `desc`, or the first refusal RFC 0008 section 7.3 names,
/// in its order. `max_push_dwords` is `maxPushConstantsSize / 4`.
pub(crate) fn root_layout(
    desc: &RootSignatureDesc<'_>,
    max_push_dwords: u32,
) -> GpuResult<RootLayout> {
    let samplers: Vec<(u32, u32)> = desc
        .static_samplers
        .iter()
        .map(|sampler| (sampler.register_space, sampler.shader_register))
        .collect();
    root_layout_of(desc.parameters, &samplers, max_push_dwords)
}

/// [`root_layout`] for a [`RootSignatureDescEx`] (RFC 0012): the layout
/// depends on a static sampler's register alone, so both descriptions share
/// every row and their order.
pub(crate) fn root_layout_ex(
    desc: &RootSignatureDescEx<'_>,
    max_push_dwords: u32,
) -> GpuResult<RootLayout> {
    let samplers: Vec<(u32, u32)> = desc
        .static_samplers
        .iter()
        .map(|sampler| (sampler.register_space, sampler.shader_register))
        .collect();
    root_layout_of(desc.parameters, &samplers, max_push_dwords)
}

/// One parameter's field before the block's size is known.
enum Placed {
    Constants(u32),
    Descriptor,
    Table(Vec<TableRange>),
    Heap(HeapClass),
}

/// The shared body: `static_samplers` is each one's `(space, register)`.
fn root_layout_of(
    parameters: &[RootParameter<'_>],
    static_samplers: &[(u32, u32)],
    max_push_dwords: u32,
) -> GpuResult<RootLayout> {
    let mut registers: Vec<Registers> = Vec::new();
    let mut fields = Vec::with_capacity(parameters.len());
    let (mut at, mut cost) = (0u64, 0u64);
    // Each parameter's own rows, in `MockHost`'s loop order.
    for parameter in parameters {
        match *parameter {
            RootParameter::Constants {
                shader_register,
                register_space,
                dword_count,
            } => {
                if dword_count == 0 || u64::from(dword_count) > D3D12_ROOT_DWORDS {
                    return Err(GpuError::InvalidArgument("root constants size"));
                }
                registers.push(one_register(Class::B, register_space, shader_register));
                cost += u64::from(dword_count);
                fields.push((at, Placed::Constants(dword_count)));
                at += u64::from(dword_count);
            }
            RootParameter::Cbv {
                shader_register,
                register_space,
            }
            | RootParameter::Srv {
                shader_register,
                register_space,
            }
            | RootParameter::Uav {
                shader_register,
                register_space,
            } => {
                let class = match *parameter {
                    RootParameter::Cbv { .. } => Class::B,
                    RootParameter::Srv { .. } => Class::T,
                    _ => Class::U,
                };
                registers.push(one_register(class, register_space, shader_register));
                cost += 2;
                at = align(at, 4);
                fields.push((at, Placed::Descriptor));
                at += 4;
            }
            RootParameter::Table {
                shader_register,
                register_space,
                ranges,
            } => {
                if ranges.is_empty() || ranges.iter().any(|range| range.count == 0) {
                    return Err(GpuError::InvalidArgument("empty descriptor table"));
                }
                let classes = ranges
                    .iter()
                    .map(|range| class(range.kind))
                    .collect::<GpuResult<Vec<_>>>()?;
                let samplers = classes.contains(&Class::S);
                if samplers && classes.iter().any(|&class| class != Class::S) {
                    return Err(GpuError::Unsupported(
                        "descriptor table mixes samplers and views",
                    ));
                }
                // Ranges of one class run on from the table's register.
                let mut next = [0u64; 4];
                for (range, class) in ranges.iter().zip(classes) {
                    let first = u64::from(shader_register) + next[class as usize];
                    let end = first + u64::from(range.count);
                    if end - 1 > u64::from(u32::MAX) {
                        return Err(GpuError::InvalidArgument("root register range"));
                    }
                    registers.push((class, register_space, first, end));
                    next[class as usize] += u64::from(range.count);
                }
                cost += 1;
                at = align(at, 2);
                fields.push((at, Placed::Table(ranges.to_vec())));
                at += 2 * ranges.len() as u64;
            }
            // (RFC 0013 VH1) A heap root has no register and costs no D3D12
            // dwords (it is a root-signature flag there, section 9.4); the
            // block holds a V#-shaped `uvec4` for it, on a multiple of 4.
            RootParameter::ResourceHeap | RootParameter::SamplerHeap => {
                let class = match *parameter {
                    RootParameter::ResourceHeap => HeapClass::Resource,
                    _ => HeapClass::Sampler,
                };
                at = align(at, 4);
                fields.push((at, Placed::Heap(class)));
                at += 4;
            }
            _ => return Err(GpuError::Unsupported("root parameter")),
        }
    }
    // (RFC 0013 section 14) A second heap root of one kind, ahead of the
    // signature-wide rows.
    RootParameter::check_heap_roots(parameters)?;
    // Each static sampler's register. One register never passes `u32::MAX`.
    for &(register_space, shader_register) in static_samplers {
        registers.push(one_register(Class::S, register_space, shader_register));
    }
    // The rows that span the signature.
    if overlaps(&mut registers) {
        return Err(GpuError::InvalidArgument("root register overlap"));
    }
    if cost > D3D12_ROOT_DWORDS {
        return Err(GpuError::Unsupported("root signature exceeds 64 dwords"));
    }
    let sampler_table = if static_samplers.is_empty() {
        None
    } else {
        at = align(at, 2);
        at += 2;
        Some(at - 2)
    };
    // VkHost's own row: no spill buffer (section 2.4).
    if at > u64::from(max_push_dwords) {
        return Err(GpuError::Unsupported(
            "root signature exceeds push constants",
        ));
    }
    // Every offset is below the block size, which fits a `u32` now.
    let fields = fields
        .into_iter()
        .map(|(at, placed)| {
            let at = at as u32;
            match placed {
                Placed::Constants(count) => Field::Constants { at, count },
                Placed::Table(ranges) => Field::Table { at, ranges },
                Placed::Descriptor => Field::Descriptor { at },
                Placed::Heap(class) => Field::Heap { at, class },
            }
        })
        .collect();
    Ok(RootLayout {
        fields,
        sampler_table: sampler_table.map(|at| at as u32),
        dwords: at as u32,
    })
}

/// Whether two ranges of one class in one space share a register.
fn overlaps(registers: &mut [Registers]) -> bool {
    registers.sort_unstable();
    registers
        .windows(2)
        .any(|pair| pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 && pair[1].2 < pair[0].3)
}

/// VkHost's rows for a static sampler (RFC 0008 section 7.3): the RFC 0005
/// subset a `VkSampler` maps exactly, and the LOD range Vulkan requires.
/// `max_lod_bias` is `maxSamplerLodBias`, and `max_sampler_anisotropy` is
/// `maxSamplerAnisotropy` when `samplerAnisotropy` is enabled (or `1.0` when
/// it is not). `mirror_once` is `samplerMirrorClampToEdge`, which
/// `AddressMode::MirrorOnce` needs on any axis (#274). `reduction` is
/// `Features::sampler_reduction` (RFC 0012 SX2) and `custom_border` is
/// `Features::sampler_custom_border_colors` (SX3).
///
/// (RFC 0012) `desc` is a legacy or an extended description. The shared rows
/// of `SamplerDescEx::check` (P1, P2) run first (`InvalidArgument`), then the
/// two capabilities: a `Min`/`Max` reduction without `reduction` is
/// `Unsupported("sampler reduction")` (P3), and a custom border colour that is
/// not a built-in one (after canonicalisation) without `custom_border` is
/// `Unsupported("sampler custom border colour")` (P4). P5, the count of live
/// custom-colour samplers, belongs to the set that creates them.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_sampler(
    desc: impl Into<SamplerDescEx>,
    max_lod_bias: f32,
    max_sampler_anisotropy: f32,
    mirror_once: bool,
    reduction: bool,
    custom_border: bool,
) -> GpuResult<()> {
    let desc = desc.into();
    desc.check()?;
    check_sampler_rows(
        desc,
        max_lod_bias,
        max_sampler_anisotropy,
        mirror_once,
        reduction,
        custom_border,
    )
}

/// [`check_sampler`] for a `VkHost` device: a comparison sampler
/// (`compareEnable = VK_TRUE`) also needs
/// `VK_KHR_portability_subset::mutableComparisonSamplers` where the extension
/// is advertised.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_sampler_for_device(
    desc: impl Into<SamplerDescEx>,
    max_lod_bias: f32,
    max_sampler_anisotropy: f32,
    mirror_once: bool,
    reduction: bool,
    custom_border: bool,
    mutable_comparison_samplers: bool,
) -> GpuResult<()> {
    let desc = desc.into();
    desc.check()?;
    if desc.compare.is_some() && !mutable_comparison_samplers {
        return Err(GpuError::Unsupported("mutable comparison samplers"));
    }
    check_sampler_rows(
        desc,
        max_lod_bias,
        max_sampler_anisotropy,
        mirror_once,
        reduction,
        custom_border,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_sampler_rows(
    desc: SamplerDescEx,
    max_lod_bias: f32,
    max_sampler_anisotropy: f32,
    mirror_once: bool,
    reduction: bool,
    custom_border: bool,
) -> GpuResult<()> {
    if desc.reduction != SamplerReduction::WeightedAverage && !reduction {
        return Err(GpuError::Unsupported("sampler reduction"));
    }
    if matches!(desc.border.canonical(), SamplerBorder::CustomFloat(_)) && !custom_border {
        return Err(GpuError::Unsupported("sampler custom border colour"));
    }
    let anisotropy_ok = match desc.max_anisotropy {
        0 => false,
        1 => true,
        n => {
            max_sampler_anisotropy > 1.0
                && max_sampler_anisotropy.is_finite()
                && (n as f32) <= max_sampler_anisotropy
        }
    };
    if !anisotropy_ok {
        return Err(GpuError::Unsupported("sampler anisotropy"));
    }
    if !mirror_once
        && [desc.address_u, desc.address_v, desc.address_w].contains(&AddressMode::MirrorOnce)
    {
        return Err(GpuError::Unsupported("sampler mirror once"));
    }
    if !(desc.mip_lod_bias.abs() <= max_lod_bias) {
        return Err(GpuError::Unsupported("sampler lod bias"));
    }
    if !(desc.min_lod <= desc.max_lod) {
        return Err(GpuError::Unsupported("sampler lod range"));
    }
    Ok(())
}

/// (#168) The rows of a sampler slot a caller asks for directly: delegates to
/// [`check_sampler`], so both paths accept the same descriptions.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_slot_sampler(
    desc: impl Into<SamplerDescEx>,
    max_lod_bias: f32,
    max_sampler_anisotropy: f32,
    mirror_once: bool,
    reduction: bool,
    custom_border: bool,
) -> GpuResult<()> {
    check_sampler(
        desc,
        max_lod_bias,
        max_sampler_anisotropy,
        mirror_once,
        reduction,
        custom_border,
    )
}

/// What two sampler descriptions must agree on to share a slot (RFC 0012
/// section 15): the extended description with its border canonicalised. A
/// legacy description and its `from_legacy` form have one key, and so do two
/// colours equal by value; a custom border colour compares by its bits, and
/// every other `f32` by `==`, as the legacy key always did (a NaN never
/// reaches a key: `check_sampler` refuses it first).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplerKey(SamplerDescEx);

impl SamplerKey {
    pub(crate) fn new(desc: impl Into<SamplerDescEx>) -> Self {
        Self(desc.into().canonical())
    }
}

/// (RFC 0012 section 14.2) The samplers with a custom border colour that
/// exist, and the most the device allows at once
/// (`VUID-VkSamplerCreateInfo-None-04012`). A sampler is counted from its
/// creation to its destruction, which is later than the moment its slot is
/// let go: a slot retired against a submission keeps its `VkSampler` until
/// that completes, so this counts what the device counts and not only what a
/// slot holds.
pub(crate) struct CustomBorders<S> {
    live: HashSet<S>,
    max: u32,
}

impl<S: Copy + Eq + Hash> CustomBorders<S> {
    /// An empty count with room for `max` samplers; 0 admits none.
    pub(crate) fn new(max: u32) -> Self {
        Self {
            live: HashSet::new(),
            max,
        }
    }

    /// P5: whether one more custom-colour sampler may be created now.
    pub(crate) fn admit(&self) -> GpuResult<()> {
        if self.live.len() >= self.max as usize {
            return Err(GpuError::Unsupported(
                "custom border colour samplers exhausted",
            ));
        }
        Ok(())
    }

    /// A custom-colour sampler was created.
    pub(crate) fn created(&mut self, sampler: S) {
        self.live.insert(sampler);
    }

    /// A sampler was destroyed (a built-in-colour one is not counted, so this
    /// is a no-op for it).
    pub(crate) fn destroyed(&mut self, sampler: S) {
        self.live.remove(&sampler);
    }

    /// How many are alive.
    pub(crate) fn live(&self) -> usize {
        self.live.len()
    }

    /// The limit.
    pub(crate) fn max(&self) -> u32 {
        self.max
    }
}

/// RFC 0005's sampler array (binding 1) as slots: equal descriptions share
/// one slot and one sampler (RFC 0005 section 4.6), counted per user. Slot 0
/// is the null sentinel and is never handed out.
pub(crate) struct SamplerSlots<S> {
    slots: Vec<Option<(SamplerKey, S, u32)>>,
}

impl<S: Copy> SamplerSlots<S> {
    pub(crate) fn new(count: u32) -> Self {
        Self {
            slots: (0..count).map(|_| None).collect(),
        }
    }

    /// The slot of a sampler equal to `desc`, now shared once more, or a free
    /// slot holding what `create` made for it; `create` gets that slot to
    /// write. Nothing changes when `create` fails.
    pub(crate) fn acquire(
        &mut self,
        desc: impl Into<SamplerDescEx>,
        create: impl FnOnce(u32) -> GpuResult<S>,
    ) -> GpuResult<u32> {
        let key = SamplerKey::new(desc);
        let shared = self
            .slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(found, ..)| *found == key));
        if let Some(index) = shared {
            if let Some((_, _, users)) = &mut self.slots[index] {
                *users += 1;
            }
            return Ok(index as u32);
        }
        let free = self
            .slots
            .iter()
            .skip(1)
            .position(Option::is_none)
            .map(|index| index + 1)
            .ok_or(GpuError::Unsupported("sampler slots exhausted"))?;
        let payload = create(free as u32)?;
        self.slots[free] = Some((key, payload, 1));
        Ok(free as u32)
    }

    /// (#177) One more user of the sampler already in `slot`, which a copied
    /// S# names: the copy keeps the slot its source record holds. False, and
    /// nothing changes, when the slot holds no sampler.
    pub(crate) fn share(&mut self, slot: u32) -> bool {
        match self.slots.get_mut(slot as usize) {
            Some(Some((_, _, users))) => {
                *users += 1;
                true
            }
            _ => false,
        }
    }

    /// One user let `slot` go: the sampler to destroy when it was the last.
    pub(crate) fn release(&mut self, slot: u32) -> Option<S> {
        let entry = self.slots.get_mut(slot as usize)?;
        let (_, payload, users) = entry.as_mut()?;
        *users -= 1;
        if *users > 0 {
            return None;
        }
        let payload = *payload;
        *entry = None;
        Some(payload)
    }

    /// Every sampler still held, for the host's teardown.
    pub(crate) fn drain(&mut self) -> Vec<S> {
        self.slots
            .iter_mut()
            .filter_map(|slot| slot.take().map(|(_, payload, _)| payload))
            .collect()
    }

    /// Every occupied non-zero sampler slot index, for clearing on teardown.
    pub(crate) fn occupied_slots(&self) -> Vec<u32> {
        self.slots
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(index, entry)| entry.is_some().then_some(index as u32))
            .collect()
    }
}

/// One fixed-set descriptor slot that was genuinely freed and must be
/// overwritten with its binding's harmless descriptor before its backing view
/// or sampler is destroyed or the slot is allocated again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ClearedSlot {
    Image(u32),
    StorageImage(u32),
    Sampler(u32),
}

/// One slot of RFC 0005's set that was let go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SetSlot {
    /// An image slot whose view was destroyed.
    Image(u32),
    /// A storage-image slot whose view was destroyed.
    StorageImage(u32),
    /// A sampler slot a caller held.
    Sampler(u32),
    /// (#177) The use of a sampler slot one heap record (an S#) held, let go
    /// when the record is overwritten or its heap destroyed. Record uses are
    /// counted apart from a caller's holds, so a caller's release can never
    /// take a slot a heap record still names.
    Record(u32),
}

/// (#168) RFC 0005's arrays as slots, and the ones let go that a
/// submission may still read.
///
/// - An image slot (binding 0) or storage-image slot (binding 2) belongs to
///   one view: the host takes it the first time the view is asked for one and
///   lets it go when the view (or its texture) is destroyed.
/// - A sampler slot is shared by every equal description ([`SamplerSlots`]),
///   counted once per user: each static sampler of a signature, and each
///   hold a caller took. A caller can only let go of a hold it took, so a
///   stray release never takes a static sampler's slot away.
/// - Slot 0 of each array is the null sentinel and is never handed out.
/// - A slot let go is retired against the host-timeline value of the last
///   submission made before it was let go, and is reused (or its sampler
///   destroyed) only once the timeline reaches that value, so no submission
///   that could read it sees another descriptor there.
pub(crate) struct TextureSlots<S> {
    /// Which image slots are taken; slot 0 is the sentinel, always taken.
    images: Vec<bool>,
    /// Which storage-image slots are taken; slot 0 is the sentinel, always taken.
    storage_images: Vec<bool>,
    samplers: SamplerSlots<S>,
    /// The holds callers took on each sampler slot.
    held: Vec<u32>,
    retired: Vec<(u64, SetSlot)>,
    /// Minimum timeline value present in `retired`, or `u64::MAX` when empty.
    retired_min: u64,
    /// (RFC 0013 section 8.4) The image and storage-image slots released
    /// since the caller last took them with [`take_freed`](Self::take_freed):
    /// every heap record that names one is scrubbed before the slot is
    /// described to anyone else.
    freed: Vec<SetSlot>,
    /// Every binding slot (image, storage image, or sampler whose last user
    /// left) freed by [`due`](Self::due) since the caller last drained them
    /// with [`take_cleared`](Self::take_cleared), to overwrite with each
    /// binding's harmless descriptor before backing Vulkan handles are
    /// destroyed or the slot is reused.
    to_clear: Vec<ClearedSlot>,
}

impl<S: Copy> TextureSlots<S> {
    /// `count` slots in each array.
    #[cfg(test)]
    pub(crate) fn new(count: u32) -> Self {
        Self::with_counts(count, count, count)
    }

    /// (RFC 0013 section 8.3) `images`, `samplers` and `storage_images`
    /// slots, as the set's layout holds: the three arrays have separate
    /// budgets.
    pub(crate) fn with_counts(images: u32, samplers: u32, storage_images: u32) -> Self {
        Self {
            images: (0..images).map(|slot| slot == 0).collect(),
            storage_images: (0..storage_images).map(|slot| slot == 0).collect(),
            samplers: SamplerSlots::new(samplers),
            held: vec![0; samplers as usize],
            retired: Vec::new(),
            retired_min: u64::MAX,
            freed: Vec::new(),
            to_clear: Vec::new(),
        }
    }

    /// The image and storage-image slots released since the last call, in the
    /// order they were: what [`due`](Self::due) gave back to the free lists.
    pub(crate) fn take_freed(&mut self) -> Vec<SetSlot> {
        std::mem::take(&mut self.freed)
    }

    /// Every binding slot genuinely freed by [`due`](Self::due) since the last
    /// call (sampled image, storage image, and sampler slots whose last user
    /// left), in release order, to overwrite with its harmless descriptor.
    pub(crate) fn take_cleared(&mut self) -> Vec<ClearedSlot> {
        std::mem::take(&mut self.to_clear)
    }

    /// Immediately free a non-zero image `slot` that was never exposed to a
    /// submission (error rollback after allocation). Returns whether it was
    /// occupied and therefore needs its descriptor overwritten with harmless.
    pub(crate) fn release_image(&mut self, slot: u32) -> bool {
        if slot == 0 {
            return false;
        }
        match self.images.get_mut(slot as usize) {
            Some(taken) if *taken => {
                *taken = false;
                true
            }
            _ => false,
        }
    }

    /// Immediately free a non-zero storage-image `slot` that was never exposed
    /// to a submission (error rollback after allocation). Returns whether it
    /// was occupied and therefore needs its descriptor overwritten with
    /// harmless.
    pub(crate) fn release_storage_image(&mut self, slot: u32) -> bool {
        if slot == 0 {
            return false;
        }
        match self.storage_images.get_mut(slot as usize) {
            Some(taken) if *taken => {
                *taken = false;
                true
            }
            _ => false,
        }
    }

    /// Every currently occupied non-zero slot across all three bindings, for
    /// clearing on host teardown once the device is idle.
    pub(crate) fn occupied_slots(&self) -> Vec<ClearedSlot> {
        let mut occupied = Vec::new();
        for (index, &taken) in self.images.iter().enumerate().skip(1) {
            if taken {
                occupied.push(ClearedSlot::Image(index as u32));
            }
        }
        for (index, &taken) in self.storage_images.iter().enumerate().skip(1) {
            if taken {
                occupied.push(ClearedSlot::StorageImage(index as u32));
            }
        }
        for slot in self.samplers.occupied_slots() {
            occupied.push(ClearedSlot::Sampler(slot));
        }
        occupied
    }

    /// Occupied `(image, storage_image)` slot counts, including slot 0.
    #[cfg(test)]
    pub(crate) fn used_slots(&self) -> (usize, usize) {
        (
            self.images.iter().filter(|&&used| used).count(),
            self.storage_images.iter().filter(|&&used| used).count(),
        )
    }

    /// A free image slot, which `write` fills with the view's descriptor.
    /// Slots retired at or below `completed` are collected first, destroying
    /// any sampler whose last user that was, so a full array reuses a slot
    /// whose last submission has completed. Nothing changes when `write`
    /// fails.
    pub(crate) fn acquire_image(
        &mut self,
        completed: u64,
        mut destroy: impl FnMut(S),
        write: impl FnOnce(u32) -> GpuResult<()>,
    ) -> GpuResult<u32> {
        for sampler in self.due(completed) {
            destroy(sampler);
        }
        let free = self
            .images
            .iter()
            .position(|&taken| !taken)
            .ok_or(GpuError::Unsupported("image slots exhausted"))?;
        write(free as u32)?;
        self.images[free] = true;
        self.to_clear
            .retain(|&slot| slot != ClearedSlot::Image(free as u32));
        Ok(free as u32)
    }

    /// (#210) A free storage-image slot, which `write` fills with the view's
    /// `STORAGE_IMAGE` descriptor. Slots retired at or below `completed` are
    /// collected first; nothing changes when `write` fails.
    pub(crate) fn acquire_storage_image(
        &mut self,
        completed: u64,
        mut destroy: impl FnMut(S),
        write: impl FnOnce(u32) -> GpuResult<()>,
    ) -> GpuResult<u32> {
        for sampler in self.due(completed) {
            destroy(sampler);
        }
        let free = self
            .storage_images
            .iter()
            .position(|&taken| !taken)
            .ok_or(GpuError::Unsupported("storage slots exhausted"))?;
        write(free as u32)?;
        self.storage_images[free] = true;
        self.to_clear
            .retain(|&slot| slot != ClearedSlot::StorageImage(free as u32));
        Ok(free as u32)
    }

    /// A static sampler's slot ([`SamplerSlots::acquire`]); the signature
    /// lets it go with [`release_sampler`](Self::release_sampler) once its
    /// own retirement has waited for every submission. Slots retired at or
    /// below `completed` are collected first, destroying any sampler whose
    /// last user that was, so a full array does not refuse a signature that
    /// could reuse one.
    pub(crate) fn acquire_sampler(
        &mut self,
        desc: impl Into<SamplerDescEx>,
        completed: u64,
        mut destroy: impl FnMut(S),
        create: impl FnOnce(u32) -> GpuResult<S>,
    ) -> GpuResult<u32> {
        for sampler in self.due(completed) {
            destroy(sampler);
        }
        let slot = self.samplers.acquire(desc, create)?;
        self.to_clear
            .retain(|&cleared| cleared != ClearedSlot::Sampler(slot));
        Ok(slot)
    }

    /// A caller's hold on the slot of a sampler equal to `desc`, shared with
    /// static samplers; [`retire`](Self::retire) lets it go. Slots retired at
    /// or below `completed` are collected and passed to `destroy` before the
    /// allocation, so a hold after a fence wait reuses one instead of finding
    /// a full array, and a failed replacement creation cannot leak the
    /// reclaimed handles.
    pub(crate) fn hold_sampler(
        &mut self,
        desc: impl Into<SamplerDescEx>,
        completed: u64,
        mut destroy: impl FnMut(S),
        create: impl FnOnce(u32) -> GpuResult<S>,
    ) -> GpuResult<u32> {
        for sampler in self.due(completed) {
            destroy(sampler);
        }
        let slot = self.samplers.acquire(desc, create)?;
        self.held[slot as usize] += 1;
        self.to_clear
            .retain(|&cleared| cleared != ClearedSlot::Sampler(slot));
        Ok(slot)
    }

    /// One static sampler let `slot` go: the sampler to destroy when it was
    /// the last user.
    pub(crate) fn release_sampler(&mut self, slot: u32) -> Option<S> {
        self.samplers.release(slot)
    }

    /// (#177) One more heap record names the sampler in `slot`: a copied S#
    /// keeps its source's slot ([`SamplerSlots::share`]). Its heap lets the
    /// use go with [`SetSlot::Record`].
    pub(crate) fn share_sampler(&mut self, slot: u32) -> bool {
        self.samplers.share(slot)
    }

    /// Let `slot` go once the host timeline reaches `value`. The sentinel, an
    /// image slot that is free or already retired, and a sampler slot the
    /// caller holds no hold on are ignored, as a destroy of a stale id is;
    /// returns whether the slot was retired.
    pub(crate) fn retire(&mut self, value: u64, slot: SetSlot) -> bool {
        let taken = match slot {
            SetSlot::Image(index) => {
                index != 0
                    && self.images.get(index as usize) == Some(&true)
                    && !self.retired.iter().any(|&(_, retired)| retired == slot)
            }
            SetSlot::StorageImage(index) => {
                index != 0
                    && self.storage_images.get(index as usize) == Some(&true)
                    && !self.retired.iter().any(|&(_, retired)| retired == slot)
            }
            SetSlot::Sampler(slot) => match self.held.get_mut(slot as usize) {
                Some(held) if *held > 0 => {
                    *held -= 1;
                    true
                }
                _ => false,
            },
            // A heap record's use is let go exactly once, by its heap.
            SetSlot::Record(_) => true,
        };
        if taken {
            self.retired.push((value, slot));
            if value < self.retired_min {
                self.retired_min = value;
            }
        }
        taken
    }

    /// Free every slot retired at or below `completed`, a host-timeline
    /// value the GPU has finished. Returns the samplers whose last user that
    /// was, to destroy.
    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    pub(crate) fn due(&mut self, completed: u64) -> Vec<S> {
        if self.retired.is_empty() || self.retired_min > completed {
            return Vec::new();
        }
        let mut samplers = Vec::new();
        let mut next_min = u64::MAX;
        let mut write = 0;
        for read in 0..self.retired.len() {
            let entry = self.retired[read];
            if entry.0 <= completed {
                match entry.1 {
                    SetSlot::Image(index) => {
                        self.images[index as usize] = false;
                        self.freed.push(entry.1);
                        self.to_clear.push(ClearedSlot::Image(index));
                    }
                    SetSlot::StorageImage(index) => {
                        self.storage_images[index as usize] = false;
                        self.freed.push(entry.1);
                        self.to_clear.push(ClearedSlot::StorageImage(index));
                    }
                    SetSlot::Sampler(slot) | SetSlot::Record(slot) => {
                        if let Some(sampler) = self.samplers.release(slot) {
                            self.to_clear.push(ClearedSlot::Sampler(slot));
                            samplers.push(sampler);
                        }
                    }
                }
            } else {
                if entry.0 < next_min {
                    next_min = entry.0;
                }
                if write != read {
                    self.retired[write] = entry;
                }
                write += 1;
            }
        }
        self.retired.truncate(write);
        self.retired_min = next_min;
        samplers
    }

    /// Every sampler still held, retired or not, for the host's teardown
    /// once the device is idle.
    pub(crate) fn drain(&mut self) -> Vec<S> {
        self.retired.clear();
        self.retired_min = u64::MAX;
        self.to_clear.clear();
        self.held.iter_mut().for_each(|held| *held = 0);
        self.samplers.drain()
    }
}

/// The pipeline a list has bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundPipeline {
    Graphics(GraphicsPipelineId),
    Compute(ComputePipelineId),
}

/// What a list's root bindings are checked against.
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    pub(crate) pipeline: BoundPipeline,
    pub(crate) signature: RootSignatureId,
    pub(crate) layout: Arc<RootLayout>,
    /// (#177) The table parameters `set_descriptor_table` has written since
    /// this signature was bound, one bit per table, in parameter order (see
    /// `table_bit`).
    pub(crate) tables: u64,
    /// (RFC 0013 VH1) The heaps the list has set, which a draw or dispatch
    /// needs for each heap root of the signature. A copy of
    /// [`RootState::heaps`], kept equal by `bind` and `set_heaps`.
    pub(crate) heaps: HeapPair,
}

/// The bit of root parameter `parameter` in [`Bound::tables`]: the position of
/// its table among the signature's tables, so a signature with many
/// zero-cost parameters (heap roots cost no D3D12 dword) can still mark every
/// table: each table costs at least one D3D12 dword and a signature has at
/// most 64, so the ordinal always fits. None for a parameter that is not a
/// table.
fn table_bit(fields: &[Field], parameter: usize) -> u64 {
    if !matches!(fields.get(parameter), Some(Field::Table { .. })) {
        return 0;
    }
    let ordinal = fields[..parameter]
        .iter()
        .filter(|field| matches!(field, Field::Table { .. }))
        .count();
    u32::try_from(ordinal)
        .ok()
        .and_then(|shift| 1u64.checked_shl(shift))
        .unwrap_or(0)
}

impl Bound {
    /// (#177) Whether the signature has a table parameter no
    /// `set_descriptor_table` wrote since it was bound. Its field is still
    /// zero, so a draw or dispatch would read records at address 0; the host
    /// refuses it instead.
    pub(crate) fn unbound_table(&self) -> bool {
        let fields = &self.layout.fields;
        fields.iter().enumerate().any(|(parameter, field)| {
            matches!(field, Field::Table { .. }) && self.tables & table_bit(fields, parameter) == 0
        })
    }

    /// (RFC 0013 section 10.2) Whether the signature has a heap root whose
    /// class has no heap set, so its field is zero. Kept as defense in depth
    /// alongside the emitter's uniform zero-base branch guard (section 7.2):
    /// the draw or dispatch is refused rather than the bind, because D3D12
    /// lets a caller set the heaps after the root signature.
    pub(crate) fn unset_heap(&self) -> bool {
        self.layout.fields.iter().any(
            |field| matches!(field, Field::Heap { class, .. } if self.heaps.of(*class).is_none()),
        )
    }
}

/// Which pipeline bind point's root state is targeted by untyped root calls
/// or currently owns the command buffer's live Vulkan push constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActiveRoot {
    Graphics,
    Compute,
}

/// One list's root state for a recording (RFC 0008 section 7.2).
#[derive(Clone, Debug, Default)]
pub(crate) struct RootState {
    pub(crate) bound: Option<Bound>,
    /// The CPU shadow of the bound signature's block, `push_dwords` long.
    pub(crate) shadow: Vec<u32>,
    /// (RFC 0013 VH1) The heaps `set_descriptor_heaps` set, which a pipeline
    /// bind and a heap change write into the heap fields. Cleared with the
    /// rest of the state by `begin_command_list` and `reset_command_list`.
    pub(crate) heaps: HeapPair,
}

/// The shadow dwords one root call wrote, which the host pushes as they are.
pub(crate) type Written = Range<usize>;

impl RootState {
    /// Clear bindings, heaps, and shadow while retaining the shadow allocation.
    pub(crate) fn clear(&mut self) {
        self.bound = None;
        self.shadow.clear();
        self.heaps = HeapPair::default();
    }

    /// A pipeline on `signature` is bound. A different signature zeroes the
    /// shadow, writes its S# table address (`sampler_table`) and forgets
    /// which tables were written; the same one keeps every field. Returns the
    /// whole shadow, which the host pushes.
    pub(crate) fn bind(
        &mut self,
        pipeline: BoundPipeline,
        signature: RootSignatureId,
        layout: Arc<RootLayout>,
        sampler_table: u64,
    ) -> Written {
        let kept = self
            .bound
            .as_ref()
            .filter(|bound| bound.signature == signature)
            .map(|bound| bound.tables);
        if kept.is_none() {
            self.shadow.clear();
            self.shadow.resize(layout.push_dwords() as usize, 0);
            if let Some(at) = layout.sampler_table {
                let at = at as usize;
                self.shadow[at] = sampler_table as u32;
                self.shadow[at + 1] = (sampler_table >> 32) as u32;
            }
        }
        self.bound = Some(Bound {
            pipeline,
            signature,
            layout,
            tables: kept.unwrap_or(0),
            heaps: self.heaps,
        });
        // (RFC 0013 section 10.2) A bind of the same signature keeps the
        // caller's other root arguments and still rewrites the heap fields,
        // so a re-bind after a heap switch picks up the new heap.
        self.write_heap_fields();
        0..self.shadow.len()
    }

    /// Write every heap field of the bound signature from `heaps`: the
    /// heap's address (low dword, then bits 47:32 with a zero stride), its
    /// size in bytes and a zero word, or four zeros when its class has no
    /// heap (RFC 0013 section 6.2).
    fn write_heap_fields(&mut self) {
        let Some(bound) = &self.bound else {
            return;
        };
        for field in &bound.layout.fields {
            if let Field::Heap { at, class } = field {
                let at = *at as usize;
                let words = self.heaps.of(*class).map_or([0; 4], |heap| {
                    [
                        heap.address as u32,
                        (heap.address >> 32) as u32 & 0xFFFF,
                        heap.size,
                        0,
                    ]
                });
                self.shadow[at..at + 4].copy_from_slice(&words);
            }
        }
    }

    /// `set_descriptor_heaps` after the list checks and [`heap_pair`]: the
    /// pair replaces the previous one, and each heap field of the bound
    /// signature is rewritten. Returns the span of shadow dwords the host
    /// pushes (from the first heap field to the end of the last; the dwords
    /// between them equal what is already pushed), or `None` when no pipeline
    /// is bound or its signature has no heap root.
    pub(crate) fn set_heaps(&mut self, pair: HeapPair) -> Option<Written> {
        self.heaps = pair;
        let bound = self.bound.as_mut()?;
        bound.heaps = pair;
        let mut span: Option<Written> = None;
        for field in &bound.layout.fields {
            if let Field::Heap { at, .. } = field {
                let range = *at as usize..*at as usize + 4;
                span = Some(match span {
                    None => range,
                    Some(seen) => seen.start.min(range.start)..seen.end.max(range.end),
                });
            }
        }
        self.write_heap_fields();
        span
    }

    /// The bound signature's field for `parameter`.
    fn field(&self, parameter: u32) -> GpuResult<&Field> {
        let bound = self
            .bound
            .as_ref()
            .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
        bound
            .layout
            .fields
            .get(parameter as usize)
            .ok_or(GpuError::InvalidArgument("root parameter does not exist"))
    }

    /// `set_root_constants` after the list checks: `MockHost`'s rows, then
    /// the write. `max_dwords` is `Features::max_root_constants_dwords`.
    pub(crate) fn constants(
        &mut self,
        constants: RootConstants<'_>,
        max_dwords: u32,
    ) -> GpuResult<Written> {
        if constants.data.len() > max_dwords as usize {
            return Err(GpuError::OutOfRange);
        }
        let at = match *self.field(constants.parameter)? {
            Field::Constants { at, count } if constants.data.len() <= count as usize => at,
            Field::Constants { .. } => {
                return Err(GpuError::InvalidArgument(
                    "root constants exceed the signature",
                ))
            }
            _ => return Err(GpuError::InvalidArgument("root parameter kind mismatch")),
        };
        // A shorter `data` writes a prefix (section 2.1).
        let range = at as usize..at as usize + constants.data.len();
        self.shadow[range.clone()].copy_from_slice(constants.data);
        Ok(range)
    }

    /// `set_root_descriptor` after the list checks: `MockHost`'s rows,
    /// VkHost's V# rows, then the four V# words (section 2.1).
    pub(crate) fn descriptor(&mut self, descriptor: RootDescriptor) -> GpuResult<Written> {
        if descriptor.size == 0 {
            return Err(GpuError::InvalidArgument("empty root descriptor"));
        }
        let at = match *self.field(descriptor.parameter)? {
            Field::Descriptor { at } => at as usize,
            _ => return Err(GpuError::InvalidArgument("root parameter kind mismatch")),
        };
        if descriptor.address % 4 != 0 {
            return Err(GpuError::InvalidArgument("root descriptor alignment"));
        }
        if !gantry_host_api::descriptor::BufferView::is_canonical_48bit_range(
            descriptor.address,
            descriptor.size,
        ) {
            return Err(GpuError::Unsupported("buffer address above 48 bits"));
        }
        let size = u32::try_from(descriptor.size)
            .map_err(|_| GpuError::Unsupported("root descriptor size"))?;
        let words = [
            descriptor.address as u32,
            // Bits 47:32, stride 0.
            (descriptor.address >> 32) as u32 & 0xFFFF,
            size,
            0,
        ];
        self.shadow[at..at + 4].copy_from_slice(&words);
        Ok(at..at + 4)
    }

    /// (#177) `set_descriptor_table` after the list checks, in `MockHost`'s
    /// order: an empty table; with a pipeline bound, the parameter (`"root
    /// parameter does not exist"`, `"root parameter kind mismatch"`) and the
    /// table's shape, each range's heap kind from `kind` (a dead heap is its
    /// `InvalidHandle`) and count against the signature's; then every range
    /// through `resolve`, which runs the heap's rows (bounds, visibility,
    /// unwritten slots, dead views) and answers the range's address. Then
    /// VkHost's row: `"root binding without a pipeline"`, which the mock
    /// does not have. Range `i`'s address goes into the `uvec2` at the
    /// field's dword `at + 2i`, low dword first (RFC 0008 section 2.1), and
    /// the parameter counts as written for the draw check. Nothing changes
    /// when a row refuses.
    pub(crate) fn table(
        &mut self,
        table: DescriptorTable<'_>,
        kind: impl Fn(DescriptorHeapId) -> GpuResult<DescriptorKind>,
        mut resolve: impl FnMut(&DescriptorRange) -> GpuResult<u64>,
    ) -> GpuResult<Written> {
        const MISMATCH: GpuError =
            GpuError::InvalidArgument("descriptor table does not match the signature");
        if table.ranges.is_empty() || table.ranges.iter().any(|range| range.is_empty()) {
            return Err(GpuError::InvalidArgument("empty descriptor table"));
        }
        // With no pipeline the mock has no signature to check against.
        let at = match &self.bound {
            None => None,
            Some(bound) => {
                let (at, declared) = match bound.layout.fields.get(table.parameter as usize) {
                    Some(Field::Table { at, ranges }) => (*at, ranges.as_slice()),
                    Some(_) => {
                        return Err(GpuError::InvalidArgument("root parameter kind mismatch"))
                    }
                    None => return Err(GpuError::InvalidArgument("root parameter does not exist")),
                };
                if declared.len() != table.ranges.len() {
                    return Err(MISMATCH);
                }
                for (range, expected) in table.ranges.iter().zip(declared) {
                    if kind(range.heap)? != expected.kind || range.count != expected.count {
                        return Err(MISMATCH);
                    }
                }
                Some(at as usize)
            }
        };
        const INLINE_RANGES: usize = 8;
        let count = table.ranges.len();
        let mut inline_addresses = [0u64; INLINE_RANGES];
        let mut overflow_addresses = Vec::new();
        let addresses: &[u64] = if count <= INLINE_RANGES {
            for (dst, range) in inline_addresses[..count].iter_mut().zip(table.ranges) {
                *dst = resolve(range)?;
            }
            &inline_addresses[..count]
        } else {
            overflow_addresses.reserve_exact(count);
            for range in table.ranges {
                overflow_addresses.push(resolve(range)?);
            }
            &overflow_addresses
        };
        let (Some(at), Some(bound)) = (at, self.bound.as_mut()) else {
            return Err(GpuError::InvalidArgument("root binding without a pipeline"));
        };
        for (index, &address) in addresses.iter().enumerate() {
            let dword = at + 2 * index;
            self.shadow[dword] = address as u32;
            self.shadow[dword + 1] = (address >> 32) as u32;
        }
        let bit = table_bit(&bound.layout.fields, table.parameter as usize);
        bound.tables |= bit;
        Ok(at..at + 2 * count)
    }
}

/// A root signature: its block, and the static-sampler payload whose table
/// address the block's last field holds.
pub(crate) struct Signature<S> {
    pub(crate) layout: Arc<RootLayout>,
    pub(crate) payload: S,
    /// The S# table's address, or 0 with no static samplers.
    pub(crate) sampler_table: u64,
}

/// A pipeline, the signature it was created on, and a copy of that block: a
/// pipeline keeps working after its signature is destroyed, as on D3D12.
pub(crate) struct Pipeline<P> {
    pub(crate) payload: P,
    pub(crate) signature: RootSignatureId,
    pub(crate) layout: Arc<RootLayout>,
}

/// A payload whose release waits for a submission.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RetiredRoot<S, P> {
    Signature(S),
    Pipeline(P),
}

/// Every root signature and pipeline of one host, and what is retired.
pub(crate) struct Roots<S, P> {
    pub(crate) signatures: Registry<RootSignatureTag, Signature<S>>,
    pub(crate) graphics: Registry<GraphicsPipelineTag, Pipeline<P>>,
    pub(crate) compute: Registry<ComputePipelineTag, Pipeline<P>>,
    retired: Vec<(u64, RetiredRoot<S, P>)>,
    /// Minimum timeline value present in `retired`, or `u64::MAX` when empty.
    retired_min: u64,
}

impl<S, P> Roots<S, P> {
    pub(crate) fn new() -> Self {
        Self {
            signatures: Registry::new(),
            graphics: Registry::new(),
            compute: Registry::new(),
            retired: Vec::new(),
            retired_min: u64::MAX,
        }
    }

    /// The pipeline a list bound.
    pub(crate) fn pipeline(&self, bound: BoundPipeline) -> GpuResult<&Pipeline<P>> {
        match bound {
            BoundPipeline::Graphics(id) => self.graphics.get(id),
            BoundPipeline::Compute(id) => self.compute.get(id),
        }
    }

    /// Release `item` now when the last submission (`last`, the host
    /// timeline's latest value) has `completed`, else retire it against
    /// `last`: any submission so far may have recorded it, and a list that
    /// recorded it and was not submitted answers `InvalidHandle` from now on.
    fn retire(
        &mut self,
        item: RetiredRoot<S, P>,
        last: u64,
        completed: u64,
    ) -> Option<RetiredRoot<S, P>> {
        if last > completed {
            self.retired.push((last, item));
            if last < self.retired_min {
                self.retired_min = last;
            }
            None
        } else {
            Some(item)
        }
    }

    pub(crate) fn destroy_signature(
        &mut self,
        id: RootSignatureId,
        last: u64,
        completed: u64,
    ) -> Option<RetiredRoot<S, P>> {
        let signature = self.signatures.remove(id)?;
        self.retire(RetiredRoot::Signature(signature.payload), last, completed)
    }

    pub(crate) fn destroy_graphics(
        &mut self,
        id: GraphicsPipelineId,
        last: u64,
        completed: u64,
    ) -> Option<RetiredRoot<S, P>> {
        let pipeline = self.graphics.remove(id)?;
        self.retire(RetiredRoot::Pipeline(pipeline.payload), last, completed)
    }

    pub(crate) fn destroy_compute(
        &mut self,
        id: ComputePipelineId,
        last: u64,
        completed: u64,
    ) -> Option<RetiredRoot<S, P>> {
        let pipeline = self.compute.remove(id)?;
        self.retire(RetiredRoot::Pipeline(pipeline.payload), last, completed)
    }

    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Every retired payload whose submission is at or below `completed`.
    pub(crate) fn due(&mut self, completed: u64) -> Vec<RetiredRoot<S, P>> {
        if self.retired.is_empty() || self.retired_min > completed {
            return Vec::new();
        }
        let mut due = Vec::new();
        let mut next_min = u64::MAX;
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].0 <= completed {
                due.push(self.retired.swap_remove(i).1);
            } else {
                next_min = next_min.min(self.retired[i].0);
                i += 1;
            }
        }
        self.retired_min = next_min;
        due
    }

    /// Every payload still held, live or retired, for the host's teardown.
    pub(crate) fn drain(&mut self) -> Vec<RetiredRoot<S, P>> {
        self.retired_min = u64::MAX;
        let mut all: Vec<_> = self.retired.drain(..).map(|(_, item)| item).collect();
        all.extend(
            self.graphics
                .drain()
                .map(|p| RetiredRoot::Pipeline(p.payload)),
        );
        all.extend(
            self.compute
                .drain()
                .map(|p| RetiredRoot::Pipeline(p.payload)),
        );
        all.extend(
            self.signatures
                .drain()
                .map(|s| RetiredRoot::Signature(s.payload)),
        );
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_writes_inline_and_overflow_ranges_atomically() {
        for count in [8usize, 10usize] {
            let table_ranges: Vec<TableRange> = (0..count)
                .map(|_| TableRange::new(DescriptorKind::ShaderResourceView, 1))
                .collect();
            let params = [RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            }];
            let desc = RootSignatureDesc::new(&params);
            let layout = Arc::new(root_layout(&desc, 64).unwrap());
            let mut state = RootState::default();
            let sig = RootSignatureId::new(1, 0);
            let pipe = BoundPipeline::Compute(ComputePipelineId::new(1, 0));
            state.bind(pipe, sig, layout, 0);

            let heap = DescriptorHeapId::new(1, 0);
            let ranges: Vec<DescriptorRange> = (0..count)
                .map(|i| DescriptorRange::new(heap, i as u32, 1))
                .collect();
            let table = DescriptorTable::new(0, &ranges);

            // Fail on the last range: shadow and `tables` bitmask stay untouched.
            let fail_at = (count - 1) as u32;
            let err = state.table(
                table,
                |_| Ok(DescriptorKind::ShaderResourceView),
                |range| {
                    if range.first == fail_at {
                        Err(GpuError::InvalidHandle)
                    } else {
                        Ok(0x1_0000_0000 + u64::from(range.first) * 32)
                    }
                },
            );
            assert_eq!(err, Err(GpuError::InvalidHandle));
            assert!(state.shadow.iter().all(|&word| word == 0));
            assert_eq!(state.bound.as_ref().unwrap().tables, 0);

            // Succeed: every `uvec2` slot matches little-endian low/high words.
            let written = state
                .table(
                    table,
                    |_| Ok(DescriptorKind::ShaderResourceView),
                    |range| Ok(0x2_0000_0000 + u64::from(range.first) * 64),
                )
                .unwrap();
            assert_eq!(written, 0..count * 2);
            for i in 0..count {
                let expected = 0x2_0000_0000u64 + (i as u64) * 64;
                assert_eq!(state.shadow[2 * i], expected as u32);
                assert_eq!(state.shadow[2 * i + 1], (expected >> 32) as u32);
            }
            assert_eq!(state.bound.as_ref().unwrap().tables, 1);
        }
    }
}
