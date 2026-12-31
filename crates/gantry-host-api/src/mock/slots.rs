//! The mock's handle registry: slots with generations, one vector per kind.

use super::*;
use crate::handle::{
    BufferTag, CommandListTag, ComputePipelineTag, DescriptorHeapTag, FenceTag,
    GraphicsPipelineTag, Id, RootSignatureTag, SwapchainTag, TextureTag, TextureViewTag,
};

pub(super) struct Slot<T> {
    pub(super) generation: u32,
    pub(super) value: Option<T>,
}

/// Ties each opaque handle tag to the payload the mock stores behind it.
///
/// This is what stops a `TextureViewId` from being looked up in the texture
/// registry (or a `BufferId` in the fence registry): the slot vector's element
/// type must be the payload of the id's tag, so a wrong registry is a compile
/// error rather than a silent lookup in the wrong table.
pub(super) trait SlotKind {
    type Value;
}

impl SlotKind for BufferTag {
    type Value = MockBuffer;
}

impl SlotKind for TextureTag {
    type Value = MockTexture;
}

impl SlotKind for TextureViewTag {
    type Value = MockView;
}

impl SlotKind for DescriptorHeapTag {
    type Value = MockHeap;
}

impl SlotKind for RootSignatureTag {
    type Value = MockSignature;
}

impl SlotKind for GraphicsPipelineTag {
    type Value = MockGraphics;
}

impl SlotKind for ComputePipelineTag {
    type Value = MockCompute;
}

impl SlotKind for CommandListTag {
    type Value = MockList;
}

impl SlotKind for FenceTag {
    type Value = MockFence;
}

impl SlotKind for SwapchainTag {
    type Value = MockSwapchain;
}

pub(super) fn mint<K: SlotKind>(slots: &mut Vec<Slot<K::Value>>, value: K::Value) -> Id<K> {
    if let Some(index) = slots.iter().position(|slot| slot.value.is_none()) {
        let slot = &mut slots[index];
        // Reusing a slot always changes the generation, so the previous
        // occupant's id is rejected. A wrap to 0 after 2^32 reuses is
        // accepted; no test and no boot/menu frame gets close.
        slot.generation = slot.generation.wrapping_add(1);
        slot.value = Some(value);
        Id::new(index as u32, slot.generation)
    } else {
        slots.push(Slot {
            generation: 0,
            value: Some(value),
        });
        Id::new((slots.len() - 1) as u32, 0)
    }
}

pub(super) fn get<'a, K: SlotKind>(
    slots: &'a mut Vec<Slot<K::Value>>,
    id: Id<K>,
) -> GpuResult<&'a mut K::Value> {
    let slot = slots
        .get_mut(id.index() as usize)
        .ok_or(GpuError::InvalidHandle)?;
    if slot.generation != id.generation() {
        return Err(GpuError::InvalidHandle);
    }
    slot.value.as_mut().ok_or(GpuError::InvalidHandle)
}

pub(super) fn release<K: SlotKind>(slots: &mut [Slot<K::Value>], id: Id<K>) -> bool {
    if let Some(slot) = slots.get_mut(id.index() as usize)
        && slot.generation == id.generation()
        && slot.value.is_some()
    {
        slot.value = None;
        return true;
    }
    false
}

pub(super) fn peek<K: SlotKind>(slots: &[Slot<K::Value>], id: Id<K>) -> GpuResult<&K::Value> {
    let slot = slots
        .get(id.index() as usize)
        .ok_or(GpuError::InvalidHandle)?;
    if slot.generation != id.generation() {
        return Err(GpuError::InvalidHandle);
    }
    slot.value.as_ref().ok_or(GpuError::InvalidHandle)
}
