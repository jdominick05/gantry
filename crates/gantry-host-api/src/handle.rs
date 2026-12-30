//! V4: opaque, generational ids for every GPU object.
//!
//! A caller never sees a driver handle. Each object is named by an [`Id`] that
//! carries a slot index and a generation, so a handle to a destroyed buffer
//! cannot be mistaken for the buffer that later reuses its slot: the generation
//! differs and the host returns [`GpuError::InvalidHandle`](crate::GpuError).
//!
//! The ids are not associated types and the trait has no generic methods, which
//! is what keeps [`HostGpu`](crate::HostGpu) object-safe: one
//! `Box<dyn HostGpu>` can hand out buffers, textures, pipelines and swapchains
//! without naming the implementation.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

/// The kind an [`Id`] names.
///
/// This exists for [`Debug`](fmt::Debug) output and for the type system; a
/// host does not implement it for anything of its own.
pub trait Tag: 'static {
    /// The kind's name, used when an id is printed.
    const NAME: &'static str;
}

/// An opaque handle to one GPU object.
///
/// `index` selects the host's slot, `generation` distinguishes successive
/// occupants of that slot. Callers treat both as opaque: they may compare,
/// copy, hash and pass ids, and nothing else. Hosts mint ids with [`Id::new`]
/// and must bump the generation whenever a destroyed slot is reused, so a stale
/// id is rejected instead of silently aliasing its replacement.
///
/// `T` is the marker tag ([`BufferTag`], [`TextureTag`], ...), so a texture id
/// cannot be passed where a buffer id is expected.
pub struct Id<T> {
    index: u32,
    generation: u32,
    // `fn() -> T` keeps the id `Send + Sync + Copy` for every tag without
    // requiring the tag itself to be any of those.
    marker: PhantomData<fn() -> T>,
}

impl<T> Id<T> {
    /// Mint an id. **Hosts only**: a caller cannot derive a live id, and an id
    /// this crate hands to application code is only valid until it is destroyed.
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            marker: PhantomData,
        }
    }

    /// The host's slot index.
    pub const fn index(self) -> u32 {
        self.index
    }

    /// The slot generation this id was minted with.
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Pack the slot index and generation into a `u64`
    /// (`(u64::from(generation) << 32) | u64::from(index)`), matching
    /// [`CallEntry::pipeline`](crate::loss::CallEntry::pipeline).
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Whether `other` names the same slot and generation.
    ///
    /// Hosts use this in place of comparing both accessors; it is the exact
    /// check a stale-handle rejection needs.
    pub const fn is(self, other: Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Clone for Id<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Id<T> {}

impl<T> PartialEq for Id<T> {
    fn eq(&self, other: &Self) -> bool {
        self.is(*other)
    }
}

impl<T> Eq for Id<T> {}

impl<T> PartialOrd for Id<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Id<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.index, self.generation).cmp(&(other.index, other.generation))
    }
}

impl<T> Hash for Id<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T: Tag> fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}v{}", T::NAME, self.index, self.generation)
    }
}

macro_rules! tag {
    ($(#[$meta:meta])* $name:ident, $label:literal) => {
        $(#[$meta])*
        pub struct $name;

        impl Tag for $name {
            const NAME: &'static str = $label;
        }
    };
}

tag!(
    /// Marker for a [`BufferId`].
    BufferTag,
    "buffer"
);
tag!(
    /// Marker for a [`TextureId`].
    TextureTag,
    "texture"
);
tag!(
    /// Marker for a [`TextureViewId`].
    TextureViewTag,
    "texture-view"
);
tag!(
    /// Marker for a [`DescriptorHeapId`].
    DescriptorHeapTag,
    "descriptor-heap"
);
tag!(
    /// Marker for a [`RootSignatureId`].
    RootSignatureTag,
    "root-signature"
);
tag!(
    /// Marker for a [`GraphicsPipelineId`].
    GraphicsPipelineTag,
    "graphics-pipeline"
);
tag!(
    /// Marker for a [`ComputePipelineId`].
    ComputePipelineTag,
    "compute-pipeline"
);
tag!(
    /// Marker for a [`CommandListId`].
    CommandListTag,
    "command-list"
);
tag!(
    /// Marker for a [`FenceId`].
    FenceTag,
    "fence"
);
tag!(
    /// Marker for a [`SwapchainId`].
    SwapchainTag,
    "swapchain"
);
tag!(
    /// Marker for a [`QueryHeapId`].
    QueryHeapTag,
    "query-heap"
);
tag!(
    /// Marker for a [`TilePoolId`].
    TilePoolTag,
    "tile-pool"
);
tag!(
    /// Marker for a [`HeapId`].
    HeapTag,
    "heap"
);

/// A buffer allocated by the host.
pub type BufferId = Id<BufferTag>;
/// A texture allocated by the host.
pub type TextureId = Id<TextureTag>;
/// A view over a texture (or a swapchain image) that descriptors and render
/// passes name.
pub type TextureViewId = Id<TextureViewTag>;
/// A shader-visible or copyable array of descriptors.
pub type DescriptorHeapId = Id<DescriptorHeapTag>;
/// A root signature that pipelines and command lists bind.
pub type RootSignatureId = Id<RootSignatureTag>;
/// A graphics pipeline.
pub type GraphicsPipelineId = Id<GraphicsPipelineTag>;
/// A compute pipeline.
pub type ComputePipelineId = Id<ComputePipelineTag>;
/// A recorded command list.
pub type CommandListId = Id<CommandListTag>;
/// A timeline fence.
pub type FenceId = Id<FenceTag>;
/// A presentation swapchain.
pub type SwapchainId = Id<SwapchainTag>;
/// A heap of occlusion or timestamp queries (RFC 0009).
pub type QueryHeapId = Id<QueryHeapTag>;
/// Memory that backs the tiles of reserved resources (RFC 0009).
pub type TilePoolId = Id<TilePoolTag>;
/// An explicit GPU memory heap for placed and aliased resources (RFC 0021).
pub type HeapId = Id<HeapTag>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn generations_distinguish_a_reused_slot() {
        let first = BufferId::new(3, 1);
        let second = BufferId::new(3, 2);
        assert_eq!(first.index(), second.index());
        assert_ne!(first, second);
        assert!(!first.is(second));
        assert!(first.is(BufferId::new(3, 1)));
    }

    #[test]
    fn ids_are_small_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BufferId>();
        assert_send_sync::<SwapchainId>();
        assert_eq!(
            core::mem::size_of::<BufferId>(),
            core::mem::size_of::<u64>()
        );

        let mut set = HashSet::new();
        set.insert(BufferId::new(0, 0));
        set.insert(BufferId::new(0, 1));
        set.insert(BufferId::new(0, 0));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn debug_names_the_kind_and_the_generation() {
        assert_eq!(
            format!("{:?}", TextureViewId::new(7, 4)),
            "texture-view#7v4"
        );
        assert_eq!(format!("{:?}", FenceId::new(0, 0)), "fence#0v0");
    }
}
