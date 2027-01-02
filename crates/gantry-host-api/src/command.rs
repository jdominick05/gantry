//! V4: everything a command list records - barriers, copies, clears, render
//! passes, pipeline/root bindings, vertex and index buffers, draws and
//! dispatches.
//!
//! A command list is a sequence of POD records; the host decides when it is
//! recorded, and [`HostGpu::submit`](crate::HostGpu::submit) decides when it
//! runs. The types here are only the arguments, so a host can translate them
//! one at a time and the caller can build them on the stack.

use crate::descriptor::DescriptorRange;
use crate::handle::{BufferId, CommandListId, FenceId, TextureId, TextureViewId};
use crate::resource::{GpuAddress, ResourceState, SubresourceRange, TextureAspect};

/// What a command list may contain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommandListKind {
    /// Barriers, copies, clears, render passes and draws.
    Graphics,
    /// Barriers, copies, clears, dispatches and compute state.
    Compute,
    /// Barriers, copies, clears, render passes, draws, dispatches, and both
    /// graphics and compute pipeline/root state on one command list.
    Direct,
    /// Barriers and copies only.
    Copy,
}

impl CommandListKind {
    /// Whether this command list kind may record render passes, draws, and
    /// graphics pipeline or dynamic state.
    pub const fn allows_graphics(self) -> bool {
        matches!(self, Self::Graphics | Self::Direct)
    }

    /// Whether this command list kind may record compute dispatches and bind
    /// compute pipelines.
    pub const fn allows_compute(self) -> bool {
        matches!(self, Self::Compute | Self::Direct)
    }

    /// Whether this command list kind may record clears, root bindings, and
    /// descriptor heap bindings.
    pub const fn allows_clears(self) -> bool {
        !matches!(self, Self::Copy)
    }
}

/// A barrier on one buffer, or on one texture subresource window.
///
/// The target carries its own range: a buffer has no subresources, so the type
/// refuses to pretend it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierTarget {
    /// A whole buffer.
    Buffer(BufferId),
    /// One window of one texture.
    Texture {
        /// The texture.
        texture: TextureId,
        /// The mips and layers the barrier covers.
        subresource: SubresourceRange,
    },
}

/// A transition from one resource state to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Barrier {
    /// What is transitioned.
    pub target: BarrierTarget,
    /// The state the resource is in before the barrier.
    pub before: ResourceState,
    /// The state it is in after the barrier.
    pub after: ResourceState,
}

impl Barrier {
    /// A whole-buffer transition.
    pub const fn buffer(buffer: BufferId, before: ResourceState, after: ResourceState) -> Self {
        Self {
            target: BarrierTarget::Buffer(buffer),
            before,
            after,
        }
    }

    /// A texture transition over `subresource`.
    pub const fn texture(
        texture: TextureId,
        subresource: SubresourceRange,
        before: ResourceState,
        after: ResourceState,
    ) -> Self {
        Self {
            target: BarrierTarget::Texture {
                texture,
                subresource,
            },
            before,
            after,
        }
    }

    /// Whether the barrier changes anything.
    ///
    /// The comparison is on discriminants because a derived `PartialEq` is not
    /// callable from a `const fn`.
    pub const fn is_noop(&self) -> bool {
        self.before as u8 == self.after as u8
    }
}

/// A byte range inside a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferRange {
    /// The buffer.
    pub buffer: BufferId,
    /// The range's first byte.
    pub offset: u64,
    /// The range's length in bytes.
    pub size: u64,
}

impl BufferRange {
    /// A range of `size` bytes starting at `offset`.
    pub const fn new(buffer: BufferId, offset: u64, size: u64) -> Self {
        Self {
            buffer,
            offset,
            size,
        }
    }

    /// The exclusive end offset, saturating instead of wrapping.
    pub const fn end(&self) -> u64 {
        self.offset.saturating_add(self.size)
    }
}

/// A buffer-to-buffer copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferCopy {
    /// The source buffer, offset and length.
    pub src: BufferRange,
    /// The destination buffer and its first byte.
    pub dst_buffer: BufferId,
    /// The destination's first byte.
    pub dst_offset: u64,
}

impl BufferCopy {
    /// Copy `src.size` bytes from `src.buffer` to `dst` at `dst_offset`.
    pub const fn new(src: BufferRange, dst: BufferId, dst_offset: u64) -> Self {
        Self {
            src,
            dst_buffer: dst,
            dst_offset,
        }
    }

    /// The destination range this copy writes.
    pub const fn dst(&self) -> BufferRange {
        BufferRange::new(self.dst_buffer, self.dst_offset, self.src.size)
    }

    /// Whether the source and destination ranges overlap in one buffer.
    ///
    /// Both targets forbid an overlapping buffer copy, so a host refuses one
    /// with [`GpuError::InvalidArgument`](crate::GpuError::InvalidArgument); a
    /// caller moving data inside one buffer uses two non-overlapping copies or
    /// a scratch buffer. An empty copy never overlaps.
    pub const fn overlaps(&self) -> bool {
        if self.src.size == 0 || !self.src.buffer.is(self.dst_buffer) {
            return false;
        }
        let dst = self.dst();
        self.src.offset < dst.end() && dst.offset < self.src.end()
    }
}

/// A whole-texel offset in a texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Offset3 {
    /// X in texels.
    pub x: u32,
    /// Y in texels.
    pub y: u32,
    /// Z in texels.
    pub z: u32,
}

impl Offset3 {
    /// The origin.
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };

    /// An offset at `(x, y, z)`.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }
}

/// A texel extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Extent3 {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth in texels.
    pub depth: u32,
}

impl Extent3 {
    /// A `width x height x depth` extent.
    pub const fn new(width: u32, height: u32, depth: u32) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    /// A `width x height x 1` extent.
    pub const fn texture_2d(width: u32, height: u32) -> Self {
        Self::new(width, height, 1)
    }
}

/// One side of a texture copy: a texture, a subresource window and an offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureSubresource {
    /// The texture.
    pub texture: TextureId,
    /// The mips and layers the copy addresses.
    pub subresource: SubresourceRange,
    /// The first texel.
    pub offset: Offset3,
}

impl TextureSubresource {
    /// The whole of `texture`'s only mip and layer, from the origin.
    pub const fn whole(texture: TextureId, aspect: TextureAspect) -> Self {
        Self {
            texture,
            subresource: SubresourceRange::single(aspect),
            offset: Offset3::ZERO,
        }
    }

    /// The same subresource from another offset.
    pub const fn at(mut self, offset: Offset3) -> Self {
        self.offset = offset;
        self
    }
}

/// A texture-to-texture copy.
///
/// `src.offset` is in source texels (block-aligned when `src` is block-compressed),
/// `dst.offset` is in destination texels (block-aligned when `dst` is
/// block-compressed), and `extent` is always in **source** texels. When
/// copying between a 4×4 block-compressed format and a size-compatible
/// uncompressed format ([`copy_compatible`](crate::resource::copy_compatible)):
///
/// - **Compressed → uncompressed:** `dst` receives
///   `(extent.width.div_ceil(4), extent.height.div_ceil(4), extent.depth)`
///   texels.
/// - **Uncompressed → compressed:** `dst` receives
///   `(extent.width, extent.height, extent.depth)` blocks starting at
///   `(dst.offset.x / 4, dst.offset.y / 4, dst.offset.z)`, admitting partial
///   edge blocks and tail mips (`2×2`, `1×1`) within `dst_mip.div_ceil(4)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureCopy {
    /// The source window.
    pub src: TextureSubresource,
    /// The destination window.
    pub dst: TextureSubresource,
    /// How much is copied from the source offset onwards, in source texels.
    pub extent: Extent3,
}

/// A multisample-to-single-sample colour texture resolve.
///
/// Mirrors [`TextureCopy`], with single-mip source and destination windows of
/// identical layer count and matching colour format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureResolve {
    /// The multisampled source texture, subresource window, and origin offset.
    pub src: TextureSubresource,
    /// The single-sampled destination texture, subresource window, and origin offset.
    pub dst: TextureSubresource,
    /// The texel extent to resolve from `src.offset` into `dst.offset`.
    pub extent: Extent3,
}

impl TextureResolve {
    /// Resolve `extent` texels from `src` into `dst`.
    pub const fn new(src: TextureSubresource, dst: TextureSubresource, extent: Extent3) -> Self {
        Self { src, dst, extent }
    }
}

/// A repeating 32-bit dword fill over a byte range of a buffer.
///
/// `offset` and `size` are explicit byte counts (no sentinel "whole size"):
/// both must be multiples of 4, `size` must be non-zero, and `offset + size`
/// must fit within the destination buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferFill {
    /// The destination buffer.
    pub buffer: BufferId,
    /// First byte to write; must be a multiple of 4.
    pub offset: u64,
    /// Number of bytes to write; must be non-zero and a multiple of 4.
    pub size: u64,
    /// The 32-bit value repeated across the range.
    pub data: u32,
}

impl BufferFill {
    /// Fill `size` bytes of `buffer` starting at `offset` with repeated `data`.
    pub const fn new(buffer: BufferId, offset: u64, size: u64, data: u32) -> Self {
        Self {
            buffer,
            offset,
            size,
            data,
        }
    }

    /// Fill the entire `size` bytes of `buffer` from offset 0 with repeated `data`.
    pub const fn whole(buffer: BufferId, size: u64, data: u32) -> Self {
        Self::new(buffer, 0, size, data)
    }

    /// The exclusive end offset, saturating instead of wrapping.
    pub const fn end(&self) -> u64 {
        self.offset.saturating_add(self.size)
    }
}

/// Exact colour value for [`HostGpu::clear_color_texture`](crate::HostGpu::clear_color_texture).
///
/// Separating float, unsigned-integer, and signed-integer payloads allows
/// integer textures (including `R32Uint` and `R32Sint`) to clear bit-accurately
/// without `f32` precision loss above `2^24`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearColor {
    /// Clear value for float, unorm, snorm, or sRGB colour formats.
    Float([f32; 4]),
    /// Clear value for unsigned integer (`Uint`) colour formats.
    Uint([u32; 4]),
    /// Clear value for signed integer (`Sint`) colour formats.
    Int([i32; 4]),
}

/// A copy between a buffer and a texture.
///
/// [`HostGpu::copy_buffer_to_texture`](crate::HostGpu::copy_buffer_to_texture)
/// reads the rows out of the buffer and writes the texture;
/// [`HostGpu::copy_texture_to_buffer`](crate::HostGpu::copy_texture_to_buffer)
/// reads the texture and writes the rows into the buffer. In both directions
/// `row_pitch` is the byte distance between row starts and `slice_pitch` the
/// distance between depth slices; both must be at least the extent's texel
/// width/area times the format's texel size, and multiples of 512 are what the
/// boot/menu path uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferTextureCopy {
    /// The buffer side.
    pub buffer: BufferId,
    /// The first byte of the buffer side.
    pub buffer_offset: u64,
    /// Bytes between rows.
    pub row_pitch: u32,
    /// Bytes between depth slices.
    pub slice_pitch: u32,
    /// The texture side.
    pub texture: TextureSubresource,
    /// The copied extent.
    pub extent: Extent3,
}

/// Whether an attachment's previous contents are loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LoadOp {
    /// Keep what is there.
    Load,
    /// Replace with the clear value.
    Clear,
    /// Contents are undefined; the GPU may skip the load.
    DontCare,
}

/// Whether an attachment's contents are kept after the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StoreOp {
    /// Write the results back.
    Store,
    /// Results are not needed.
    Discard,
}

/// One colour attachment of a render pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorAttachment {
    /// The attachment's view.
    pub view: TextureViewId,
    /// What happens to the previous contents.
    pub load: LoadOp,
    /// What happens after the pass.
    pub store: StoreOp,
    /// The clear colour, used when `load` is [`LoadOp::Clear`].
    ///
    /// It converts exactly as
    /// [`HostGpu::clear_render_target`](crate::HostGpu::clear_render_target)
    /// documents: for an integer format each component rounds toward zero,
    /// NaN becomes 0 and an out-of-range value or infinity clamps to the
    /// format's range (RFC 0011 section 4.3).
    pub clear: [f32; 4],
}

impl ColorAttachment {
    /// A cleared, stored attachment.
    pub const fn clear(view: TextureViewId, clear: [f32; 4]) -> Self {
        Self {
            view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear,
        }
    }

    /// A loaded, stored attachment.
    pub const fn load(view: TextureViewId) -> Self {
        Self {
            view,
            load: LoadOp::Load,
            store: StoreOp::Store,
            clear: [0.0; 4],
        }
    }
}

/// The depth/stencil attachment of a render pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthAttachment {
    /// The attachment's view.
    pub view: TextureViewId,
    /// What happens to the previous depth.
    pub depth_load: LoadOp,
    /// Whether depth is kept after the pass.
    pub depth_store: StoreOp,
    /// What happens to the previous stencil.
    pub stencil_load: LoadOp,
    /// Whether stencil is kept after the pass.
    pub stencil_store: StoreOp,
    /// The clear depth.
    pub clear_depth: f32,
    /// The clear stencil.
    pub clear_stencil: u8,
    /// Whether depth is read-only in this pass (a depth test without writes).
    pub read_only: bool,
    /// Whether stencil is read-only in this pass. `None` inherits `read_only`;
    /// `Some(flag)` sets stencil independently when
    /// [`Features::separate_depth_stencil_layouts`](crate::device::Features::separate_depth_stencil_layouts)
    /// is supported.
    pub stencil_read_only: Option<bool>,
}

impl DepthAttachment {
    /// A cleared, stored depth attachment with stencil left undefined.
    pub const fn clear(view: TextureViewId, clear_depth: f32) -> Self {
        Self {
            view,
            depth_load: LoadOp::Clear,
            depth_store: StoreOp::Store,
            stencil_load: LoadOp::Clear,
            stencil_store: StoreOp::Discard,
            clear_depth,
            clear_stencil: 0,
            read_only: false,
            stencil_read_only: None,
        }
    }

    /// A read-only depth/stencil attachment (`depth_load: LoadOp::Load`,
    /// `read_only: true`) suitable for concurrent depth testing and shader
    /// sampling. On hosts without separate depth/stencil layouts, `read_only`
    /// makes both depth and stencil planes read-only on combined depth/stencil
    /// formats (`D24UnormS8Uint`, `D32FloatS8Uint`).
    pub const fn read_only(view: TextureViewId) -> Self {
        Self {
            view,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            stencil_load: LoadOp::Load,
            stencil_store: StoreOp::Store,
            clear_depth: 0.0,
            clear_stencil: 0,
            read_only: true,
            stencil_read_only: None,
        }
    }
}

/// A rectangle in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rect {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl Rect {
    /// A `width x height` rectangle at `(x, y)`.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// The exclusive right edge.
    pub const fn right(&self) -> u32 {
        self.x.saturating_add(self.width)
    }

    /// The exclusive bottom edge.
    pub const fn bottom(&self) -> u32 {
        self.y.saturating_add(self.height)
    }
}

/// One render pass over a set of attachments.
///
/// A pass renders to `colors` in order and optionally to `depth`. Dynamic
/// state (viewport, scissor, vertex buffers) is set inside the pass, as it is
/// in every backend this seam serves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassDesc<'a> {
    /// Colour attachments, in pipeline order.
    pub colors: &'a [ColorAttachment],
    /// The depth/stencil attachment, or none.
    pub depth: Option<DepthAttachment>,
    /// The area rendered; `None` means the whole of the first attachment, and
    /// `Some` with a non-empty rectangle is required when the pass has no
    /// attachments.
    pub area: Option<Rect>,
}

impl<'a> RenderPassDesc<'a> {
    /// A colour-only pass.
    pub const fn color(colors: &'a [ColorAttachment]) -> Self {
        Self {
            colors,
            depth: None,
            area: None,
        }
    }

    /// The same pass with a depth attachment.
    pub const fn with_depth(mut self, depth: DepthAttachment) -> Self {
        self.depth = Some(depth);
        self
    }

    /// The same pass over an explicit area.
    pub const fn in_area(mut self, area: Rect) -> Self {
        self.area = Some(area);
        self
    }

    /// Whether the pass renders nothing at all.
    pub const fn is_empty(&self) -> bool {
        self.colors.is_empty() && self.depth.is_none()
    }
}

/// Extended render pass description supporting sparse (`None`) colour
/// attachment holes (`VK_FORMAT_UNDEFINED` / `VK_NULL_HANDLE`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassDescEx<'a> {
    /// Colour attachment slots, in order; `None` leaves a slot unbound.
    pub colors: &'a [Option<ColorAttachment>],
    /// Optional depth/stencil attachment.
    pub depth: Option<DepthAttachment>,
    /// Render area in texels, or `None` for the whole first present attachment;
    /// `Some` with a non-empty rectangle is required when the pass has no
    /// attachments.
    pub area: Option<Rect>,
}

impl<'a> RenderPassDescEx<'a> {
    /// A colour-only extended pass with optional `None` holes.
    pub const fn new(colors: &'a [Option<ColorAttachment>]) -> Self {
        Self {
            colors,
            depth: None,
            area: None,
        }
    }

    /// The same pass with a depth/stencil attachment.
    pub const fn with_depth(mut self, depth: DepthAttachment) -> Self {
        self.depth = Some(depth);
        self
    }

    /// The same pass over an explicit render area.
    pub const fn with_area(mut self, area: Rect) -> Self {
        self.area = Some(area);
        self
    }

    /// Whether every colour slot is `None` and there is no depth attachment.
    pub fn is_empty(&self) -> bool {
        self.colors.iter().all(Option::is_none) && self.depth.is_none()
    }
}

/// A viewport in framebuffer coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// Left edge in pixels.
    pub x: f32,
    /// Top edge in pixels.
    pub y: f32,
    /// Width in pixels.
    pub width: f32,
    /// Height in pixels.
    pub height: f32,
    /// Near depth.
    pub min_depth: f32,
    /// Far depth.
    pub max_depth: f32,
}

impl Viewport {
    /// A `width x height` viewport at `(x, y)` over the full depth range.
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }
}

/// A scissor rectangle in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScissorRect {
    /// Left edge.
    pub x: i32,
    /// Top edge.
    pub y: i32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl ScissorRect {
    /// A `width x height` scissor at `(x, y)`.
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// A vertex buffer bound to a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBufferView {
    /// The buffer.
    pub buffer: BufferId,
    /// The first byte read.
    pub offset: u64,
    /// The byte stride between vertices.
    pub stride: u32,
    /// The number of bytes available from `offset`.
    pub size: u64,
}

/// The index width of an index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    /// 16-bit indices.
    Uint16,
    /// 32-bit indices.
    Uint32,
}

impl IndexFormat {
    /// The index size in bytes.
    pub const fn size(self) -> u32 {
        match self {
            IndexFormat::Uint16 => 2,
            IndexFormat::Uint32 => 4,
        }
    }
}

/// An index buffer bound to the input assembler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexBufferView {
    /// The buffer.
    pub buffer: BufferId,
    /// The first byte read.
    pub offset: u64,
    /// The number of bytes available from `offset`.
    pub size: u64,
    /// The index width.
    pub format: IndexFormat,
}

impl IndexBufferView {
    /// The whole buffer as indices of `format`.
    pub const fn whole(buffer: BufferId, size: u64, format: IndexFormat) -> Self {
        Self {
            buffer,
            offset: 0,
            size,
            format,
        }
    }

    /// How many indices the view covers.
    pub const fn index_count(&self) -> u64 {
        self.size / self.format.size() as u64
    }
}

/// A block of inline root constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootConstants<'a> {
    /// The root parameter index the block belongs to.
    pub parameter: u32,
    /// The words to bind.
    pub data: &'a [u32],
}

impl<'a> RootConstants<'a> {
    /// Bind `data` to root parameter `parameter`.
    pub const fn new(parameter: u32, data: &'a [u32]) -> Self {
        Self { parameter, data }
    }
}

/// A single-buffer root descriptor: a GPU address and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RootDescriptor {
    /// The root parameter index the descriptor belongs to.
    pub parameter: u32,
    /// The first byte's GPU address.
    pub address: u64,
    /// The window's size in bytes.
    pub size: u64,
}

/// A descriptor table bound to a root parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorTable<'a> {
    /// The root parameter index the table belongs to.
    pub parameter: u32,
    /// The heap ranges the table spans, in register order.
    pub ranges: &'a [DescriptorRange],
}

impl<'a> DescriptorTable<'a> {
    /// Bind `ranges` to root parameter `parameter`.
    pub const fn new(parameter: u32, ranges: &'a [DescriptorRange]) -> Self {
        Self { parameter, ranges }
    }
}

/// A non-indexed draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DrawArgs {
    /// Vertices per instance.
    pub vertex_count: u32,
    /// Instances.
    pub instance_count: u32,
    /// First vertex.
    pub first_vertex: u32,
    /// First instance.
    pub first_instance: u32,
}

impl DrawArgs {
    /// One instance of `vertex_count` vertices from vertex 0.
    pub const fn new(vertex_count: u32) -> Self {
        Self {
            vertex_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    }

    /// The same draw over `instance_count` instances.
    pub const fn instances(mut self, instance_count: u32) -> Self {
        self.instance_count = instance_count;
        self
    }
}

/// An indexed draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DrawIndexedArgs {
    /// Indices per instance.
    pub index_count: u32,
    /// Instances.
    pub instance_count: u32,
    /// First index.
    pub first_index: u32,
    /// A signed value added to every index.
    pub base_vertex: i32,
    /// First instance.
    pub first_instance: u32,
}

impl DrawIndexedArgs {
    /// One instance of `index_count` indices from index 0.
    pub const fn new(index_count: u32) -> Self {
        Self {
            index_count,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        }
    }
}

/// A compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchArgs {
    /// Thread groups on X.
    pub x: u32,
    /// Thread groups on Y.
    pub y: u32,
    /// Thread groups on Z.
    pub z: u32,
}

impl DispatchArgs {
    /// A `x x y x z` group dispatch.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }
}

/// Where an indirect draw reads its argument records (RFC 0009).
///
/// The records live in GPU memory at `address`, `stride` bytes apart. Each one
/// has the field order of the matching direct call's arguments, as `u32`s
/// (`base_vertex` as `i32`): [`DrawArgs`] for
/// [`HostGpu::draw_indirect`](crate::HostGpu::draw_indirect),
/// [`DrawIndexedArgs`] for
/// [`HostGpu::draw_indexed_indirect`](crate::HostGpu::draw_indexed_indirect),
/// [`DispatchArgs`] for
/// [`HostGpu::draw_mesh_tasks_indirect`](crate::HostGpu::draw_mesh_tasks_indirect)
/// (RFC 0014). Both D3D12-family and Vulkan devices read that layout
/// unchanged.
///
/// Without `count_address` the call executes exactly `count` records. With it,
/// the GPU reads a `u32` there and executes that many, never more than
/// `count`. `address` and `count_address` are 4-byte aligned, and `stride` is a
/// multiple of 4 no smaller than the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectArgs {
    /// The first record's GPU address.
    pub address: GpuAddress,
    /// The records to execute, or the most to execute with `count_address`.
    pub count: u32,
    /// The byte distance between record starts.
    pub stride: u32,
    /// The GPU address of a `u32` record count, or `None` for exactly `count`.
    pub count_address: Option<GpuAddress>,
}

impl IndirectArgs {
    /// The bytes of one [`DrawArgs`] record.
    pub const DRAW_RECORD_BYTES: u32 = 16;
    /// The bytes of one [`DrawIndexedArgs`] record.
    pub const DRAW_INDEXED_RECORD_BYTES: u32 = 20;
    /// The bytes of the one [`DispatchArgs`] record
    /// [`HostGpu::dispatch_indirect`](crate::HostGpu::dispatch_indirect) reads.
    pub const DISPATCH_RECORD_BYTES: u32 = 12;
    /// The bytes of one [`DispatchArgs`] record
    /// [`HostGpu::draw_mesh_tasks_indirect`](crate::HostGpu::draw_mesh_tasks_indirect)
    /// reads: three `u32` (`groupCountX`, `groupCountY`, `groupCountZ`), the
    /// layout of Vulkan's `VkDrawMeshTasksIndirectCommandEXT` and D3D12's
    /// `D3D12_DISPATCH_MESH_ARGUMENTS`.
    pub const MESH_RECORD_BYTES: u32 = 12;

    /// `count` tightly packed [`DrawArgs`] records at `address`.
    pub const fn draws(address: GpuAddress, count: u32) -> Self {
        Self {
            address,
            count,
            stride: Self::DRAW_RECORD_BYTES,
            count_address: None,
        }
    }

    /// `count` tightly packed [`DrawIndexedArgs`] records at `address`.
    pub const fn indexed_draws(address: GpuAddress, count: u32) -> Self {
        Self {
            address,
            count,
            stride: Self::DRAW_INDEXED_RECORD_BYTES,
            count_address: None,
        }
    }

    /// `count` tightly packed [`DispatchArgs`] records at `address`, for
    /// [`HostGpu::draw_mesh_tasks_indirect`](crate::HostGpu::draw_mesh_tasks_indirect).
    pub const fn mesh_draws(address: GpuAddress, count: u32) -> Self {
        Self {
            address,
            count,
            stride: Self::MESH_RECORD_BYTES,
            count_address: None,
        }
    }

    /// `count` indirect compute dispatches at `address`, `stride` bytes apart,
    /// for [`HostGpu::dispatch_indirect_ex`](crate::HostGpu::dispatch_indirect_ex).
    pub const fn dispatches(address: GpuAddress, count: u32, stride: u32) -> Self {
        Self {
            address,
            count,
            stride,
            count_address: None,
        }
    }

    /// The same records `stride` bytes apart.
    pub const fn with_stride(mut self, stride: u32) -> Self {
        self.stride = stride;
        self
    }

    /// The same records, executing the `u32` count at `count_address` and at
    /// most `count`.
    pub const fn counted_by(mut self, count_address: GpuAddress) -> Self {
        self.count_address = Some(count_address);
        self
    }
}

/// A fence value a submission waits for before it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceWait {
    /// The fence to wait on.
    pub fence: FenceId,
    /// The value it must reach.
    pub value: u64,
}

/// A fence value a submission signals when it completes.
///
/// The caller owns the value sequence: a host signals exactly `value` and does
/// not renumber it, so a wait for that value is meaningful.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceSignal {
    /// The fence to signal.
    pub fence: FenceId,
    /// The value to signal.
    pub value: u64,
}

/// One submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SubmitDesc<'a> {
    /// The command lists to run, in order. All must be closed.
    pub command_lists: &'a [CommandListId],
    /// A fence value the submission waits for first.
    pub wait: Option<FenceWait>,
    /// A fence value the submission signals when it completes.
    pub signal: Option<FenceSignal>,
}

impl<'a> SubmitDesc<'a> {
    /// A submission of `command_lists` with no wait and no signal.
    pub const fn new(command_lists: &'a [CommandListId]) -> Self {
        Self {
            command_lists,
            wait: None,
            signal: None,
        }
    }

    /// The same submission waiting for `fence` to reach `value`.
    pub const fn waiting_on(mut self, fence: FenceId, value: u64) -> Self {
        self.wait = Some(FenceWait { fence, value });
        self
    }

    /// The same submission signalling `fence` at `value` when it completes.
    pub const fn signalling(mut self, fence: FenceId, value: u64) -> Self {
        self.signal = Some(FenceSignal { fence, value });
        self
    }

    /// Whether the submission names nothing at all: no command list, no wait
    /// and no signal. A submission of no command lists that waits on or
    /// signals a fence is not empty; it orders the fence against the work
    /// submitted before it.
    pub const fn is_empty(&self) -> bool {
        self.command_lists.is_empty() && self.wait.is_none() && self.signal.is_none()
    }
}

/// A command-buffer range is legal when it is non-empty and inside the buffer.
///
/// Hosts use this for the device-free half of copy validation; the rest (tier
/// limits, alignment) is the host's own.
pub(crate) fn buffer_range_valid(range: &BufferRange, buffer_size: u64) -> bool {
    range.size != 0 && range.end() <= buffer_size
}

/// The reason a recording call returns when the list is not between
/// [`HostGpu::begin_command_list`](crate::HostGpu::begin_command_list) and
/// [`HostGpu::end_command_list`](crate::HostGpu::end_command_list).
pub(crate) const NOT_RECORDING: &str = "command list is not recording";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::Format;

    #[test]
    fn buffer_copies_report_overlap_and_bounds() {
        let a = BufferId::new(0, 0);
        let b = BufferId::new(1, 0);
        let copy = BufferCopy::new(BufferRange::new(a, 4, 16), a, 8);
        assert_eq!(copy.src.end(), 20);
        assert_eq!(copy.dst(), BufferRange::new(a, 8, 16));
        assert!(copy.overlaps());

        // Adjacent, not overlapping.
        let adjacent = BufferCopy::new(BufferRange::new(a, 0, 16), a, 16);
        assert!(!adjacent.overlaps());

        // Different buffers never overlap even at the same offsets.
        let across = BufferCopy::new(BufferRange::new(a, 0, 16), b, 0);
        assert!(!across.overlaps());

        // An empty copy at the very end is legal and never overlaps.
        let empty = BufferCopy::new(BufferRange::new(a, 32, 0), a, 32);
        assert!(!empty.overlaps());

        assert!(buffer_range_valid(&BufferRange::new(a, 0, 32), 32));
        // A zero-size copy is refused by the host, matching "no zero copies"
        // validation, even at a valid offset.
        assert!(!buffer_range_valid(&BufferRange::new(a, 32, 0), 32));
        assert!(!buffer_range_valid(&BufferRange::new(a, 0, 33), 32));
        assert!(!buffer_range_valid(&BufferRange::new(a, 16, 8), 16));
        assert!(!buffer_range_valid(&BufferRange::new(a, 1, 32), 32));
    }

    #[test]
    fn a_submission_naming_a_fence_is_not_empty() {
        let fence = FenceId::new(0, 0);
        let list = CommandListId::new(0, 0);
        assert!(SubmitDesc::new(&[]).is_empty());
        assert!(SubmitDesc::default().is_empty());
        assert!(!SubmitDesc::new(&[list]).is_empty());
        assert!(!SubmitDesc::new(&[]).signalling(fence, 1).is_empty());
        assert!(!SubmitDesc::new(&[]).waiting_on(fence, 0).is_empty());
    }

    #[test]
    fn barriers_carry_the_target_their_kind_needs() {
        let buffer = BufferId::new(2, 1);
        let texture = TextureId::new(3, 0);
        let barrier = Barrier::buffer(
            buffer,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        );
        assert!(!barrier.is_noop());
        assert_eq!(barrier.target, BarrierTarget::Buffer(buffer));

        let range = SubresourceRange::whole(TextureAspect::Color, 2, 6);
        let barrier = Barrier::texture(
            texture,
            range,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        );
        assert_eq!(
            barrier.target,
            BarrierTarget::Texture {
                texture,
                subresource: range
            }
        );
        assert!(Barrier::buffer(buffer, ResourceState::Common, ResourceState::Common).is_noop());
    }

    #[test]
    fn index_views_count_whole_indices() {
        let buffer = BufferId::new(0, 0);
        assert_eq!(IndexFormat::Uint16.size(), 2);
        assert_eq!(IndexFormat::Uint32.size(), 4);
        assert_eq!(
            IndexBufferView::whole(buffer, 64, IndexFormat::Uint32).index_count(),
            16
        );
        // A view whose size is not a multiple of the index width reports the
        // whole indices only, never a partial one.
        assert_eq!(
            IndexBufferView::whole(buffer, 63, IndexFormat::Uint32).index_count(),
            15
        );
        assert_eq!(
            IndexBufferView::whole(buffer, 1, IndexFormat::Uint16).index_count(),
            0
        );
    }

    #[test]
    fn rectangles_saturate_instead_of_wrapping() {
        let rect = Rect::new(3, 4, 5, 6);
        assert_eq!(rect.right(), 8);
        assert_eq!(rect.bottom(), 10);
        let extreme = Rect::new(u32::MAX, u32::MAX, 1, 1);
        assert_eq!(extreme.right(), u32::MAX);
        assert_eq!(extreme.bottom(), u32::MAX);
    }

    #[test]
    fn render_passes_know_whether_they_render() {
        let view = TextureViewId::new(0, 0);
        let colors = [ColorAttachment::clear(view, [0.1, 0.2, 0.3, 1.0])];
        let pass = RenderPassDesc::color(&colors);
        assert!(!pass.is_empty());
        assert_eq!(pass.colors[0].load, LoadOp::Clear);
        assert!(pass.depth.is_none());

        let depth = DepthAttachment::clear(TextureViewId::new(1, 0), 1.0);
        let pass = pass.with_depth(depth);
        assert!(pass.depth.is_some());
        assert_eq!(pass.depth.unwrap().clear_stencil, 0);

        assert!(RenderPassDesc::color(&[]).is_empty());
        assert!(!RenderPassDesc::color(&[]).with_depth(depth).is_empty());
    }

    #[test]
    fn draw_and_dispatch_arguments_have_single_instance_defaults() {
        let draw = DrawArgs::new(36);
        assert_eq!(draw.instance_count, 1);
        assert_eq!(draw.first_vertex, 0);
        assert_eq!(draw.instances(4).instance_count, 4);

        let indexed = DrawIndexedArgs::new(12);
        assert_eq!(indexed.base_vertex, 0);
        assert_eq!(indexed.index_count, 12);

        let dispatch = DispatchArgs::new(4, 2, 1);
        assert_eq!((dispatch.x, dispatch.y, dispatch.z), (4, 2, 1));
    }

    #[test]
    fn indirect_records_have_the_direct_arguments_layout() {
        // One record is the direct call's arguments as dwords, so the sizes
        // are the structs' own.
        assert_eq!(
            IndirectArgs::DRAW_RECORD_BYTES as usize,
            core::mem::size_of::<DrawArgs>()
        );
        assert_eq!(
            IndirectArgs::DRAW_INDEXED_RECORD_BYTES as usize,
            core::mem::size_of::<DrawIndexedArgs>()
        );
        assert_eq!(
            IndirectArgs::DISPATCH_RECORD_BYTES as usize,
            core::mem::size_of::<DispatchArgs>()
        );

        let draws = IndirectArgs::draws(0x1000, 3);
        assert_eq!((draws.address, draws.count, draws.stride), (0x1000, 3, 16));
        assert_eq!(draws.count_address, None);
        assert_eq!(IndirectArgs::indexed_draws(0x2000, 1).stride, 20);

        // A mesh record is the group counts of a direct mesh draw: the
        // `DispatchArgs` fields, three dwords.
        assert_eq!(
            IndirectArgs::MESH_RECORD_BYTES as usize,
            core::mem::size_of::<DispatchArgs>()
        );
        let meshes = IndirectArgs::mesh_draws(0x4000, 5);
        assert_eq!(
            (meshes.address, meshes.count, meshes.stride),
            (0x4000, 5, 12)
        );
        assert_eq!(meshes.count_address, None);
        let padded = meshes.with_stride(16).counted_by(0x5000);
        assert_eq!(
            (padded.stride, padded.count, padded.count_address),
            (16, 5, Some(0x5000))
        );

        // A padded stride and a GPU-written count keep `count` as the cap.
        let counted = draws.with_stride(32).counted_by(0x3000);
        assert_eq!(counted.stride, 32);
        assert_eq!(counted.count_address, Some(0x3000));
        assert_eq!(counted.count, 3);
    }

    #[test]
    fn row_width_in_bytes_follows_the_format() {
        let extent = Extent3::texture_2d(64, 32);
        assert_eq!(Format::R8G8B8A8Unorm.row_bytes(extent.width), Some(256));
        assert_eq!(
            Format::R32G32B32A32Float.row_bytes(extent.width),
            Some(1024)
        );
        // A combined depth/stencil texel is still one addressable texel.
        assert_eq!(Format::D24UnormS8Uint.row_bytes(64), Some(256));
        assert_eq!(Format::D32FloatS8Uint.row_bytes(64), Some(512));
        // A zero-width row is zero bytes, not a panic.
        assert_eq!(Format::R8Unorm.row_bytes(0), Some(0));
    }

    #[test]
    fn extended_pass_read_only_depth_and_dispatches_construct_cleanly() {
        let rt_view = TextureViewId::new(0, 0);
        let ds_view = TextureViewId::new(1, 0);
        let ro = DepthAttachment::read_only(ds_view);
        assert!(ro.read_only);
        assert_eq!(ro.depth_load, LoadOp::Load);
        assert_eq!(ro.stencil_load, LoadOp::Load);

        assert!(RenderPassDescEx::new(&[]).is_empty());
        assert!(RenderPassDescEx::new(&[None, None]).is_empty());
        assert!(!RenderPassDescEx::new(&[None, Some(ColorAttachment::load(rt_view))]).is_empty());
        let depth_only_ex = RenderPassDescEx::new(&[None]).with_depth(ro);
        assert!(!depth_only_ex.is_empty());
        assert_eq!(
            depth_only_ex.with_area(Rect::new(1, 2, 3, 4)).area,
            Some(Rect::new(1, 2, 3, 4))
        );

        let dispatches = IndirectArgs::dispatches(0x6000, 8, 16).counted_by(0x7000);
        assert_eq!(
            (
                dispatches.address,
                dispatches.count,
                dispatches.stride,
                dispatches.count_address
            ),
            (0x6000, 8, 16, Some(0x7000))
        );
    }

    #[test]
    fn resolve_fill_and_clear_color_construct_cleanly() {
        let src = TextureSubresource::whole(TextureId::new(1, 0), TextureAspect::Color);
        let dst = TextureSubresource::whole(TextureId::new(2, 0), TextureAspect::Color)
            .at(Offset3::new(4, 8, 0));
        let ext = Extent3::texture_2d(16, 16);
        let resolve = TextureResolve::new(src, dst, ext);
        assert_eq!(resolve.src, src);
        assert_eq!(resolve.dst, dst);
        assert_eq!(resolve.extent, ext);

        let buf = BufferId::new(3, 1);
        let fill = BufferFill::new(buf, 16, 32, 0xDEAD_BEEF);
        assert_eq!(fill.buffer, buf);
        assert_eq!(fill.offset, 16);
        assert_eq!(fill.size, 32);
        assert_eq!(fill.data, 0xDEAD_BEEF);
        assert_eq!(fill.end(), 48);

        let whole = BufferFill::whole(buf, 64, 0x1234_5678);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.size, 64);
        assert_eq!(whole.end(), 64);

        let saturating = BufferFill::new(buf, u64::MAX - 4, 16, 0);
        assert_eq!(saturating.end(), u64::MAX);

        assert_eq!(
            ClearColor::Float([1.0, 0.5, 0.25, 1.0]),
            ClearColor::Float([1.0, 0.5, 0.25, 1.0])
        );
        assert_ne!(
            ClearColor::Float([1.0, 0.0, 0.0, 1.0]),
            ClearColor::Float([0.0, 0.0, 0.0, 1.0])
        );
        assert_eq!(
            ClearColor::Uint([0x0100_0001, 2, 3, 4]),
            ClearColor::Uint([0x0100_0001, 2, 3, 4])
        );
        assert_ne!(
            ClearColor::Uint([1, 0, 0, 0]),
            ClearColor::Int([1, 0, 0, 0])
        );
        assert_eq!(
            ClearColor::Int([-0x0100_0001, 0, 0, 0]),
            ClearColor::Int([-0x0100_0001, 0, 0, 0])
        );
    }
}
