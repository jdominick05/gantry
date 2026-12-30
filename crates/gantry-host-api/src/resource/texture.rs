use super::buffer::ResourceState;
use super::format::{Format, TextureAspect};
use super::memory::MemoryClass;
use crate::handle::TextureId;

/// The dimensionality of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    /// One-dimensional: `height` and `depth` are 1, `array_layers` may exceed 1.
    D1,
    /// Two-dimensional: `depth` is 1, `array_layers` may exceed 1.
    D2,
    /// Three-dimensional: `array_layers` is 1, `depth` may exceed 1.
    D3,
}

/// How a texture is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsage {
    /// Sampled by a shader through a view.
    pub sampled: bool,
    /// Colour attachment.
    pub render_target: bool,
    /// Depth/stencil attachment.
    pub depth_stencil: bool,
    /// Read and written by a shader through an unordered-access descriptor.
    pub unordered_access: bool,
    /// Source of a copy.
    pub copy_source: bool,
    /// Destination of a copy.
    pub copy_dest: bool,
}

impl TextureUsage {
    /// No usage; a description with no usage is invalid.
    pub const NONE: Self = Self {
        sampled: false,
        render_target: false,
        depth_stencil: false,
        unordered_access: false,
        copy_source: false,
        copy_dest: false,
    };

    /// A sampled texture that can also receive a copy.
    pub const SAMPLED: Self = Self {
        sampled: true,
        copy_source: true,
        copy_dest: true,
        render_target: false,
        depth_stencil: false,
        unordered_access: false,
    };

    /// A colour attachment that can also receive and provide copies.
    pub const RENDER_TARGET: Self = Self {
        render_target: true,
        copy_source: true,
        copy_dest: true,
        sampled: false,
        depth_stencil: false,
        unordered_access: false,
    };

    /// Whether any flag is set.
    pub const fn any(self) -> bool {
        self.sampled
            || self.render_target
            || self.depth_stencil
            || self.unordered_access
            || self.copy_source
            || self.copy_dest
    }
}

/// A texture to create.
///
/// `width`, `height` and `depth` are texels; `height` and `depth` are 1 for
/// [`TextureDimension::D1`], `depth` is 1 for [`TextureDimension::D2`] and
/// `array_layers` is 1 for [`TextureDimension::D3`]. A cube map is a D2 array
/// of six layers and is named as such by [`TextureViewDimension::Cube`], not by
/// the description.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    /// 1D, 2D or 3D.
    pub dimension: TextureDimension,
    /// Texel format.
    pub format: Format,
    /// Width in texels; must be non-zero.
    pub width: u32,
    /// Height in texels; must be non-zero.
    pub height: u32,
    /// Depth in texels; 1 for 2D.
    pub depth: u32,
    /// Mip levels; at least 1.
    pub mip_levels: u32,
    /// Array layers; 1 unless the texture is an array or a cube map.
    pub array_layers: u32,
    /// Sample count: 1 unless multisampled.
    pub sample_count: u32,
    /// How it is used.
    pub usage: TextureUsage,
    /// Where it lives.
    pub memory: MemoryClass,
    /// The state the first barrier must expect it in.
    pub initial_state: ResourceState,
}

impl TextureDesc {
    /// A single-mip, single-layer, single-sample 1D texture.
    pub const fn texture_1d(width: u32, format: Format, usage: TextureUsage) -> Self {
        Self {
            dimension: TextureDimension::D1,
            format,
            width,
            height: 1,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// A single-mip, single-layer, single-sample 2D texture.
    pub const fn texture_2d(width: u32, height: u32, format: Format, usage: TextureUsage) -> Self {
        Self {
            dimension: TextureDimension::D2,
            format,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// A 3D texture.
    pub const fn texture_3d(
        width: u32,
        height: u32,
        depth: u32,
        format: Format,
        usage: TextureUsage,
    ) -> Self {
        Self {
            dimension: TextureDimension::D3,
            format,
            width,
            height,
            depth,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// The same texture with another mip count.
    pub const fn with_mips(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    /// The same texture as an array of `array_layers`.
    pub const fn with_layers(mut self, array_layers: u32) -> Self {
        self.array_layers = array_layers;
        self
    }

    /// The same texture in another memory class.
    pub const fn in_memory(mut self, memory: MemoryClass) -> Self {
        self.memory = memory;
        self
    }

    /// The same texture starting in another state.
    pub const fn starting_in(mut self, state: ResourceState) -> Self {
        self.initial_state = state;
        self
    }

    /// A mip's dimensions, clamped to at least one texel per axis.
    ///
    /// Level 0 is the description; each further level halves every axis,
    /// stopping at 1. `level` at or beyond `mip_levels` still returns the
    /// smallest level rather than panicking, so a caller's range check stays
    /// explicit.
    pub fn mip_extent(&self, level: u32) -> (u32, u32, u32) {
        let shift = level.min(self.mip_levels.saturating_sub(1));
        let scale = |value: u32| value.checked_shr(shift).unwrap_or(0).max(1);
        (scale(self.width), scale(self.height), scale(self.depth))
    }
}

/// The shape a view presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureViewDimension {
    /// A single 1D layer.
    D1,
    /// An array of 1D layers.
    D1Array,
    /// A single 2D layer.
    D2,
    /// An array of 2D layers.
    D2Array,
    /// A 3D view.
    D3,
    /// Six layers as a cube.
    Cube,
    /// A cube array.
    CubeArray,
}

/// What one channel of a sampled read returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentSelect {
    /// The view's red channel.
    Red,
    /// The view's green channel.
    Green,
    /// The view's blue channel.
    Blue,
    /// The view's alpha channel.
    Alpha,
    /// Zero, whatever the texture holds.
    Zero,
    /// One (integer one for an integer format), whatever the texture holds.
    One,
}

/// Which source each channel of a sampled read takes.
///
/// It applies to shader reads only: a view with any mapping but
/// [`ComponentMapping::IDENTITY`] cannot be an attachment or a storage image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComponentMapping {
    /// The source of the red result.
    pub r: ComponentSelect,
    /// The source of the green result.
    pub g: ComponentSelect,
    /// The source of the blue result.
    pub b: ComponentSelect,
    /// The source of the alpha result.
    pub a: ComponentSelect,
}

impl ComponentMapping {
    /// Every channel reads itself.
    pub const IDENTITY: Self = Self {
        r: ComponentSelect::Red,
        g: ComponentSelect::Green,
        b: ComponentSelect::Blue,
        a: ComponentSelect::Alpha,
    };

    /// Whether every channel reads itself.
    pub fn is_identity(self) -> bool {
        self == Self::IDENTITY
    }
}

impl Default for ComponentMapping {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// A view over a texture, or over one swapchain image.
///
/// The view names the format, the mip/layer window and the aspect; descriptors
/// and render passes only ever see a view, never a raw texture. Creating a view
/// over a swapchain [`TextureId`] is allowed and is how a frame renders to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureViewDesc {
    /// The texture (or swapchain image) being viewed.
    pub texture: TextureId,
    /// The view's shape.
    pub dimension: TextureViewDimension,
    /// The view's format; must be compatible with the texture's.
    pub format: Format,
    /// The aspect the view reads or writes.
    pub aspect: TextureAspect,
    /// First mip level.
    pub base_mip: u32,
    /// Number of mip levels in the view.
    pub mip_count: u32,
    /// First array layer.
    pub base_layer: u32,
    /// Number of array layers in the view.
    pub layer_count: u32,
}

impl TextureViewDesc {
    /// Level 0 of layer 0: the whole surface of the usual single-mip,
    /// single-layer texture, and the shape the boot/menu path uses.
    ///
    /// A mipmapped or array texture needs [`TextureViewDesc::with_mips`] or
    /// [`TextureViewDesc::array`]; this constructor never pretends to cover
    /// levels or layers the caller did not name.
    pub const fn level_zero(texture: TextureId, format: Format) -> Self {
        Self {
            texture,
            dimension: TextureViewDimension::D2,
            format,
            aspect: format.aspect(),
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    }

    /// A whole-texture array view: level 0 of every one of `layers` layers.
    pub const fn array(texture: TextureId, format: Format, layers: u32) -> Self {
        Self {
            texture,
            dimension: TextureViewDimension::D2Array,
            format,
            aspect: format.aspect(),
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: layers,
        }
    }

    /// The same view over `mip_count` levels starting at `base_mip`.
    pub const fn with_mips(mut self, base_mip: u32, mip_count: u32) -> Self {
        self.base_mip = base_mip;
        self.mip_count = mip_count;
        self
    }
}

/// One texture subresource window: mip levels and array layers of one aspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubresourceRange {
    /// The aspect the range addresses.
    pub aspect: TextureAspect,
    /// First mip level.
    pub base_mip: u32,
    /// Number of mip levels; at least 1.
    pub mip_count: u32,
    /// First array layer.
    pub base_layer: u32,
    /// Number of array layers; at least 1.
    pub layer_count: u32,
}

impl SubresourceRange {
    /// Exactly one mip and one layer of `aspect`.
    pub const fn single(aspect: TextureAspect) -> Self {
        Self {
            aspect,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    }

    /// Every mip and every layer of `aspect`.
    ///
    /// `mip_count`/`layer_count` are the counts the texture was created with,
    /// not a sentinel: the neutral API never asks a host to interpret a magic
    /// maximum.
    pub const fn whole(aspect: TextureAspect, mip_levels: u32, array_layers: u32) -> Self {
        Self {
            aspect,
            base_mip: 0,
            mip_count: mip_levels,
            base_layer: 0,
            layer_count: array_layers,
        }
    }

    /// The mip window as a half-open range.
    pub const fn mips(&self) -> core::ops::Range<u32> {
        self.base_mip..self.base_mip.saturating_add(self.mip_count)
    }

    /// The layer window as a half-open range.
    pub const fn layers(&self) -> core::ops::Range<u32> {
        self.base_layer..self.base_layer.saturating_add(self.layer_count)
    }
}
