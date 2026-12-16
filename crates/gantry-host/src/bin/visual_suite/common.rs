//! Shared GFX10.3 assembler helpers, `VkHost` upload/readback plumbing,
//! RGBA sanity assertions, and pure-Rust compressed PNG writer for `visual_suite`.

use std::collections::HashSet;

use anyhow::{anyhow, ensure, Result};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{BufferId, HostGpu, TextureId};
use gfx10_spv::ir::{Program, Reg, Value};

pub const DEADLINE_NS: u64 = 10_000_000_000;
pub const S_ENDPGM: u32 = 0xBF81_0000;
pub const S_BARRIER: u32 = 0xBF8A_0000;
pub const VCC_LO: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC_LO: u8 = 126;

pub struct SceneReport {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub summary: String,
}

pub fn input_of(program: &Program, reg: Reg) -> Result<Value> {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .ok_or_else(|| anyhow!("missing program input {reg:?}"))
}

pub fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

pub fn assert_rgba_sane(name: &str, width: u32, height: u32, rgba: &[u8]) -> Result<usize> {
    let expected = (width as usize) * (height as usize) * 4;
    ensure!(
        rgba.len() == expected,
        "{name}: pixel buffer len {} != expected {expected}",
        rgba.len()
    );
    let mut unique = HashSet::new();
    let mut non_zero_rgb = 0usize;
    for px in rgba.chunks_exact(4) {
        unique.insert([px[0], px[1], px[2], px[3]]);
        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
            non_zero_rgb += 1;
        }
    }
    ensure!(non_zero_rgb > 0, "{name}: rendered image is all black");
    ensure!(
        unique.len() >= 4,
        "{name}: rendered image lacks visual variation (unique colors={})",
        unique.len()
    );
    Ok(unique.len())
}

pub fn create_upload_buffer(gpu: &dyn HostGpu, bytes: &[u8]) -> Result<BufferId> {
    let buf = gpu.create_buffer(
        &BufferDesc::new(
            bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut win = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
    win.write(0, bytes)?;
    gpu.unmap_buffer(win);
    Ok(buf)
}

pub fn create_rgba_render_target(
    gpu: &dyn HostGpu,
    width: u32,
    height: u32,
    unordered_access: bool,
) -> Result<TextureId> {
    Ok(gpu.create_texture(&TextureDesc::texture_2d(
        width,
        height,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: !unordered_access,
            unordered_access,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?)
}

pub fn readback_texture_2d(
    gpu: &dyn HostGpu,
    kind: CommandListKind,
    tex: TextureId,
    state_before: ResourceState,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let row_pitch = width * 4;
    let total_bytes = (row_pitch * height) as u64;
    let readback = gpu.create_buffer(
        &BufferDesc::new(total_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(kind)?;
    let color = SubresourceRange::single(TextureAspect::Color);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex, color, state_before, ResourceState::CopySource),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: color,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(width, height),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut out = vec![0u8; total_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, total_bytes)?;
        win.read(0, &mut out)?;
        gpu.unmap_buffer(win);
    }

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_buffer(readback);
    Ok(out)
}

pub fn upload_texture_2d_mip(
    gpu: &dyn HostGpu,
    tex: TextureId,
    mip: u32,
    width: u32,
    height: u32,
    row_pitch: u32,
    bytes: &[u8],
    final_state: ResourceState,
) -> Result<()> {
    let up = create_upload_buffer(gpu, bytes)?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let sub = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: mip,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            sub,
            ResourceState::Common,
            ResourceState::CopyDest,
        )],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: sub,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(width, height),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            sub,
            ResourceState::CopyDest,
            final_state,
        )],
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_buffer(up);
    Ok(())
}

pub fn create_depth_target(
    gpu: &dyn HostGpu,
    width: u32,
    height: u32,
) -> Result<(TextureId, gantry_host_api::TextureViewId)> {
    let tex = gpu.create_texture(&TextureDesc::texture_2d(
        width,
        height,
        Format::D32Float,
        TextureUsage {
            depth_stencil: true,
            ..TextureUsage::NONE
        },
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: gantry_host_api::resource::TextureViewDimension::D2,
        format: Format::D32Float,
        aspect: TextureAspect::Depth,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    Ok((tex, view))
}

// ---------------------------------------------------------------------------
// Pure-Rust compressed RGBA PNG encoder (zlib fixed-Huffman DEFLATE)

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1_u32, 0_u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

struct BitWriter {
    bytes: Vec<u8>,
    buf: u32,
    bits: u8,
}

impl BitWriter {
    fn push_lsb(&mut self, val: u32, n: u8) {
        self.buf |= val << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn push_msb(&mut self, code: u32, n: u8) {
        let rev = code.reverse_bits() >> (32 - u32::from(n));
        self.push_lsb(rev, n);
    }

    fn push_fixed_lit(&mut self, sym: u16) {
        match sym {
            0..=143 => self.push_msb(0x30 + u32::from(sym), 8),
            144..=255 => self.push_msb(0x190 + u32::from(sym - 144), 9),
            256..=279 => self.push_msb(u32::from(sym - 256), 7),
            _ => self.push_msb(0xC0 + u32::from(sym - 280), 8),
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.buf as u8);
        }
        self.bytes
    }
}

pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let row_bytes = (width as usize) * 4;
    ensure!(
        rgba.len() == row_bytes * (height as usize),
        "PNG buffer size mismatch"
    );
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    let mut bw = BitWriter {
        bytes: vec![0x78, 0x9C],
        buf: 0,
        bits: 0,
    };
    bw.push_lsb(1, 1);
    bw.push_lsb(1, 2);
    let mut i = 0usize;
    while i < raw.len() {
        let mut best_len = 0usize;
        let mut best_dcode = 0u32;
        for (dist, dcode) in [(1usize, 0u32), (4usize, 3u32)] {
            if i >= dist {
                let mut l = 0usize;
                while l < 10 && i + l < raw.len() && raw[i + l] == raw[i + l - dist] {
                    l += 1;
                }
                if l >= 3 && l > best_len {
                    best_len = l;
                    best_dcode = dcode;
                }
            }
        }
        if best_len >= 3 {
            bw.push_fixed_lit((254 + best_len) as u16);
            bw.push_msb(best_dcode, 5);
            i += best_len;
        } else {
            bw.push_fixed_lit(u16::from(raw[i]));
            i += 1;
        }
    }
    bw.push_fixed_lit(256);
    let mut zlib = bw.finish();
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut push_chunk = |tag: &[u8; 4], payload: &[u8]| {
        png.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend_from_slice(tag);
        png.extend_from_slice(payload);
        png.extend_from_slice(&crc32(&png[start..]).to_be_bytes());
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(b"IHDR", &ihdr);
    push_chunk(b"IDAT", &zlib);
    push_chunk(b"IEND", &[]);
    Ok(png)
}

// ---------------------------------------------------------------------------
// Clean-room GFX10.3 mini assembler

#[derive(Clone, Copy, Debug)]
pub enum Src {
    S(u8),
    V(u8),
    VccLo,
    InlineInt(i8),
    InlineFloat(u8),
    Lit(u32),
}

impl Src {
    pub fn f32_val(val: f32) -> Self {
        let bits = val.to_bits();
        if bits == 0.0_f32.to_bits() {
            Src::InlineInt(0)
        } else if bits == 0.5_f32.to_bits() {
            Src::InlineFloat(240)
        } else if bits == (-0.5_f32).to_bits() {
            Src::InlineFloat(241)
        } else if bits == 1.0_f32.to_bits() {
            Src::InlineFloat(242)
        } else if bits == (-1.0_f32).to_bits() {
            Src::InlineFloat(243)
        } else if bits == 2.0_f32.to_bits() {
            Src::InlineFloat(244)
        } else if bits == (-2.0_f32).to_bits() {
            Src::InlineFloat(245)
        } else if bits == 4.0_f32.to_bits() {
            Src::InlineFloat(246)
        } else if bits == (-4.0_f32).to_bits() {
            Src::InlineFloat(247)
        } else if bits == 0x3E22_F983 {
            Src::InlineFloat(248)
        } else {
            Src::Lit(bits)
        }
    }

    pub fn u32_val(val: u32) -> Self {
        if val <= 64 {
            Src::InlineInt(val as i8)
        } else {
            Src::Lit(val)
        }
    }

    pub fn code(self) -> (u16, Option<u32>) {
        match self {
            Src::S(n) => {
                assert!(n <= 127, "SGPR index out of range: s{n}");
                (u16::from(n), None)
            }
            Src::V(n) => (256 + u16::from(n), None),
            Src::VccLo => (106, None),
            Src::InlineInt(n) => {
                if (0..=64).contains(&n) {
                    (128 + n as u16, None)
                } else if (-16..=-1).contains(&n) {
                    (192 + (-n) as u16, None)
                } else {
                    panic!("inline int out of range: {n}");
                }
            }
            Src::InlineFloat(code) => (u16::from(code), None),
            Src::Lit(bits) => (255, Some(bits)),
        }
    }

    pub fn code8(self) -> (u8, Option<u32>) {
        let (c, lit) = self.code();
        assert!(c <= 255, "8-bit scalar operand expected, got VGPR {c}");
        (c as u8, lit)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Label(usize);

pub struct Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
}

#[allow(dead_code)]
impl Asm {
    pub fn new() -> Self {
        Self {
            words: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, label: Label) {
        assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.words.len());
    }

    pub fn finish(mut self) -> Vec<u32> {
        for (branch_idx, label) in self.fixups {
            let target_idx = self.labels[label.0].expect("unbound branch label");
            let delta = (target_idx as isize) - (branch_idx as isize + 1);
            let simm16 = i16::try_from(delta).expect("branch offset overflow") as u16;
            self.words[branch_idx] = (self.words[branch_idx] & 0xFFFF_0000) | u32::from(simm16);
        }
        self.words
    }

    pub fn emit(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
    }

    pub fn sop1(&mut self, op: u8, sdst: u8, src0: Src) {
        let (c0, lit) = src0.code8();
        let w0 = 0xBE80_0000 | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    pub fn s_mov_b32(&mut self, sdst: u8, src0: Src) {
        self.sop1(0x03, sdst, src0);
    }

    pub fn s_mov_b64_exec(&mut self, ssrc: u8) {
        self.sop1(0x04, EXEC_LO, Src::S(ssrc));
    }

    pub fn s_wqm_b32(&mut self, sdst: u8, src0: Src) {
        self.sop1(0x09, sdst, src0);
    }

    pub fn s_wqm_b64(&mut self, sdst: u8, src0: Src) {
        self.sop1(0x0A, sdst, src0);
    }

    pub fn s_and_saveexec_b64_vcc(&mut self, sdst: u8) {
        self.sop1(0x24, sdst, Src::VccLo);
    }

    pub fn sop2(&mut self, op: u8, sdst: u8, src0: Src, src1: Src) {
        let (c0, lit0) = src0.code8();
        let (c1, lit1) = src1.code8();
        let lit = match (lit0, lit1) {
            (Some(a), Some(b)) => {
                assert_eq!(a, b, "two distinct literals in SOP2");
                Some(a)
            }
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let w0 = 0x8000_0000
            | (u32::from(op) << 23)
            | (u32::from(sdst) << 16)
            | (u32::from(c1) << 8)
            | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    pub fn s_add_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.sop2(0x00, sdst, src0, src1);
    }

    pub fn s_and_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.sop2(0x0E, sdst, src0, src1);
    }

    pub fn s_and_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.sop2(0x0F, sdst, src0, src1);
    }

    pub fn s_andn2_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.sop2(0x15, sdst, src0, src1);
    }

    pub fn s_lshl_b32(&mut self, sdst: u8, src0: Src, shift: u8) {
        self.sop2(0x1E, sdst, src0, Src::InlineInt(shift as i8));
    }

    pub fn s_lshr_b32(&mut self, sdst: u8, src0: Src, shift: u8) {
        self.sop2(0x20, sdst, src0, Src::InlineInt(shift as i8));
    }

    pub fn s_cmp_eq_u32(&mut self, src0: Src, src1: Src) {
        self.sopc(0x06, src0, src1);
    }

    pub fn s_cmp_lt_u32(&mut self, src0: Src, src1: Src) {
        self.sopc(0x0A, src0, src1);
    }

    pub fn sopc(&mut self, op: u8, src0: Src, src1: Src) {
        let (c0, lit0) = src0.code8();
        let (c1, lit1) = src1.code8();
        assert!(lit0.is_none() || lit1.is_none() || lit0 == lit1);
        let w0 = 0xBF00_0000 | (u32::from(op) << 16) | (u32::from(c1) << 8) | u32::from(c0);
        if let Some(l) = lit0.or(lit1) {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    fn branch(&mut self, op_word: u32, target: Label) {
        let idx = self.words.len();
        self.emit(&[op_word]);
        self.fixups.push((idx, target));
    }

    pub fn s_branch(&mut self, target: Label) {
        self.branch(0xBF82_0000, target);
    }

    pub fn s_cbranch_scc0(&mut self, target: Label) {
        self.branch(0xBF84_0000, target);
    }

    pub fn s_cbranch_scc1(&mut self, target: Label) {
        self.branch(0xBF85_0000, target);
    }

    pub fn s_cbranch_execz(&mut self, target: Label) {
        self.branch(0xBF88_0000, target);
    }

    pub fn s_barrier(&mut self) {
        self.emit(&[S_BARRIER]);
    }

    pub fn s_sendmsg_alloc(&mut self) {
        self.emit(&[0xBF90_0009]);
    }

    pub fn s_endpgm(&mut self) {
        self.emit(&[S_ENDPGM]);
    }

    pub fn s_load_dwordx4(&mut self, sdst: u8, sbase: u8, offset: Src) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(sbase % 2, 0);
        let w0 = 0xF400_0000 | (0x02 << 18) | (u32::from(sdst) << 6) | u32::from(sbase / 2);
        let w1 = match offset {
            Src::S(s) => u32::from(s) << 25,
            Src::InlineInt(n) => (125 << 25) | (n as u32 & 0x1F_FFFF),
            Src::Lit(off) => (125 << 25) | (off & 0x1F_FFFF),
            other => panic!("unsupported s_load offset {other:?}"),
        };
        self.emit(&[w0, w1]);
    }

    pub fn s_load_dwordx8(&mut self, sdst: u8, sbase: u8, offset: Src) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(sbase % 2, 0);
        let w0 = 0xF400_0000 | (0x03 << 18) | (u32::from(sdst) << 6) | u32::from(sbase / 2);
        let w1 = match offset {
            Src::S(s) => u32::from(s) << 25,
            Src::InlineInt(n) => (125 << 25) | (n as u32 & 0x1F_FFFF),
            Src::Lit(off) => (125 << 25) | (off & 0x1F_FFFF),
            other => panic!("unsupported s_load offset {other:?}"),
        };
        self.emit(&[w0, w1]);
    }

    pub fn s_buffer_load_dwordx4(&mut self, sdst: u8, rsrc: u8, offset: u32) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(rsrc % 4, 0);
        let w0 = 0xF400_0000 | (0x0A << 18) | (u32::from(sdst) << 6) | u32::from(rsrc / 2);
        let w1 = (125 << 25) | (offset & 0x1F_FFFF);
        self.emit(&[w0, w1]);
    }

    pub fn buffer_load_dwordx4_idxen(&mut self, vdst: u8, vidx: u8, rsrc: u8, offset: u16) {
        assert_eq!(rsrc % 4, 0);
        let w0 = 0xE000_0000 | (0x00E << 18) | (1 << 13) | u32::from(offset & 0xFFF);
        let w1 =
            (125 << 24) | (u32::from(rsrc / 4) << 16) | (u32::from(vdst) << 8) | u32::from(vidx);
        self.emit(&[w0, w1]);
    }

    pub fn image_sample_2d(&mut self, vdata: u8, vaddr: u8, rsrc: u8, samp: u8) {
        assert_eq!(rsrc % 4, 0);
        assert_eq!(samp % 4, 0);
        let w0 = 0xF000_0000 | (0x20 << 18) | (0xF << 8) | (1 << 3);
        let w1 = (u32::from(samp / 4) << 21)
            | (u32::from(rsrc / 4) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    pub fn image_sample_l_2d(&mut self, vdata: u8, vaddr: u8, rsrc: u8, samp: u8) {
        assert_eq!(rsrc % 4, 0);
        assert_eq!(samp % 4, 0);
        let w0 = 0xF000_0000 | (0x24 << 18) | (0xF << 8) | (1 << 3);
        let w1 = (u32::from(samp / 4) << 21)
            | (u32::from(rsrc / 4) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    pub fn image_store_2d_unorm(&mut self, vdata: u8, vaddr: u8, rsrc: u8) {
        assert_eq!(rsrc % 4, 0);
        let w0 = 0xF000_0000 | (0x08 << 18) | (1 << 12) | (0xF << 8) | (1 << 3);
        let w1 = (u32::from(rsrc / 4) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    pub fn ds_write_b32(&mut self, vaddr: u8, vdata: u8, offset: u16) {
        let w0 = 0xD834_0000 | u32::from(offset);
        let w1 = (u32::from(vdata) << 8) | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    pub fn ds_read_b32(&mut self, vdst: u8, vaddr: u8, offset: u16) {
        let w0 = 0xD8D8_0000 | u32::from(offset);
        let w1 = (u32::from(vdst) << 24) | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    pub fn vop1(&mut self, op: u8, vdst: u8, src0: Src) {
        let (c0, lit) = src0.code();
        let w0 = 0x7E00_0000 | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    pub fn vop2(&mut self, op: u8, vdst: u8, src0: Src, vsrc1: u8) {
        let (c0, lit) = src0.code();
        let w0 = (u32::from(op) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vop3(
        &mut self,
        op: u16,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
        abs: u8,
        neg: u8,
        clamp: bool,
    ) {
        let (c0, l0) = src0.code();
        let (c1, l1) = src1.code();
        let (c2, l2) = src2.code();
        let mut lit = None;
        for l in [l0, l1, l2].into_iter().flatten() {
            if let Some(prev) = lit {
                assert_eq!(prev, l, "two distinct literals in VOP3");
            } else {
                lit = Some(l);
            }
        }
        let w0 = 0xD400_0000
            | (u32::from(op) << 16)
            | (u32::from(clamp) << 15)
            | (u32::from(abs & 7) << 8)
            | u32::from(vdst);
        let w1 = (u32::from(neg & 7) << 29)
            | (u32::from(c2) << 18)
            | (u32::from(c1) << 9)
            | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, w1, l]);
        } else {
            self.emit(&[w0, w1]);
        }
    }

    pub fn v_mov_b32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x01, vdst, src0);
    }
    pub fn v_cvt_f32_u32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x06, vdst, src0);
    }
    pub fn v_fract_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x20, vdst, src0);
    }
    pub fn v_floor_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x24, vdst, src0);
    }
    pub fn v_exp_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x25, vdst, src0);
    }
    pub fn v_log_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x27, vdst, src0);
    }
    pub fn v_rcp_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x2A, vdst, src0);
    }
    pub fn v_rsq_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x2E, vdst, src0);
    }
    pub fn v_sqrt_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x33, vdst, src0);
    }
    pub fn v_sin_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x35, vdst, src0);
    }
    pub fn v_cos_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x36, vdst, src0);
    }

    pub fn v_lshlrev_b32(&mut self, vdst: u8, amt: u8, vsrc1: u8) {
        self.vop2(0x1A, vdst, Src::InlineInt(amt as i8), vsrc1);
    }
    pub fn v_lshrrev_b32(&mut self, vdst: u8, amt: u8, vsrc1: u8) {
        self.vop2(0x16, vdst, Src::InlineInt(amt as i8), vsrc1);
    }
    pub fn v_and_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x1B, vdst, src0, vsrc1);
    }
    pub fn v_or_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x1C, vdst, src0, vsrc1);
    }
    pub fn v_xor_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x1D, vdst, src0, vsrc1);
    }
    pub fn v_add_nc_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x25, vdst, src0, vsrc1);
    }
    pub fn v_sub_nc_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x26, vdst, src0, vsrc1);
    }

    pub fn v_add_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x103, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_sub_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x104, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_mul_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x108, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_min_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x10F, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_max_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x110, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_fma_f32(&mut self, vdst: u8, a: Src, b: Src, c: Src) {
        self.vop3(0x14B, vdst, a, b, c, 0, 0, false);
    }
    pub fn v_fma_f32_sat(&mut self, vdst: u8, a: Src, b: Src, c: Src) {
        self.vop3(0x14B, vdst, a, b, c, 0, 0, true);
    }
    pub fn v_med3_f32(&mut self, vdst: u8, a: Src, b: Src, c: Src) {
        self.vop3(0x157, vdst, a, b, c, 0, 0, false);
    }
    pub fn v_cndmask_b32(&mut self, vdst: u8, f_src: Src, t_src: Src, s_mask: u8) {
        self.vop3(0x101, vdst, f_src, t_src, Src::S(s_mask), 0, 0, false);
    }
    pub fn v_mbcnt_lo_u32_b32(&mut self, vdst: u8, mask: Src, accum: Src) {
        self.vop3(0x365, vdst, mask, accum, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_bfe_u32(&mut self, vdst: u8, src: Src, offset: Src, width: Src) {
        self.vop3(0x148, vdst, src, offset, width, 0, 0, false);
    }

    pub fn v_cmp_lt_f32(&mut self, a: Src, b: Src) {
        self.vop3(0x001, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmp_gt_f32(&mut self, a: Src, b: Src) {
        self.vop3(0x004, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmp_eq_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C2, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmp_ne_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C5, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmp_gt_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C4, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmp_lt_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C1, VCC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }
    pub fn v_cmpx_gt_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0D4, EXEC_LO, a, b, Src::InlineInt(0), 0, 0, false);
    }

    pub fn v_cmp_f32(&mut self, op: u8, src0: Src, vsrc1: u8) {
        let (c0, lit) = src0.code();
        let w0 = 0x7C00_0000 | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    pub fn v_cmp_lt_f32_vcc(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0x01, src0, vsrc1);
    }
    pub fn v_cmp_gt_f32_vcc(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0x04, src0, vsrc1);
    }
    pub fn v_cmpx_gt_f32(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0x14, src0, vsrc1);
    }
    pub fn v_cmpx_lt_f32(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0x11, src0, vsrc1);
    }
    pub fn v_cmp_eq_u32_vcc(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0x82, src0, vsrc1);
    }
    pub fn v_cmp_lt_u32_vcc(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0xC1, src0, vsrc1);
    }
    pub fn v_cmp_gt_u32_vcc(&mut self, src0: Src, vsrc1: u8) {
        self.v_cmp_f32(0xC4, src0, vsrc1);
    }

    pub fn v_interp_p1_f32(&mut self, vdst: u8, attr: u32, chan: u32, v_i: u8) {
        self.emit(&[0xC800_0000
            | (u32::from(vdst) << 18)
            | (attr << 10)
            | (chan << 8)
            | u32::from(v_i)]);
    }

    pub fn v_interp_p2_f32(&mut self, vdst: u8, attr: u32, chan: u32, v_j: u8) {
        self.emit(&[0xC801_0000
            | (u32::from(vdst) << 18)
            | (attr << 10)
            | (chan << 8)
            | u32::from(v_j)]);
    }

    pub fn exp(&mut self, target: u32, en: u32, v: [u8; 4], done: bool, vm: bool) {
        let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
        let w1 = (u32::from(v[3]) << 24)
            | (u32::from(v[2]) << 16)
            | (u32::from(v[1]) << 8)
            | u32::from(v[0]);
        self.emit(&[w0, w1]);
    }
}
