//! Clean-room RDNA2/GFX10 raymarched SDF showcase through `gfx10-spv` and `VkHost`.
//!
//! Hand-assembles a GFX10 machine-code compute shader (no WGSL or GLSL), compiles
//! it with `gfx10_spv::spirv::emit_compute_root` (`LocalSize [8, 8, 1]`,
//! `subgroup_size = None`), and runs it through `Box<dyn HostGpu>` (`VkHost`):
//!
//! - `RootParameter::Constants(4)`: `width`, `height`, `time_bits`, `flags`
//!   (bit 0 = `swap_rb`).
//! - `RootParameter::Table(1)` over a 2-slot `ShaderResourceView` heap:
//!   - Slot 0: `Descriptor::Buffer(BufferView::structured(cbv_addr, cbv_size, 16))`
//!     carrying camera, light, SDF primitive, and material palette `float4` rows,
//!     read BOTH via `s_buffer_load_dwordx4` (scalar scene rows) AND
//!     `buffer_load_dwordx4(idxen=true)` (divergent per-pixel material row).
//!   - Slot 1: `Descriptor::StorageTexture(output_view)` written via 2D
//!     `image_store` (`unorm`).
//!
//! Headless mode (default):
//! `cargo run --release --bin raymarch -- [--device N] [--validation] [--width W] [--height H] [--time T] [--dump-png PATH]`
//!
//! Live animated swapchain window mode (Windows Win32, macOS CAMetalLayer via
//! `VK_EXT_metal_surface`, RFC 0022; `--width`/`--height` are backing pixels):
//! `cargo run --release --bin raymarch -- --window [--device N] [--validation] [--width W] [--height H] [--frames N] [--present fifo|mailbox|immediate]`

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{anyhow, bail, ensure, Context as AnyhowContext, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs, Extent3, Offset3,
    RootConstants, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::PresentMode;
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, GpuResult, HostGpu,
    RootSignatureId, TextureId, TextureViewId,
};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding, SpirvModule};

const DEADLINE_NS: u64 = 10_000_000_000;
const PRIMARY_STEPS: u32 = 64;
const SHADOW_STEPS: u32 = 10;
const HIT_EPS: f32 = 0.0015;
const MAX_DIST: f32 = 28.0;
const CBV_ROWS: usize = 14;
const CBV_STRIDE: u32 = 16;
const CBV_BYTES: u64 = (CBV_ROWS as u64) * (CBV_STRIDE as u64);

#[derive(Clone, Debug)]
struct Config {
    device: Option<usize>,
    validation: bool,
    width: u32,
    height: u32,
    time: f32,
    dump_png: Option<PathBuf>,
    window: bool,
    #[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
    frames: u32,
    #[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
    present_mode: PresentMode,
}

impl Config {
    fn parse(args: &[String]) -> Result<Self> {
        let has = |flag: &str| args.iter().any(|a| a == flag);
        let value = |flag: &str| -> Option<&str> {
            args.windows(2)
                .find(|w| w[0] == flag)
                .map(|w| w[1].as_str())
        };

        let window = has("--window");
        let validation = has("--validation");
        let device = match value("--device") {
            Some(v) => Some(
                v.parse::<usize>()
                    .with_context(|| format!("invalid --device value: {v}"))?,
            ),
            None => None,
        };
        let width = match value("--width") {
            Some(v) => v
                .parse::<u32>()
                .with_context(|| format!("invalid --width value: {v}"))?,
            None => {
                if window {
                    1280
                } else {
                    256
                }
            }
        };
        let height = match value("--height") {
            Some(v) => v
                .parse::<u32>()
                .with_context(|| format!("invalid --height value: {v}"))?,
            None => {
                if window {
                    720
                } else {
                    144
                }
            }
        };
        ensure!(width > 0 && height > 0, "width and height must be non-zero");

        let time = match value("--time") {
            Some(v) => v
                .parse::<f32>()
                .with_context(|| format!("invalid --time value: {v}"))?,
            None => 0.75,
        };
        let dump_png = value("--dump-png").map(PathBuf::from);
        let frames = match value("--frames") {
            Some(v) => v
                .parse::<u32>()
                .with_context(|| format!("invalid --frames value: {v}"))?,
            None => 300,
        };
        let present_mode = match value("--present") {
            Some("mailbox") => PresentMode::Mailbox,
            Some("immediate") => PresentMode::Immediate,
            Some("fifo") | None => PresentMode::Fifo,
            Some(other) => {
                bail!("invalid --present mode: {other} (expected fifo|mailbox|immediate)")
            }
        };

        Ok(Self {
            device,
            validation,
            width,
            height,
            time,
            dump_png,
            window,
            frames,
            present_mode,
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = Config::parse(&args)?;
    if cfg.window {
        run_window_mode(&cfg)
    } else {
        run_headless_mode(&cfg)
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
fn run_window_mode(_cfg: &Config) -> Result<()> {
    bail!("raymarch --window needs a window backend; Win32 and macOS are implemented")
}

#[cfg(windows)]
fn run_window_mode(cfg: &Config) -> Result<()> {
    win_imp::run_window(cfg)
}

#[cfg(target_os = "macos")]
fn run_window_mode(cfg: &Config) -> Result<()> {
    mac_imp::run_window(cfg)
}

// ---------------------------------------------------------------------------
// Scene parameters & exact CPU reference evaluator

#[derive(Clone, Copy, Debug)]
struct SceneUniforms {
    rows: [[f32; 4]; CBV_ROWS],
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let inv = 1.0 / len.max(1e-8);
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn build_scene_uniforms(time: f32) -> SceneUniforms {
    // Gently orbiting camera so both spheres, the torus, and floor shadows stay well framed.
    let cam_angle = 0.14 * (time * 0.45).sin();
    let cam_pos = [
        0.55 + 4.25 * cam_angle.sin(),
        0.95 + 0.08 * (time * 0.6).cos(),
        -4.25 * cam_angle.cos(),
    ];
    let target = [0.05, -0.02, 0.0];
    let cam_fwd = norm3([
        target[0] - cam_pos[0],
        target[1] - cam_pos[1],
        target[2] - cam_pos[2],
    ]);
    let cam_right = norm3(cross3([0.0, 1.0, 0.0], cam_fwd));
    let cam_up = cross3(cam_fwd, cam_right);
    let tan_half_fov = 0.50_f32;

    let light_dir = norm3([0.62, 0.62, -0.48]);
    let torus_r_minor = 0.16_f32;

    // Animated primitives.
    let s1_y = 0.18 + 0.12 * (time * 1.4).sin();
    let sphere1 = [0.0, s1_y, 0.0, 0.84];

    let orbit_a = time * 0.9;
    let sphere2 = [
        1.68 * orbit_a.cos(),
        -0.18 + 0.24 * (time * 1.7 + 0.4).cos(),
        -1.68 * orbit_a.sin(),
        0.43,
    ];

    let torus_y = -0.58 + 0.08 * (time * 1.1).sin();
    let torus = [0.0, torus_y, 0.0, 1.24];

    // Material palette (rows 8..13), indexed per pixel via buffer_load_dwordx4(idxen=true).
    let mat_sky = [0.015, 0.035, 0.14, 0.0];
    let mat_floor_light = [0.76, 0.72, 0.65, 0.22];
    let mat_floor_dark = [0.045, 0.06, 0.10, 0.35];
    let mat_sphere1 = [0.08, 0.36, 0.95, 1.05];
    let mat_sphere2 = [0.98, 0.28, 0.08, 0.90];
    let mat_torus = [0.05, 0.78, 0.62, 0.95];

    SceneUniforms {
        rows: [
            [cam_pos[0], cam_pos[1], cam_pos[2], tan_half_fov],
            [cam_right[0], cam_right[1], cam_right[2], 0.0],
            [cam_up[0], cam_up[1], cam_up[2], 0.0],
            [cam_fwd[0], cam_fwd[1], cam_fwd[2], 0.0],
            [light_dir[0], light_dir[1], light_dir[2], torus_r_minor],
            sphere1,
            sphere2,
            torus,
            mat_sky,
            mat_floor_light,
            mat_floor_dark,
            mat_sphere1,
            mat_sphere2,
            mat_torus,
        ],
    }
}

impl SceneUniforms {
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(CBV_BYTES as usize);
        for row in &self.rows {
            for &val in row {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        out
    }
}

fn gpu_rsq(x: f32) -> f32 {
    1.0_f32 / x.sqrt()
}

fn gpu_rcp(x: f32) -> f32 {
    1.0_f32 / x
}

fn gpu_med3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).min(c).max(a.min(b))
}

fn gpu_fract(x: f32) -> f32 {
    x - x.floor()
}

fn gpu_sin_rev(rev: f32) -> f32 {
    (gpu_fract(rev) * std::f32::consts::TAU).sin()
}

fn gpu_cos_rev(rev: f32) -> f32 {
    (gpu_fract(rev) * std::f32::consts::TAU).cos()
}

fn eval_objects_sdf(p: [f32; 3], u: &SceneUniforms) -> (f32, f32, f32) {
    let s1 = u.rows[5];
    let s2 = u.rows[6];
    let tor = u.rows[7];
    let r_minor = u.rows[4][3];

    let q1x = p[0] - s1[0];
    let q1y = p[1] - s1[1];
    let q1z = p[2] - s1[2];
    let d1 = q1x
        .mul_add(q1x, q1y.mul_add(q1y, q1z * q1z))
        .max(1e-8)
        .sqrt()
        - s1[3];

    let q2x = p[0] - s2[0];
    let q2y = p[1] - s2[1];
    let q2z = p[2] - s2[2];
    let d2 = q2x
        .mul_add(q2x, q2y.mul_add(q2y, q2z * q2z))
        .max(1e-8)
        .sqrt()
        - s2[3];

    let qtx = p[0] - tor[0];
    let qty = p[1] - tor[1];
    let qtz = p[2] - tor[2];
    let rxz = qtx.mul_add(qtx, qtz * qtz).max(1e-8).sqrt();
    let dr = rxz - tor[3];
    let d3 = dr.mul_add(dr, qty * qty).max(1e-8).sqrt() - r_minor;

    (d1, d2, d3)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelRegion {
    Sky,
    FloorLight,
    FloorDark,
    FloorShadow,
    SphereDiffuse,
    Specular,
}

fn cpu_trace_pixel(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    time: f32,
    u: &SceneUniforms,
) -> ([u8; 4], PixelRegion) {
    let cam_pos = u.rows[0];
    let cam_right = u.rows[1];
    let cam_up = u.rows[2];
    let cam_fwd = u.rows[3];
    let light = u.rows[4];

    let xf = x as f32 + 0.5;
    let yf = y as f32 + 0.5;
    let wf = width as f32;
    let hf = height as f32;
    let inv_h = gpu_rcp(hf);
    let scale = 2.0 * inv_h;

    let ndc_x = (xf - 0.5 * wf) * scale;
    let ndc_y = (0.5 * hf - yf) * scale;
    let px_cam = ndc_x * cam_pos[3];
    let py_cam = ndc_y * cam_pos[3];

    let raw_dx = px_cam.mul_add(cam_right[0], py_cam.mul_add(cam_up[0], cam_fwd[0]));
    let raw_dy = px_cam.mul_add(cam_right[1], py_cam.mul_add(cam_up[1], cam_fwd[1]));
    let raw_dz = px_cam.mul_add(cam_right[2], py_cam.mul_add(cam_up[2], cam_fwd[2]));
    let inv_len = gpu_rsq(
        raw_dx
            .mul_add(raw_dx, raw_dy.mul_add(raw_dy, raw_dz * raw_dz))
            .max(1e-8),
    );
    let rd = [raw_dx * inv_len, raw_dy * inv_len, raw_dz * inv_len];

    let mut t = 0.0_f32;
    let mut hit = 0_u32;

    for _ in 0..PRIMARY_STEPS {
        let p = [
            t.mul_add(rd[0], cam_pos[0]),
            t.mul_add(rd[1], cam_pos[1]),
            t.mul_add(rd[2], cam_pos[2]),
        ];
        let d_plane = p[1] + 1.0;
        let (d1, d2, d3) = eval_objects_sdf(p, u);

        let mut d_min = d_plane;
        let mut prim = 1_u32;
        if d1 < d_min {
            d_min = d1;
            prim = 2;
        }
        if d2 < d_min {
            d_min = d2;
            prim = 3;
        }
        if d3 < d_min {
            d_min = d3;
            prim = 4;
        }

        if hit == 0 {
            if d_min < HIT_EPS && t < MAX_DIST {
                hit = prim;
            } else {
                t += d_min.max(0.0);
            }
        }
    }

    let p = [
        t.mul_add(rd[0], cam_pos[0]),
        t.mul_add(rd[1], cam_pos[1]),
        t.mul_add(rd[2], cam_pos[2]),
    ];

    // Analytical normal per primitive.
    let mut n = [0.0_f32, 1.0, 0.0];
    if hit == 2 {
        let s1 = u.rows[5];
        let nx = p[0] - s1[0];
        let ny = p[1] - s1[1];
        let nz = p[2] - s1[2];
        let il = gpu_rsq(nx.mul_add(nx, ny.mul_add(ny, nz * nz)).max(1e-8));
        n = [nx * il, ny * il, nz * il];
    } else if hit == 3 {
        let s2 = u.rows[6];
        let nx = p[0] - s2[0];
        let ny = p[1] - s2[1];
        let nz = p[2] - s2[2];
        let il = gpu_rsq(nx.mul_add(nx, ny.mul_add(ny, nz * nz)).max(1e-8));
        n = [nx * il, ny * il, nz * il];
    } else if hit == 4 {
        let tor = u.rows[7];
        let qx = p[0] - tor[0];
        let qy = p[1] - tor[1];
        let qz = p[2] - tor[2];
        let rxz = qx.mul_add(qx, qz * qz).max(1e-4).sqrt();
        let k = 1.0 - tor[3] * gpu_rcp(rxz);
        let nx = qx * k;
        let ny = qy;
        let nz = qz * k;
        let il = gpu_rsq(nx.mul_add(nx, ny.mul_add(ny, nz * nz)).max(1e-8));
        n = [nx * il, ny * il, nz * il];
    }

    // Structured material palette index (8..13).
    let mut mat_idx = 8_usize;
    let mut is_floor_dark = false;
    if hit == 1 {
        let fx = (p[0] + 0.001).floor();
        let fz = (p[2] + 0.001).floor();
        let parity = gpu_fract((fx + fz) * 0.5);
        if parity > 0.25 {
            mat_idx = 10;
            is_floor_dark = true;
        } else {
            mat_idx = 9;
        }
    } else if hit == 2 {
        mat_idx = 11;
    } else if hit == 3 {
        mat_idx = 12;
    } else if hit == 4 {
        mat_idx = 13;
    }
    let mat = u.rows[mat_idx];

    // 10-step soft shadow march (objects only).
    let so = [
        0.02_f32.mul_add(n[0], p[0]),
        0.02_f32.mul_add(n[1], p[1]),
        0.02_f32.mul_add(n[2], p[2]),
    ];
    let mut st = 0.03_f32;
    let mut shadow = 1.0_f32;
    for _ in 0..SHADOW_STEPS {
        let sp = [
            st.mul_add(light[0], so[0]),
            st.mul_add(light[1], so[1]),
            st.mul_add(light[2], so[2]),
        ];
        let (d1, d2, d3) = eval_objects_sdf(sp, u);
        let sd = d1.min(d2).min(d3);
        let pen = gpu_med3(8.0 * sd * gpu_rcp(st), 0.0, 1.0);
        shadow = shadow.min(pen);
        st += gpu_med3(sd, 0.06, 0.45);
    }
    if hit == 0 {
        shadow = 1.0;
    }

    // Sunset / twilight sky gradient + solar corona + subtle sin/cos wave bands.
    let sky_t = gpu_med3(rd[1] * 2.2, 0.0, 1.0);
    let inv_t = 1.0 - sky_t;
    let w_horiz = inv_t * inv_t * inv_t;
    let zen = u.rows[8];
    let hor = [0.92_f32, 0.42, 0.22];

    let sun_dot = rd[0]
        .mul_add(light[0], rd[1].mul_add(light[1], rd[2] * light[2]))
        .max(0.0);
    let sd2 = sun_dot * sun_dot;
    let sd4 = sd2 * sd2;
    let sd8 = sd4 * sd4;
    let sd16 = sd8 * sd8;
    let sd32 = sd16 * sd16;
    let sd64 = sd32 * sd32;

    let band = 0.5
        + 0.5
            * gpu_sin_rev(rd[0].mul_add(0.6, time * 0.05))
            * gpu_cos_rev(rd[2].mul_add(0.5, -time * 0.04));

    let sky_r =
        w_horiz.mul_add(hor[0] - zen[0], zen[0]) + sd8 * 0.55 + sd64 * 1.20 + 0.01 * sky_t * band;
    let sky_g =
        w_horiz.mul_add(hor[1] - zen[1], zen[1]) + sd8 * 0.35 + sd64 * 1.00 + 0.02 * sky_t * band;
    let sky_b =
        w_horiz.mul_add(hor[2] - zen[2], zen[2]) + sd8 * 0.18 + sd64 * 0.75 + 0.04 * sky_t * band;

    // Surface lighting: Lambert diffuse + Blinn-Phong specular + Fresnel rim + distance fog.
    let ndotl = n[0]
        .mul_add(light[0], n[1].mul_add(light[1], n[2] * light[2]))
        .max(0.0);
    let hx = light[0] - rd[0];
    let hy = light[1] - rd[1];
    let hz = light[2] - rd[2];
    let inv_hl = gpu_rsq(hx.mul_add(hx, hy.mul_add(hy, hz * hz)).max(1e-8));
    let ndoth = (n[0].mul_add(hx, n[1].mul_add(hy, n[2] * hz)) * inv_hl).max(0.0);
    let sp2 = ndoth * ndoth;
    let sp4 = sp2 * sp2;
    let sp8 = sp4 * sp4;
    let sp16 = sp8 * sp8;
    let sp32 = sp16 * sp16;
    let spec = sp32 * mat[3] * shadow;

    let ndotv = (-(n[0].mul_add(rd[0], n[1].mul_add(rd[1], n[2] * rd[2])))).max(0.0);
    let f1 = 1.0 - ndotv;
    let f2 = f1 * f1;
    let fresnel = f2 * f2;
    let rim = if hit >= 2 { fresnel * 0.45 } else { 0.0 };

    let diff_term = ndotl * shadow * 1.15 + 0.10;
    let surf_r = mat[0] * diff_term + spec * 1.00 + rim * 0.45;
    let surf_g = mat[1] * diff_term + spec * 0.96 + rim * 0.55;
    let surf_b = mat[2] * diff_term + spec * 0.88 + rim * 0.95;

    let fog_exp = (-0.0085 * t * t * std::f32::consts::LOG2_E).exp2();
    let fog = gpu_med3(1.0 - fog_exp, 0.0, 1.0);

    let (lin_r, lin_g, lin_b) = if hit == 0 {
        (sky_r, sky_g, sky_b)
    } else {
        (
            fog.mul_add(sky_r - surf_r, surf_r),
            fog.mul_add(sky_g - surf_g, surf_g),
            fog.mul_add(sky_b - surf_b, surf_b),
        )
    };

    let tonemap_gamma = |c: f32| -> u8 {
        let tm = c * gpu_rcp(1.0 + c.max(0.0));
        let g = gpu_med3(tm.max(0.0).sqrt(), 0.0, 1.0);
        (g * 255.0).round().clamp(0.0, 255.0) as u8
    };

    let rgba = [
        tonemap_gamma(lin_r),
        tonemap_gamma(lin_g),
        tonemap_gamma(lin_b),
        255,
    ];

    let region = if hit == 0 {
        PixelRegion::Sky
    } else if hit == 1 {
        if shadow < 0.65 {
            PixelRegion::FloorShadow
        } else if is_floor_dark {
            PixelRegion::FloorDark
        } else {
            PixelRegion::FloorLight
        }
    } else if spec > 0.20 {
        PixelRegion::Specular
    } else {
        PixelRegion::SphereDiffuse
    };

    (rgba, region)
}

// ---------------------------------------------------------------------------
// Clean-room GFX10 mini assembler

#[derive(Clone, Copy, Debug)]
enum Src {
    S(u8),
    V(u8),
    VccLo,
    InlineInt(i8),
    InlineFloat(u8),
    Lit(u32),
}

impl Src {
    fn f32_val(val: f32) -> Self {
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

    fn u32_val(val: u32) -> Self {
        if val <= 64 {
            Src::InlineInt(val as i8)
        } else {
            Src::Lit(val)
        }
    }

    fn code(self) -> (u16, Option<u32>) {
        match self {
            Src::S(n) => {
                assert!(n <= 105, "SGPR index out of range: s{n}");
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

    fn code8(self) -> (u8, Option<u32>) {
        let (c, lit) = self.code();
        assert!(c <= 255, "8-bit scalar operand expected, got VGPR {c}");
        (c as u8, lit)
    }
}

#[derive(Clone, Copy, Debug)]
struct Label(usize);

struct Asm {
    words: Vec<u32>,
    inst_count: usize,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
}

impl Asm {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            inst_count: 0,
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    fn bind(&mut self, label: Label) {
        assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.words.len());
    }

    fn finish(mut self) -> (Vec<u32>, usize) {
        for (branch_idx, label) in self.fixups {
            let target_idx = self.labels[label.0].expect("unbound branch label");
            let delta = (target_idx as isize) - (branch_idx as isize + 1);
            let simm16 = i16::try_from(delta).expect("branch offset overflow") as u16;
            self.words[branch_idx] = (self.words[branch_idx] & 0xFFFF_0000) | u32::from(simm16);
        }
        (self.words, self.inst_count)
    }

    fn emit(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
        self.inst_count += 1;
    }

    // --- Scalar SOP1 / SOP2 / SOPC / SOPP ---

    fn sop1(&mut self, op: u8, sdst: u8, src0: Src) {
        let (c0, lit) = src0.code8();
        let w0 = 0xBE80_0000 | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    fn s_mov_b32(&mut self, sdst: u8, src0: Src) {
        self.sop1(0x03, sdst, src0);
    }

    fn s_mov_b64_exec(&mut self, ssrc: u8) {
        self.sop1(0x04, 126, Src::S(ssrc));
    }

    fn s_and_saveexec_b64_vcc(&mut self, sdst: u8) {
        self.sop1(0x24, sdst, Src::VccLo);
    }

    fn sop2(&mut self, op: u8, sdst: u8, src0: Src, src1: Src) {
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

    fn s_add_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.sop2(0x00, sdst, src0, src1);
    }

    fn s_cmp_lt_u32(&mut self, src0: Src, src1: Src) {
        let (c0, lit0) = src0.code8();
        let (c1, lit1) = src1.code8();
        assert!(lit0.is_none() || lit1.is_none() || lit0 == lit1);
        let w0 = 0xBF00_0000 | (0x0A << 16) | (u32::from(c1) << 8) | u32::from(c0);
        if let Some(l) = lit0.or(lit1) {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    fn s_cbranch_scc1(&mut self, target: Label) {
        let idx = self.words.len();
        self.emit(&[0xBF85_0000]);
        self.fixups.push((idx, target));
    }

    fn s_endpgm(&mut self) {
        self.emit(&[0xBF81_0000]);
    }

    // --- SMEM ---

    fn s_load_dwordx4(&mut self, sdst: u8, sbase: u8, offset: u32) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(sbase % 2, 0);
        let w0 = 0xF400_0000 | (0x02 << 18) | (u32::from(sdst) << 6) | u32::from(sbase / 2);
        let w1 = (125 << 25) | (offset & 0x1F_FFFF);
        self.emit(&[w0, w1]);
    }

    fn s_load_dwordx8(&mut self, sdst: u8, sbase: u8, offset: u32) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(sbase % 2, 0);
        let w0 = 0xF400_0000 | (0x03 << 18) | (u32::from(sdst) << 6) | u32::from(sbase / 2);
        let w1 = (125 << 25) | (offset & 0x1F_FFFF);
        self.emit(&[w0, w1]);
    }

    fn s_buffer_load_dwordx4(&mut self, sdst: u8, rsrc: u8, offset: u32) {
        assert_eq!(sdst % 4, 0);
        assert_eq!(rsrc % 4, 0);
        let w0 = 0xF400_0000 | (0x0A << 18) | (u32::from(sdst) << 6) | u32::from(rsrc / 2);
        let w1 = (125 << 25) | (offset & 0x1F_FFFF);
        self.emit(&[w0, w1]);
    }

    // --- MUBUF / MIMG ---

    fn buffer_load_dwordx4_idxen(&mut self, vdst: u8, vidx: u8, rsrc: u8, offset: u16) {
        assert_eq!(rsrc % 4, 0);
        let w0 = 0xE000_0000 | (0x00E << 18) | (1 << 13) | u32::from(offset & 0xFFF);
        let w1 =
            (125 << 24) | (u32::from(rsrc / 4) << 16) | (u32::from(vdst) << 8) | u32::from(vidx);
        self.emit(&[w0, w1]);
    }

    fn image_store_2d_unorm(&mut self, vdata: u8, vaddr: u8, rsrc: u8) {
        assert_eq!(rsrc % 4, 0);
        // image_store v[vdata..+3], v[vaddr..+1], s[rsrc..+7] dmask:0xf dim:2D unorm:1
        let w0 = 0xF000_0000 | (0x08 << 18) | (1 << 12) | (0xF << 8) | (1 << 3);
        let w1 = (u32::from(rsrc / 4) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        self.emit(&[w0, w1]);
    }

    // --- Vector VOP1 / VOP2 / VOP3 ---

    fn vop1(&mut self, op: u8, vdst: u8, src0: Src) {
        let (c0, lit) = src0.code();
        let w0 = 0x7E00_0000 | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(c0);
        if let Some(l) = lit {
            self.emit(&[w0, l]);
        } else {
            self.emit(&[w0]);
        }
    }

    fn vop2(&mut self, op: u8, vdst: u8, src0: Src, vsrc1: u8) {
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
    fn vop3(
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

    fn v_mov_b32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x01, vdst, src0);
    }
    fn v_cvt_f32_u32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x06, vdst, src0);
    }
    fn v_fract_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x20, vdst, src0);
    }
    fn v_floor_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x24, vdst, src0);
    }
    fn v_exp_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x25, vdst, src0);
    }
    fn v_rcp_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x2A, vdst, src0);
    }
    fn v_rsq_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x2E, vdst, src0);
    }
    fn v_sqrt_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x33, vdst, src0);
    }
    fn v_sin_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x35, vdst, src0);
    }
    fn v_cos_f32(&mut self, vdst: u8, src0: Src) {
        self.vop1(0x36, vdst, src0);
    }

    fn v_lshlrev_b32(&mut self, vdst: u8, amt: u8, vsrc1: u8) {
        self.vop2(0x1A, vdst, Src::InlineInt(amt as i8), vsrc1);
    }
    fn v_or_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x1C, vdst, src0, vsrc1);
    }
    fn v_and_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.vop2(0x1B, vdst, src0, vsrc1);
    }

    fn v_add_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x103, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_sub_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x104, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_mul_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x108, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_min_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x10F, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_max_f32(&mut self, vdst: u8, a: Src, b: Src) {
        self.vop3(0x110, vdst, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_fma_f32(&mut self, vdst: u8, a: Src, b: Src, c: Src) {
        self.vop3(0x14B, vdst, a, b, c, 0, 0, false);
    }
    fn v_med3_f32(&mut self, vdst: u8, a: Src, b: Src, c: Src) {
        self.vop3(0x157, vdst, a, b, c, 0, 0, false);
    }
    fn v_cndmask_b32(&mut self, vdst: u8, false_src: Src, true_src: Src) {
        self.vop3(0x101, vdst, false_src, true_src, Src::VccLo, 0, 0, false);
    }

    // VOP3 compares into VCC (106) or EXEC (126).
    fn v_cmp_lt_f32(&mut self, a: Src, b: Src) {
        self.vop3(0x001, 106, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_cmp_gt_f32(&mut self, a: Src, b: Src) {
        self.vop3(0x004, 106, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_cmp_eq_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C2, 106, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_cmp_ne_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C5, 106, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_cmp_gt_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0C4, 106, a, b, Src::InlineInt(0), 0, 0, false);
    }
    fn v_cmpx_gt_u32(&mut self, a: Src, b: Src) {
        self.vop3(0x0D4, 126, a, b, Src::InlineInt(0), 0, 0, false);
    }
}

// ---------------------------------------------------------------------------
// Assembling the GFX10 raymarch shader and compiling via emit_compute_root

fn assemble_raymarch_shader() -> (Vec<u32>, usize) {
    let mut a = Asm::new();

    // User-data SGPRs:
    //   s0 = width, s1 = height, s2 = time_bits, s3 = flags (bit 0 = swap_rb)
    //   s4 = TablePtr32 (SRV heap)
    //   s5 = GroupId(0), s6 = GroupId(1)
    //   v0 = ThreadIdInGroup(0), v1 = ThreadIdInGroup(1)

    // Load structured CBV V# (slot 0, offset 0) and 2D StorageTexture T# (slot 1, offset 32).
    a.s_mov_b32(8, Src::S(4));
    a.s_mov_b32(9, Src::InlineInt(0));
    a.s_load_dwordx4(12, 8, 0); // s[12:15] = structured CBV V# (stride=16)
    a.s_load_dwordx8(16, 8, 32); // s[16:23] = StorageTexture T#

    // Load scalar camera, light, and SDF primitive rows from structured CBV via s_buffer_load_dwordx4.
    a.s_buffer_load_dwordx4(24, 12, 0); // s[24:27] = cam_pos, tan_half_fov
    a.s_buffer_load_dwordx4(28, 12, 16); // s[28:31] = cam_right
    a.s_buffer_load_dwordx4(32, 12, 32); // s[32:35] = cam_up
    a.s_buffer_load_dwordx4(36, 12, 48); // s[36:39] = cam_fwd
    a.s_buffer_load_dwordx4(40, 12, 64); // s[40:43] = light_dir, torus_r_minor
    a.s_buffer_load_dwordx4(44, 12, 80); // s[44:47] = sphere1
    a.s_buffer_load_dwordx4(48, 12, 96); // s[48:51] = sphere2
    a.s_buffer_load_dwordx4(52, 12, 112); // s[52:55] = torus_center, R_major

    // Pixel coords: v2 = x = (s5 << 3) | v0, v3 = y = (s6 << 3) | v1
    a.v_mov_b32(2, Src::S(5));
    a.v_lshlrev_b32(2, 3, 2);
    a.v_or_b32(2, Src::V(0), 2);
    a.v_mov_b32(3, Src::S(6));
    a.v_lshlrev_b32(3, 3, 3);
    a.v_or_b32(3, Src::V(1), 3);

    // Out-of-bounds guard (x < width && y < height) via EXEC mask.
    a.v_cmp_gt_u32(Src::S(0), Src::V(2));
    a.s_and_saveexec_b64_vcc(56);
    a.v_cmpx_gt_u32(Src::S(1), Src::V(3));

    // Ray generation:
    //   v4..v6 = rd = normalize(cam_fwd + px_cam * cam_right + py_cam * cam_up)
    a.v_cvt_f32_u32(10, Src::V(2)); // x as f32
    a.v_add_f32(10, Src::V(10), Src::f32_val(0.5)); // xf = x + 0.5
    a.v_cvt_f32_u32(11, Src::V(3)); // y as f32
    a.v_add_f32(11, Src::V(11), Src::f32_val(0.5)); // yf = y + 0.5
    a.v_cvt_f32_u32(12, Src::S(0)); // wf
    a.v_cvt_f32_u32(13, Src::S(1)); // hf
    a.v_rcp_f32(14, Src::V(13)); // inv_h = 1 / hf
    a.v_mul_f32(14, Src::f32_val(2.0), Src::V(14)); // scale = 2.0 * inv_h
    a.v_fma_f32(10, Src::f32_val(-0.5), Src::V(12), Src::V(10)); // xf - 0.5 * wf
    a.v_mul_f32(10, Src::V(10), Src::V(14)); // ndc_x
    a.v_mul_f32(10, Src::V(10), Src::S(27)); // px_cam = ndc_x * tan_half_fov
    a.v_fma_f32(11, Src::f32_val(0.5), Src::V(13), Src::f32_val(0.0)); // 0.5 * hf (reuse below)
    a.v_cvt_f32_u32(15, Src::V(3));
    a.v_add_f32(15, Src::V(15), Src::f32_val(0.5)); // yf
    a.v_sub_f32(11, Src::V(11), Src::V(15)); // 0.5 * hf - yf
    a.v_mul_f32(11, Src::V(11), Src::V(14)); // ndc_y
    a.v_mul_f32(11, Src::V(11), Src::S(27)); // py_cam = ndc_y * tan_half_fov

    // raw_d = cam_fwd + px_cam * cam_right + py_cam * cam_up
    a.v_fma_f32(4, Src::V(11), Src::S(32), Src::S(36));
    a.v_fma_f32(4, Src::V(10), Src::S(28), Src::V(4));
    a.v_fma_f32(5, Src::V(11), Src::S(33), Src::S(37));
    a.v_fma_f32(5, Src::V(10), Src::S(29), Src::V(5));
    a.v_fma_f32(6, Src::V(11), Src::S(34), Src::S(38));
    a.v_fma_f32(6, Src::V(10), Src::S(30), Src::V(6));

    // Normalize rd into v[4:6]
    a.v_mul_f32(10, Src::V(6), Src::V(6));
    a.v_fma_f32(10, Src::V(5), Src::V(5), Src::V(10));
    a.v_fma_f32(10, Src::V(4), Src::V(4), Src::V(10));
    a.v_max_f32(10, Src::V(10), Src::f32_val(1e-8));
    a.v_rsq_f32(10, Src::V(10));
    a.v_mul_f32(4, Src::V(4), Src::V(10));
    a.v_mul_f32(5, Src::V(5), Src::V(10));
    a.v_mul_f32(6, Src::V(6), Src::V(10));

    // Helper closure to evaluate object SDFs at point (v[16], v[17], v[18]) ->
    // d_sphere1 in v20, d_sphere2 in v21, d_torus in v22 (scratch v23..v27).
    let emit_objects_sdf = |a: &mut Asm| {
        // Sphere 1: s[44:47]
        a.v_sub_f32(23, Src::V(16), Src::S(44));
        a.v_sub_f32(24, Src::V(17), Src::S(45));
        a.v_sub_f32(25, Src::V(18), Src::S(46));
        a.v_mul_f32(26, Src::V(25), Src::V(25));
        a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
        a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
        a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
        a.v_sqrt_f32(26, Src::V(26));
        a.v_sub_f32(20, Src::V(26), Src::S(47));

        // Sphere 2: s[48:51]
        a.v_sub_f32(23, Src::V(16), Src::S(48));
        a.v_sub_f32(24, Src::V(17), Src::S(49));
        a.v_sub_f32(25, Src::V(18), Src::S(50));
        a.v_mul_f32(26, Src::V(25), Src::V(25));
        a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
        a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
        a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
        a.v_sqrt_f32(26, Src::V(26));
        a.v_sub_f32(21, Src::V(26), Src::S(51));

        // Torus: center s[52:54], R_major s55, r_minor s43
        a.v_sub_f32(23, Src::V(16), Src::S(52));
        a.v_sub_f32(24, Src::V(17), Src::S(53));
        a.v_sub_f32(25, Src::V(18), Src::S(54));
        a.v_mul_f32(26, Src::V(25), Src::V(25));
        a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
        a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
        a.v_sqrt_f32(26, Src::V(26)); // rxz
        a.v_sub_f32(26, Src::V(26), Src::S(55)); // dr = rxz - R_major
        a.v_mul_f32(27, Src::V(24), Src::V(24));
        a.v_fma_f32(27, Src::V(26), Src::V(26), Src::V(27));
        a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
        a.v_sqrt_f32(27, Src::V(27));
        a.v_sub_f32(22, Src::V(27), Src::S(43));
    };

    // Primary raymarch loop (64 steps, s_cbranch_scc1):
    //   v7 = t, v8 = hit (0 = miss, 1 = plane, 2 = sphere1, 3 = sphere2, 4 = torus)
    a.v_mov_b32(7, Src::f32_val(0.0));
    a.v_mov_b32(8, Src::InlineInt(0));
    a.s_mov_b32(58, Src::InlineInt(0));

    let march_loop = a.label();
    a.bind(march_loop);
    a.v_fma_f32(16, Src::V(7), Src::V(4), Src::S(24));
    a.v_fma_f32(17, Src::V(7), Src::V(5), Src::S(25));
    a.v_fma_f32(18, Src::V(7), Src::V(6), Src::S(26));

    emit_objects_sdf(&mut a);

    // Plane SDF y = -1.0 -> d_plane = p.y + 1.0
    a.v_add_f32(19, Src::V(17), Src::f32_val(1.0)); // d_min = d_plane
    a.v_mov_b32(28, Src::InlineInt(1)); // prim = 1

    a.v_cmp_lt_f32(Src::V(20), Src::V(19));
    a.v_min_f32(19, Src::V(20), Src::V(19));
    a.v_cndmask_b32(28, Src::V(28), Src::InlineInt(2));

    a.v_cmp_lt_f32(Src::V(21), Src::V(19));
    a.v_min_f32(19, Src::V(21), Src::V(19));
    a.v_cndmask_b32(28, Src::V(28), Src::InlineInt(3));

    a.v_cmp_lt_f32(Src::V(22), Src::V(19));
    a.v_min_f32(19, Src::V(22), Src::V(19));
    a.v_cndmask_b32(28, Src::V(28), Src::InlineInt(4));

    // Only update if hit == 0:
    //   if d_min < HIT_EPS && t < MAX_DIST -> hit = prim; else t += max(d_min, 0.0)
    a.v_cmp_lt_f32(Src::V(19), Src::f32_val(HIT_EPS));
    a.v_cndmask_b32(29, Src::InlineInt(0), Src::InlineInt(1)); // is_close
    a.v_cmp_lt_f32(Src::V(7), Src::f32_val(MAX_DIST));
    a.v_cndmask_b32(30, Src::InlineInt(0), Src::V(29)); // is_close && in_range
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(30, Src::InlineInt(0), Src::V(30)); // can_latch = (hit == 0) && close && in_range

    // candidate_next_t = t + ((hit == 0) ? max(d_min, 0.0) : 0.0)
    a.v_max_f32(31, Src::V(19), Src::f32_val(0.0));
    a.v_cndmask_b32(31, Src::f32_val(0.0), Src::V(31)); // step_t if hit == 0
    a.v_add_f32(32, Src::V(7), Src::V(31)); // t_next

    a.v_cmp_ne_u32(Src::InlineInt(0), Src::V(30)); // latch?
    a.v_cndmask_b32(8, Src::V(8), Src::V(28)); // hit = latch ? prim : hit
    a.v_cndmask_b32(7, Src::V(32), Src::V(7)); // t = latch ? t : t_next

    a.s_add_u32(58, Src::S(58), Src::InlineInt(1));
    a.s_cmp_lt_u32(Src::S(58), Src::u32_val(PRIMARY_STEPS));
    a.s_cbranch_scc1(march_loop);

    // Hit point p in v[16:18]
    a.v_fma_f32(16, Src::V(7), Src::V(4), Src::S(24));
    a.v_fma_f32(17, Src::V(7), Src::V(5), Src::S(25));
    a.v_fma_f32(18, Src::V(7), Src::V(6), Src::S(26));

    // Analytical normal in v[33:35]
    a.v_mov_b32(33, Src::f32_val(0.0));
    a.v_mov_b32(34, Src::f32_val(1.0));
    a.v_mov_b32(35, Src::f32_val(0.0));

    // Sphere 1 normal (hit == 2)
    a.v_sub_f32(23, Src::V(16), Src::S(44));
    a.v_sub_f32(24, Src::V(17), Src::S(45));
    a.v_sub_f32(25, Src::V(18), Src::S(46));
    a.v_mul_f32(26, Src::V(25), Src::V(25));
    a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
    a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
    a.v_rsq_f32(26, Src::V(26));
    a.v_mul_f32(23, Src::V(23), Src::V(26));
    a.v_mul_f32(24, Src::V(24), Src::V(26));
    a.v_mul_f32(25, Src::V(25), Src::V(26));
    a.v_cmp_eq_u32(Src::InlineInt(2), Src::V(8));
    a.v_cndmask_b32(33, Src::V(33), Src::V(23));
    a.v_cndmask_b32(34, Src::V(34), Src::V(24));
    a.v_cndmask_b32(35, Src::V(35), Src::V(25));

    // Sphere 2 normal (hit == 3)
    a.v_sub_f32(23, Src::V(16), Src::S(48));
    a.v_sub_f32(24, Src::V(17), Src::S(49));
    a.v_sub_f32(25, Src::V(18), Src::S(50));
    a.v_mul_f32(26, Src::V(25), Src::V(25));
    a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
    a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
    a.v_rsq_f32(26, Src::V(26));
    a.v_mul_f32(23, Src::V(23), Src::V(26));
    a.v_mul_f32(24, Src::V(24), Src::V(26));
    a.v_mul_f32(25, Src::V(25), Src::V(26));
    a.v_cmp_eq_u32(Src::InlineInt(3), Src::V(8));
    a.v_cndmask_b32(33, Src::V(33), Src::V(23));
    a.v_cndmask_b32(34, Src::V(34), Src::V(24));
    a.v_cndmask_b32(35, Src::V(35), Src::V(25));

    // Torus normal (hit == 4)
    a.v_sub_f32(23, Src::V(16), Src::S(52));
    a.v_sub_f32(24, Src::V(17), Src::S(53));
    a.v_sub_f32(25, Src::V(18), Src::S(54));
    a.v_mul_f32(26, Src::V(25), Src::V(25));
    a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(1e-4));
    a.v_sqrt_f32(26, Src::V(26));
    a.v_rcp_f32(26, Src::V(26));
    a.v_fma_f32(26, Src::S(55), Src::V(26), Src::f32_val(0.0));
    a.v_sub_f32(26, Src::f32_val(1.0), Src::V(26)); // k = 1 - R_major / rxz
    a.v_mul_f32(23, Src::V(23), Src::V(26));
    a.v_mul_f32(25, Src::V(25), Src::V(26));
    a.v_mul_f32(27, Src::V(25), Src::V(25));
    a.v_fma_f32(27, Src::V(24), Src::V(24), Src::V(27));
    a.v_fma_f32(27, Src::V(23), Src::V(23), Src::V(27));
    a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
    a.v_rsq_f32(27, Src::V(27));
    a.v_mul_f32(23, Src::V(23), Src::V(27));
    a.v_mul_f32(24, Src::V(24), Src::V(27));
    a.v_mul_f32(25, Src::V(25), Src::V(27));
    a.v_cmp_eq_u32(Src::InlineInt(4), Src::V(8));
    a.v_cndmask_b32(33, Src::V(33), Src::V(23));
    a.v_cndmask_b32(34, Src::V(34), Src::V(24));
    a.v_cndmask_b32(35, Src::V(35), Src::V(25));

    // Checkerboard floor parity (v_floor_f32 / v_fract_f32) and structured CBV material index v36 (8..13)
    a.v_add_f32(23, Src::V(16), Src::f32_val(0.001));
    a.v_floor_f32(23, Src::V(23));
    a.v_add_f32(24, Src::V(18), Src::f32_val(0.001));
    a.v_floor_f32(24, Src::V(24));
    a.v_add_f32(23, Src::V(23), Src::V(24));
    a.v_mul_f32(23, Src::V(23), Src::f32_val(0.5));
    a.v_fract_f32(23, Src::V(23));
    a.v_cmp_gt_f32(Src::V(23), Src::f32_val(0.25));
    a.v_cndmask_b32(25, Src::InlineInt(9), Src::InlineInt(10)); // light=9, dark=10

    a.v_mov_b32(36, Src::InlineInt(8)); // default sky row 8
    a.v_cmp_eq_u32(Src::InlineInt(1), Src::V(8));
    a.v_cndmask_b32(36, Src::V(36), Src::V(25));
    a.v_cmp_eq_u32(Src::InlineInt(2), Src::V(8));
    a.v_cndmask_b32(36, Src::V(36), Src::InlineInt(11));
    a.v_cmp_eq_u32(Src::InlineInt(3), Src::V(8));
    a.v_cndmask_b32(36, Src::V(36), Src::InlineInt(12));
    a.v_cmp_eq_u32(Src::InlineInt(4), Src::V(8));
    a.v_cndmask_b32(36, Src::V(36), Src::InlineInt(13));

    // Divergent per-pixel indexed structured buffer load from CBV V# (stride 16) -> v[40:43]
    a.buffer_load_dwordx4_idxen(40, 36, 12, 0);

    // 10-step soft shadow march (objects only):
    //   shadow origin = p + 0.02 * n in v[44:46], st in v47, shadow in v48
    a.v_fma_f32(44, Src::f32_val(0.02), Src::V(33), Src::V(16));
    a.v_fma_f32(45, Src::f32_val(0.02), Src::V(34), Src::V(17));
    a.v_fma_f32(46, Src::f32_val(0.02), Src::V(35), Src::V(18));
    a.v_mov_b32(47, Src::f32_val(0.03));
    a.v_mov_b32(48, Src::f32_val(1.0));
    a.s_mov_b32(58, Src::InlineInt(0));

    let shadow_loop = a.label();
    a.bind(shadow_loop);
    a.v_fma_f32(16, Src::V(47), Src::S(40), Src::V(44));
    a.v_fma_f32(17, Src::V(47), Src::S(41), Src::V(45));
    a.v_fma_f32(18, Src::V(47), Src::S(42), Src::V(46));

    emit_objects_sdf(&mut a);

    a.v_min_f32(23, Src::V(20), Src::V(21));
    a.v_min_f32(23, Src::V(23), Src::V(22)); // sd
    a.v_rcp_f32(24, Src::V(47)); // 1 / st
    a.v_mul_f32(25, Src::f32_val(8.0), Src::V(23));
    a.v_mul_f32(25, Src::V(25), Src::V(24));
    a.v_med3_f32(25, Src::V(25), Src::f32_val(0.0), Src::f32_val(1.0)); // pen
    a.v_min_f32(48, Src::V(48), Src::V(25));
    a.v_max_f32(26, Src::V(23), Src::f32_val(0.06));
    a.v_min_f32(26, Src::V(26), Src::f32_val(0.45));
    a.v_add_f32(47, Src::V(47), Src::V(26));

    a.s_add_u32(58, Src::S(58), Src::InlineInt(1));
    a.s_cmp_lt_u32(Src::S(58), Src::u32_val(SHADOW_STEPS));
    a.s_cbranch_scc1(shadow_loop);

    // If hit == 0, shadow = 1.0
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(48, Src::V(48), Src::f32_val(1.0));

    // Sky color in v[49:51]:
    a.v_mul_f32(23, Src::V(5), Src::f32_val(2.2));
    a.v_med3_f32(23, Src::V(23), Src::f32_val(0.0), Src::f32_val(1.0)); // sky_t
    a.v_sub_f32(24, Src::f32_val(1.0), Src::V(23)); // inv_t
    a.v_mul_f32(25, Src::V(24), Src::V(24));
    a.v_mul_f32(25, Src::V(25), Src::V(24)); // w_horiz = inv_t^3

    // sun_dot = max(dot(rd, light), 0.0)
    a.v_mul_f32(26, Src::V(6), Src::S(42));
    a.v_fma_f32(26, Src::V(5), Src::S(41), Src::V(26));
    a.v_fma_f32(26, Src::V(4), Src::S(40), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(0.0));
    a.v_mul_f32(26, Src::V(26), Src::V(26)); // sd2
    a.v_mul_f32(26, Src::V(26), Src::V(26)); // sd4
    a.v_mul_f32(26, Src::V(26), Src::V(26)); // sd8
    a.v_mul_f32(27, Src::V(26), Src::V(26)); // sd16
    a.v_mul_f32(27, Src::V(27), Src::V(27)); // sd32
    a.v_mul_f32(27, Src::V(27), Src::V(27)); // sd64

    // Subtle animated twilight bands using v_sin_f32 / v_cos_f32 (revolutions):
    a.v_fma_f32(28, Src::V(4), Src::f32_val(0.6), Src::InlineInt(0));
    a.v_fma_f32(28, Src::S(2), Src::f32_val(0.05), Src::V(28));
    a.v_sin_f32(28, Src::V(28));
    a.v_fma_f32(29, Src::V(6), Src::f32_val(0.5), Src::InlineInt(0));
    a.v_fma_f32(29, Src::S(2), Src::f32_val(-0.04), Src::V(29));
    a.v_cos_f32(29, Src::V(29));
    a.v_mul_f32(28, Src::V(28), Src::V(29));
    a.v_fma_f32(28, Src::V(28), Src::f32_val(0.5), Src::f32_val(0.5)); // band
    a.v_mul_f32(28, Src::V(23), Src::V(28)); // sky_t * band

    // Use constant zenith (0.015, 0.035, 0.14) for distance fog on hit pixels,
    // and select row 8 (v[40:42]) on sky misses so buffer_load_dwordx4 stays live.
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(30, Src::f32_val(0.015), Src::V(40)); // zen_r
    a.v_cndmask_b32(31, Src::f32_val(0.035), Src::V(41)); // zen_g
    a.v_cndmask_b32(32, Src::f32_val(0.14), Src::V(42)); // zen_b

    // sky_r = w_horiz * (0.92 - zen_r) + zen_r + sd8 * 0.55 + sd64 * 1.20 + 0.01 * sky_t * band
    a.v_sub_f32(49, Src::f32_val(0.92), Src::V(30));
    a.v_fma_f32(49, Src::V(25), Src::V(49), Src::V(30));
    a.v_fma_f32(49, Src::V(26), Src::f32_val(0.55), Src::V(49));
    a.v_fma_f32(49, Src::V(27), Src::f32_val(1.20), Src::V(49));
    a.v_fma_f32(49, Src::V(28), Src::f32_val(0.01), Src::V(49));

    a.v_sub_f32(50, Src::f32_val(0.42), Src::V(31));
    a.v_fma_f32(50, Src::V(25), Src::V(50), Src::V(31));
    a.v_fma_f32(50, Src::V(26), Src::f32_val(0.35), Src::V(50));
    a.v_fma_f32(50, Src::V(27), Src::f32_val(1.00), Src::V(50));
    a.v_fma_f32(50, Src::V(28), Src::f32_val(0.02), Src::V(50));

    a.v_sub_f32(51, Src::f32_val(0.22), Src::V(32));
    a.v_fma_f32(51, Src::V(25), Src::V(51), Src::V(32));
    a.v_fma_f32(51, Src::V(26), Src::f32_val(0.18), Src::V(51));
    a.v_fma_f32(51, Src::V(27), Src::f32_val(0.75), Src::V(51));
    a.v_fma_f32(51, Src::V(28), Src::f32_val(0.04), Src::V(51));

    // Surface shading (v[52:54]):
    // ndotl = max(dot(N, L), 0.0) in v23
    a.v_mul_f32(23, Src::V(35), Src::S(42));
    a.v_fma_f32(23, Src::V(34), Src::S(41), Src::V(23));
    a.v_fma_f32(23, Src::V(33), Src::S(40), Src::V(23));
    a.v_max_f32(23, Src::V(23), Src::f32_val(0.0));

    // Half vector H = normalize(L - rd)
    a.v_sub_f32(24, Src::S(40), Src::V(4));
    a.v_sub_f32(25, Src::S(41), Src::V(5));
    a.v_sub_f32(26, Src::S(42), Src::V(6));
    a.v_mul_f32(27, Src::V(26), Src::V(26));
    a.v_fma_f32(27, Src::V(25), Src::V(25), Src::V(27));
    a.v_fma_f32(27, Src::V(24), Src::V(24), Src::V(27));
    a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
    a.v_rsq_f32(27, Src::V(27));
    a.v_mul_f32(28, Src::V(35), Src::V(26));
    a.v_fma_f32(28, Src::V(34), Src::V(25), Src::V(28));
    a.v_fma_f32(28, Src::V(33), Src::V(24), Src::V(28));
    a.v_mul_f32(28, Src::V(28), Src::V(27));
    a.v_max_f32(28, Src::V(28), Src::f32_val(0.0)); // ndoth
    a.v_mul_f32(28, Src::V(28), Src::V(28)); // ^2
    a.v_mul_f32(28, Src::V(28), Src::V(28)); // ^4
    a.v_mul_f32(28, Src::V(28), Src::V(28)); // ^8
    a.v_mul_f32(28, Src::V(28), Src::V(28)); // ^16
    a.v_mul_f32(28, Src::V(28), Src::V(28)); // ^32
    a.v_mul_f32(28, Src::V(28), Src::V(43)); // * spec_strength (v43)
    a.v_mul_f32(28, Src::V(28), Src::V(48)); // * shadow (v48) -> spec in v28

    // Fresnel rim: ndotv = max(-dot(N, rd), 0.0)
    a.v_mul_f32(29, Src::V(35), Src::V(6));
    a.v_fma_f32(29, Src::V(34), Src::V(5), Src::V(29));
    a.v_fma_f32(29, Src::V(33), Src::V(4), Src::V(29));
    a.v_sub_f32(29, Src::f32_val(0.0), Src::V(29));
    a.v_max_f32(29, Src::V(29), Src::f32_val(0.0));
    a.v_sub_f32(29, Src::f32_val(1.0), Src::V(29));
    a.v_mul_f32(29, Src::V(29), Src::V(29));
    a.v_mul_f32(29, Src::V(29), Src::V(29)); // (1 - ndotv)^4
    a.v_mul_f32(29, Src::V(29), Src::f32_val(0.45));
    a.v_cmp_gt_u32(Src::V(8), Src::InlineInt(1)); // hit >= 2
    a.v_cndmask_b32(29, Src::f32_val(0.0), Src::V(29)); // rim in v29

    // diff_term = ndotl * shadow * 1.15 + 0.10 in v30
    a.v_mul_f32(30, Src::V(23), Src::V(48));
    a.v_mul_f32(30, Src::V(30), Src::f32_val(1.15));
    a.v_add_f32(30, Src::V(30), Src::f32_val(0.10));

    // surf = albedo * diff_term + spec * (1.0, 0.96, 0.88) + rim * (0.45, 0.55, 0.95)
    a.v_mul_f32(52, Src::V(40), Src::V(30));
    a.v_fma_f32(52, Src::V(28), Src::f32_val(1.0), Src::V(52));
    a.v_fma_f32(52, Src::V(29), Src::f32_val(0.45), Src::V(52));

    a.v_mul_f32(53, Src::V(41), Src::V(30));
    a.v_fma_f32(53, Src::V(28), Src::f32_val(0.96), Src::V(53));
    a.v_fma_f32(53, Src::V(29), Src::f32_val(0.55), Src::V(53));

    a.v_mul_f32(54, Src::V(42), Src::V(30));
    a.v_fma_f32(54, Src::V(28), Src::f32_val(0.88), Src::V(54));
    a.v_fma_f32(54, Src::V(29), Src::f32_val(0.95), Src::V(54));

    // Distance fog: fog = clamp(1.0 - exp2(-0.0085 * LOG2_E * t * t), 0.0, 1.0)
    a.v_mul_f32(31, Src::V(7), Src::V(7));
    a.v_mul_f32(
        31,
        Src::V(31),
        Src::f32_val(-0.0085 * std::f32::consts::LOG2_E),
    );
    a.v_exp_f32(31, Src::V(31));
    a.v_sub_f32(31, Src::f32_val(1.0), Src::V(31));
    a.v_med3_f32(31, Src::V(31), Src::f32_val(0.0), Src::f32_val(1.0));

    a.v_sub_f32(23, Src::V(49), Src::V(52));
    a.v_fma_f32(52, Src::V(31), Src::V(23), Src::V(52));
    a.v_sub_f32(23, Src::V(50), Src::V(53));
    a.v_fma_f32(53, Src::V(31), Src::V(23), Src::V(53));
    a.v_sub_f32(23, Src::V(51), Src::V(54));
    a.v_fma_f32(54, Src::V(31), Src::V(23), Src::V(54));

    // Select sky vs hit surface
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(52, Src::V(52), Src::V(49));
    a.v_cndmask_b32(53, Src::V(53), Src::V(50));
    a.v_cndmask_b32(54, Src::V(54), Src::V(51));

    // Reinhard tonemap + sqrt gamma + clamp [0, 1] into v[55:57]
    for (src, dst) in [(52, 55), (53, 56), (54, 57)] {
        a.v_max_f32(23, Src::V(src), Src::f32_val(0.0));
        a.v_add_f32(24, Src::f32_val(1.0), Src::V(23));
        a.v_rcp_f32(24, Src::V(24));
        a.v_mul_f32(23, Src::V(23), Src::V(24));
        a.v_max_f32(23, Src::V(23), Src::f32_val(0.0));
        a.v_sqrt_f32(23, Src::V(23));
        a.v_med3_f32(dst, Src::V(23), Src::f32_val(0.0), Src::f32_val(1.0));
    }

    // Optional R/B swap when (flags & 1) != 0 -> output pixel in v[64:67]
    a.v_mov_b32(23, Src::S(3));
    a.v_and_b32(23, Src::InlineInt(1), 23);
    a.v_cmp_ne_u32(Src::InlineInt(0), Src::V(23));
    a.v_cndmask_b32(64, Src::V(55), Src::V(57));
    a.v_mov_b32(65, Src::V(56));
    a.v_cndmask_b32(66, Src::V(57), Src::V(55));
    a.v_mov_b32(67, Src::f32_val(1.0));

    // Write final pixel to 2D StorageTexture
    a.image_store_2d_unorm(64, 2, 16);

    // Restore EXEC and terminate
    a.s_mov_b64_exec(56);
    a.s_endpgm();

    a.finish()
}

fn compile_raymarch_shader() -> Result<(SpirvModule, usize)> {
    let (words, inst_count) = assemble_raymarch_shader();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::S(5))?, Input::GroupId(0)),
            (input(Reg::S(6))?, Input::GroupId(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Constants(4), RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
        (3, SgprBinding::Constant { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [8, 8, 1], 0)?;
    ensure!(
        module.required_subgroup_size.is_none(),
        "raymarch shader must keep required_subgroup_size == None, got {:?}",
        module.required_subgroup_size
    );
    Ok((module, inst_count))
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency pure-Rust RGBA PNG writer

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let expected = (width as usize) * (height as usize) * 4;
    ensure!(
        rgba.len() == expected,
        "PNG pixel buffer length mismatch: got {}, expected {expected}",
        rgba.len()
    );

    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0); // filter type 0 (None)
        raw.extend_from_slice(row);
    }

    // Stored zlib stream (RFC 1950 + RFC 1951 uncompressed blocks).
    let mut zlib = Vec::with_capacity(raw.len() + 6 + (raw.len() / 65535 + 1) * 5);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: FCHECK for 0x7801 (no dict, fastest)
    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = u8::from(offset + len == raw.len());
        zlib.push(is_final);
        let len_u16 = len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // color type RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &zlib);
    push_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

// ---------------------------------------------------------------------------
// Shared VkHost compute pipeline + descriptor heap plumbing

struct RaymarchPipeline {
    signature: RootSignatureId,
    pipeline: ComputePipelineId,
    srv_heap: DescriptorHeapId,
    cbv_buf: BufferId,
    cbv_addr: u64,
    inst_count: usize,
    spirv_words: usize,
}

impl RaymarchPipeline {
    fn create(gpu: &dyn HostGpu, initial_time: f32) -> Result<Self> {
        let (module, inst_count) = compile_raymarch_shader()?;
        let spirv_words = module.words.len();

        let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
        let params = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Table {
                shader_register: 1,
                register_space: 0,
                ranges: &table_ranges,
            },
        ];
        let signature = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
        let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let cbv_buf = gpu.create_buffer(
            &BufferDesc::new(
                CBV_BYTES,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let cbv_addr = gpu.buffer_address(cbv_buf)?;
        let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))?;

        let this = Self {
            signature,
            pipeline,
            srv_heap,
            cbv_buf,
            cbv_addr,
            inst_count,
            spirv_words,
        };
        this.update_uniforms(gpu, initial_time)?;
        Ok(this)
    }

    fn update_uniforms(&self, gpu: &dyn HostGpu, time: f32) -> Result<()> {
        let bytes = build_scene_uniforms(time).to_bytes();
        let mut win = gpu.map_buffer(self.cbv_buf, 0, CBV_BYTES)?;
        win.write(0, &bytes)?;
        gpu.unmap_buffer(win);
        Ok(())
    }

    fn bind_output(&self, gpu: &dyn HostGpu, output_view: TextureViewId) -> GpuResult<()> {
        gpu.write_descriptors(
            self.srv_heap,
            0,
            &[
                Descriptor::Buffer(BufferView::structured(self.cbv_addr, CBV_BYTES, CBV_STRIDE)),
                Descriptor::StorageTexture(output_view),
            ],
        )?;
        gpu.descriptors_written(DescriptorRange::new(self.srv_heap, 0, 2));
        Ok(())
    }

    fn record_dispatch(
        &self,
        gpu: &dyn HostGpu,
        list: CommandListId,
        width: u32,
        height: u32,
        time: f32,
        flags: u32,
    ) -> Result<()> {
        gpu.bind_compute_pipeline(list, self.pipeline)?;
        gpu.set_root_constants(
            list,
            RootConstants::new(0, &[width, height, time.to_bits(), flags]),
        )?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(self.srv_heap, 0, 2)]),
        )?;
        let gx = width.div_ceil(8);
        let gy = height.div_ceil(8);
        gpu.dispatch(list, DispatchArgs::new(gx, gy, 1))?;
        Ok(())
    }

    fn destroy(self, gpu: &dyn HostGpu) {
        gpu.destroy_descriptor_heap(self.srv_heap);
        gpu.destroy_buffer(self.cbv_buf);
        gpu.destroy_compute_pipeline(self.pipeline);
        gpu.destroy_root_signature(self.signature);
    }
}

struct OutputTarget {
    texture: TextureId,
    view: TextureViewId,
    #[cfg_attr(not(windows), allow(dead_code))]
    width: u32,
    #[cfg_attr(not(windows), allow(dead_code))]
    height: u32,
}

impl OutputTarget {
    fn create(gpu: &dyn HostGpu, width: u32, height: u32, format: Format) -> GpuResult<Self> {
        let usage = TextureUsage {
            unordered_access: true,
            copy_source: true,
            ..TextureUsage::NONE
        };
        let texture = gpu.create_texture(&TextureDesc::texture_2d(width, height, format, usage))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        Ok(Self {
            texture,
            view,
            width,
            height,
        })
    }

    fn destroy(self, gpu: &dyn HostGpu) {
        gpu.destroy_texture_view(self.view);
        gpu.destroy_texture(self.texture);
    }
}

// ---------------------------------------------------------------------------
// Headless mode: dispatch, readback, CPU reference compare, coverage, PNG dump

fn run_headless_mode(cfg: &Config) -> Result<()> {
    let context = Context::new(cfg.validation, cfg.device, None)?;
    texture::check_features(&context)?;
    let device_name = context.name.clone();
    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);

    let summary = run_headless_on_host(&*host, cfg, &device_name)?;
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("{summary}");
    Ok(())
}

fn run_headless_on_host(gpu: &dyn HostGpu, cfg: &Config, device_name: &str) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};

    let color = SubresourceRange::single(TextureAspect::Color);
    let pipe = RaymarchPipeline::create(gpu, cfg.time)?;
    let target = OutputTarget::create(gpu, cfg.width, cfg.height, Format::R8G8B8A8Unorm)?;
    pipe.bind_output(gpu, target.view)?;

    let row_pitch = cfg.width * 4;
    let total_bytes = u64::from(row_pitch) * u64::from(cfg.height);
    let readback = gpu.create_buffer(
        &BufferDesc::new(total_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let fence = gpu.create_fence(0)?;

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(target.texture, color, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    pipe.record_dispatch(gpu, list, cfg.width, cfg.height, cfg.time, 0)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            target.texture,
            color,
            UnorderedAccess,
            CopySource,
        )],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: target.texture,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(cfg.width, cfg.height),
        },
    )?;
    gpu.end_command_list(list)?;

    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut gpu_bytes = vec![0u8; total_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, total_bytes)?;
        win.read(0, &mut gpu_bytes)?;
        gpu.unmap_buffer(win);
    }

    if let Some(path) = &cfg.dump_png {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let png = encode_rgba_png(cfg.width, cfg.height, &gpu_bytes)?;
        std::fs::write(path, png)?;
    }

    // Compare pixel-by-pixel against exact CPU reference and count scene regions.
    let uniforms = build_scene_uniforms(cfg.time);
    let mut max_delta = 0u8;
    let mut sum_abs_delta = 0u64;
    let mut unique_colors: HashSet<[u8; 4]> = HashSet::new();
    let mut sky_count = 0u32;
    let mut floor_light_count = 0u32;
    let mut floor_dark_count = 0u32;
    let mut shadow_count = 0u32;
    let mut diffuse_count = 0u32;
    let mut specular_count = 0u32;

    for y in 0..cfg.height {
        for x in 0..cfg.width {
            let idx = ((y * cfg.width + x) * 4) as usize;
            let got = [
                gpu_bytes[idx],
                gpu_bytes[idx + 1],
                gpu_bytes[idx + 2],
                gpu_bytes[idx + 3],
            ];
            let (want, region) = cpu_trace_pixel(x, y, cfg.width, cfg.height, cfg.time, &uniforms);

            unique_colors.insert(got);
            match region {
                PixelRegion::Sky => sky_count += 1,
                PixelRegion::FloorLight => floor_light_count += 1,
                PixelRegion::FloorDark => floor_dark_count += 1,
                PixelRegion::FloorShadow => shadow_count += 1,
                PixelRegion::SphereDiffuse => diffuse_count += 1,
                PixelRegion::Specular => specular_count += 1,
            }

            for c in 0..4 {
                let d = got[c].abs_diff(want[c]);
                max_delta = max_delta.max(d);
                sum_abs_delta += u64::from(d);
            }
        }
    }

    let mean_abs_delta = sum_abs_delta as f64 / (total_bytes as f64);

    ensure!(
        max_delta <= 2,
        "GPU vs CPU reference max_channel_delta={max_delta} > 2 (mean_abs_delta={mean_abs_delta:.4})"
    );
    ensure!(sky_count > 0, "scene coverage missing sky pixels");
    ensure!(
        floor_light_count > 0,
        "scene coverage missing light checkerboard floor pixels"
    );
    ensure!(
        floor_dark_count > 0,
        "scene coverage missing dark checkerboard floor pixels"
    );
    ensure!(
        shadow_count > 0,
        "scene coverage missing shadowed floor pixels"
    );
    ensure!(
        diffuse_count > 0,
        "scene coverage missing lit sphere diffuse pixels"
    );
    ensure!(
        specular_count > 0,
        "scene coverage missing specular highlight pixels"
    );

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    target.destroy(gpu);
    let inst_count = pipe.inst_count;
    let spirv_words = pipe.spirv_words;
    pipe.destroy(gpu);

    Ok(format!(
        "device: {device_name} | VkHost | raymarch {}x{} ({inst_count} GFX10 insts -> {spirv_words} SPIR-V words) | max_delta={max_delta} | mean_abs_delta={mean_abs_delta:.4} | unique={} | regions(sky={sky_count}, floor_light={floor_light_count}, floor_dark={floor_dark_count}, shadow={shadow_count}, diffuse={diffuse_count}, specular={specular_count}) | 0 validation errors",
        cfg.width,
        cfg.height,
        unique_colors.len(),
    ))
}

// ---------------------------------------------------------------------------
// Live animated swapchain window mode (--window): shared render loop

#[cfg(any(windows, target_os = "macos"))]
mod windowed {
    use std::time::Instant;

    use anyhow::{anyhow, Result};
    use gantry_host::display::{self, FrameAction};
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureCopy,
        TextureSubresource,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, ResourceState, SubresourceRange, TextureAspect,
    };
    use gantry_host_api::swapchain::{PresentMode, SurfaceTarget, SwapchainDesc};
    use gantry_host_api::{BufferId, GpuError, HostGpu};

    use super::{Config, OutputTarget, RaymarchPipeline, DEADLINE_NS};

    /// Window operations the shared render loop needs, in backing pixels.
    pub(crate) trait WindowOps {
        /// Target the swapchain presents to.
        fn surface_target(&self) -> SurfaceTarget;
        /// Current drawable size in backing pixels.
        fn pixel_size(&mut self) -> (u32, u32);
        /// Whether the window is minimised/hidden (no drawable to acquire).
        fn is_suspended(&mut self) -> bool;
        /// Pump queued events; `false` once quit was requested.
        fn pump(&mut self) -> bool;
        /// Wait for something to change while suspended.
        fn wait_suspended(&mut self);
        /// Optional privacy-safe window label for the summary line.
        fn summary_label(&mut self) -> Option<String> {
            None
        }
    }

    fn create_bound_output(
        gpu: &dyn HostGpu,
        pipe: &RaymarchPipeline,
        width: u32,
        height: u32,
        format: Format,
    ) -> gantry_host_api::GpuResult<OutputTarget> {
        let out = OutputTarget::create(gpu, width, height, format)?;
        if let Err(err) = pipe.bind_output(gpu, out.view) {
            out.destroy(gpu);
            return Err(err);
        }
        Ok(out)
    }

    struct TargetState {
        output: OutputTarget,
        swap_format: Format,
        swap_rb: u32,
        staging: Option<BufferId>,
        output_in_common: bool,
        staging_in_common: bool,
    }

    impl TargetState {
        fn create(
            gpu: &dyn HostGpu,
            pipe: &RaymarchPipeline,
            width: u32,
            height: u32,
            format: Format,
        ) -> Result<Self> {
            let (output, swap_rb, staging) =
                match create_bound_output(gpu, pipe, width, height, format) {
                    Ok(out) => (out, 0, None),
                    Err(GpuError::Unsupported(_)) => {
                        // Swapchain format lacks storage support; render into R8G8B8A8Unorm
                        // with swap_rb=1 when swapchain is BGRA and blit via staging buffer.
                        let out =
                            create_bound_output(gpu, pipe, width, height, Format::R8G8B8A8Unorm)?;
                        let swap_rb = u32::from(matches!(
                            format,
                            Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb
                        ));
                        let size = u64::from(width) * u64::from(height) * 4;
                        let staging = gpu.create_buffer(&BufferDesc::new(
                            size,
                            BufferUsage {
                                copy_source: true,
                                copy_dest: true,
                                ..BufferUsage::NONE
                            },
                        ))?;
                        (out, swap_rb, Some(staging))
                    }
                    Err(e) => return Err(e.into()),
                };
            Ok(Self {
                output,
                swap_format: format,
                swap_rb,
                staging,
                output_in_common: true,
                staging_in_common: true,
            })
        }

        fn destroy(self, gpu: &dyn HostGpu) {
            if let Some(buf) = self.staging {
                gpu.destroy_buffer(buf);
            }
            self.output.destroy(gpu);
        }
    }

    fn resize_swapchain_and_targets(
        gpu: &dyn HostGpu,
        swapchain: gantry_host_api::SwapchainId,
        pipe: &RaymarchPipeline,
        width: u32,
        height: u32,
        state: &mut Option<TargetState>,
    ) -> Result<gantry_host_api::swapchain::SwapchainInfo> {
        gpu.wait_idle()?;
        let info = gpu.resize_swapchain(swapchain, width, height)?;
        if !info.is_empty() {
            let needs_recreate = state.as_ref().is_none_or(|s| {
                info.width != s.output.width
                    || info.height != s.output.height
                    || info.format != s.swap_format
            });
            if needs_recreate {
                if let Some(prev) = state.take() {
                    prev.destroy(gpu);
                }
                *state = Some(TargetState::create(
                    gpu,
                    pipe,
                    info.width,
                    info.height,
                    info.format,
                )?);
            }
        }
        Ok(info)
    }

    pub(crate) fn render_loop(
        gpu: &dyn HostGpu,
        ops: &mut dyn WindowOps,
        cfg: &Config,
        device_name: &str,
    ) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, Present, UnorderedAccess};

        let (cw, ch) = ops.pixel_size();
        let mut swap_desc = SwapchainDesc::new(
            ops.surface_target(),
            cw.max(1),
            ch.max(1),
            Format::R8G8B8A8Unorm,
        )
        .with_present_mode(cfg.present_mode);
        let swapchain = match gpu.create_swapchain(&swap_desc) {
            Ok(swapchain) => swapchain,
            Err(GpuError::Unsupported("present mode")) => {
                println!(
                    "present mode {:?} unavailable; retrying with fifo",
                    cfg.present_mode
                );
                swap_desc = swap_desc.with_present_mode(PresentMode::Fifo);
                gpu.create_swapchain(&swap_desc)?
            }
            Err(error) => return Err(error.into()),
        };
        let mut info = gpu.swapchain_info(swapchain)?;

        let pipe = RaymarchPipeline::create(gpu, cfg.time)?;
        let mut target_state = Some(TargetState::create(
            gpu,
            &pipe,
            info.width,
            info.height,
            info.format,
        )?);

        let list = gpu.create_command_list(CommandListKind::Compute)?;
        let fence = gpu.create_fence(0)?;
        let mut fence_val = 0u64;
        let color = SubresourceRange::single(TextureAspect::Color);

        let start = Instant::now();
        let mut presented_frames = 0u32;

        let looped = (|| -> Result<()> {
            loop {
                if cfg.frames != 0 && presented_frames >= cfg.frames {
                    break;
                }
                if !ops.pump() {
                    break;
                }
                let (cur_w, cur_h) = ops.pixel_size();
                if ops.is_suspended() || cur_w == 0 || cur_h == 0 {
                    ops.wait_suspended();
                    continue;
                }
                match display::frame_action((cur_w, cur_h), &info) {
                    FrameAction::Suspend => {
                        ops.wait_suspended();
                        continue;
                    }
                    FrameAction::Resize => {
                        info = resize_swapchain_and_targets(
                            gpu,
                            swapchain,
                            &pipe,
                            cur_w,
                            cur_h,
                            &mut target_state,
                        )?;
                        continue;
                    }
                    FrameAction::Draw => {}
                }

                let acquired = match gpu.acquire_next_image(swapchain, Some(DEADLINE_NS)) {
                    Ok(img) => img,
                    Err(GpuError::OutOfDate) => {
                        info = resize_swapchain_and_targets(
                            gpu,
                            swapchain,
                            &pipe,
                            cur_w,
                            cur_h,
                            &mut target_state,
                        )?;
                        continue;
                    }
                    Err(e) => return Err(e.into()),
                };

                let state = target_state
                    .as_mut()
                    .ok_or_else(|| anyhow!("missing swapchain output target"))?;

                let t = cfg.time + start.elapsed().as_secs_f32();
                pipe.update_uniforms(gpu, t)?;

                gpu.begin_command_list(list)?;
                let out_before = if state.output_in_common {
                    Common
                } else {
                    CopySource
                };
                gpu.barriers(
                    list,
                    &[Barrier::texture(
                        state.output.texture,
                        color,
                        out_before,
                        UnorderedAccess,
                    )],
                )?;
                state.output_in_common = false;

                pipe.record_dispatch(gpu, list, info.width, info.height, t, state.swap_rb)?;

                gpu.barriers(
                    list,
                    &[
                        Barrier::texture(state.output.texture, color, UnorderedAccess, CopySource),
                        Barrier::texture(acquired.texture, color, Present, CopyDest),
                    ],
                )?;

                if let Some(buf) = state.staging {
                    let buf_before = if state.staging_in_common {
                        Common
                    } else {
                        CopySource
                    };
                    gpu.barriers(list, &[Barrier::buffer(buf, buf_before, CopyDest)])?;
                    state.staging_in_common = false;
                    gpu.copy_texture_to_buffer(
                        list,
                        &BufferTextureCopy {
                            buffer: buf,
                            buffer_offset: 0,
                            row_pitch: info.width * 4,
                            slice_pitch: 0,
                            texture: TextureSubresource::whole(
                                state.output.texture,
                                TextureAspect::Color,
                            ),
                            extent: Extent3::texture_2d(info.width, info.height),
                        },
                    )?;
                    gpu.barriers(list, &[Barrier::buffer(buf, CopyDest, CopySource)])?;
                    gpu.copy_buffer_to_texture(
                        list,
                        &BufferTextureCopy {
                            buffer: buf,
                            buffer_offset: 0,
                            row_pitch: info.width * 4,
                            slice_pitch: 0,
                            texture: TextureSubresource::whole(
                                acquired.texture,
                                TextureAspect::Color,
                            ),
                            extent: Extent3::texture_2d(info.width, info.height),
                        },
                    )?;
                } else {
                    gpu.copy_texture(
                        list,
                        &TextureCopy {
                            src: TextureSubresource {
                                texture: state.output.texture,
                                subresource: color,
                                offset: Offset3::new(0, 0, 0),
                            },
                            dst: TextureSubresource {
                                texture: acquired.texture,
                                subresource: color,
                                offset: Offset3::new(0, 0, 0),
                            },
                            extent: Extent3::texture_2d(info.width, info.height),
                        },
                    )?;
                }

                gpu.barriers(
                    list,
                    &[Barrier::texture(acquired.texture, color, CopyDest, Present)],
                )?;
                gpu.end_command_list(list)?;

                fence_val += 1;
                gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))?;
                gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;

                let present_res = gpu.present(swapchain, acquired)?;
                presented_frames += 1;
                if present_res.out_of_date || present_res.suboptimal {
                    let (nw, nh) = ops.pixel_size();
                    if nw > 0 && nh > 0 {
                        info = resize_swapchain_and_targets(
                            gpu,
                            swapchain,
                            &pipe,
                            nw,
                            nh,
                            &mut target_state,
                        )?;
                    }
                }
            }
            Ok(())
        })();

        let waited = gpu.wait_idle();
        let inst_count = pipe.inst_count;
        let spirv_words = pipe.spirv_words;
        if let Some(state) = target_state.take() {
            state.destroy(gpu);
        }
        pipe.destroy(gpu);
        gpu.destroy_fence(fence);
        gpu.destroy_command_list(list);
        gpu.destroy_swapchain(swapchain);
        looped?;
        waited?;

        let window_label = ops
            .summary_label()
            .map(|label| format!("{label} | "))
            .unwrap_or_default();
        Ok(format!(
            "device: {device_name} | {window_label}VkHost swapchain ({:?}) | raymarch {}x{} ({inst_count} GFX10 insts -> {spirv_words} SPIR-V words) | presented {presented_frames} frames | 0 validation errors",
            info.format, info.width, info.height
        ))
    }
}

// ---------------------------------------------------------------------------
// Live animated Win32 swapchain mode (--window)

#[cfg(windows)]
mod win_imp {
    use std::ffi::c_void;

    use anyhow::{anyhow, ensure, Result};
    use gantry_host::context::{validation_errors, Context, WindowTarget};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::swapchain::SurfaceTarget;
    use gantry_host_api::HostGpu;
    use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::COLOR_WINDOW;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
        GetClientRect, IsIconic, LoadCursorW, PeekMessageW, PostQuitMessage, RegisterClassW,
        ShowWindow, TranslateMessage, WaitMessage, CS_HREDRAW, CS_VREDRAW, IDC_ARROW, MSG,
        PM_REMOVE, SW_SHOW, WM_CLOSE, WM_DESTROY, WM_KEYDOWN, WM_QUIT, WNDCLASSW,
        WS_OVERLAPPEDWINDOW, WS_VISIBLE,
    };

    use super::windowed::{self, WindowOps};
    use super::Config;

    unsafe fn outer_size(width: u32, height: u32) -> (i32, i32) {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRectEx(&mut rect, WS_OVERLAPPEDWINDOW, 0, 0);
        (rect.right - rect.left, rect.bottom - rect.top)
    }

    unsafe fn client_size(hwnd: HWND) -> (u32, u32) {
        let mut rect = std::mem::zeroed::<RECT>();
        GetClientRect(hwnd, &mut rect);
        (
            (rect.right - rect.left).max(0) as u32,
            (rect.bottom - rect.top).max(0) as u32,
        )
    }

    unsafe fn pump() -> bool {
        let mut message = std::mem::zeroed::<MSG>();
        while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            if message.message == WM_QUIT {
                return false;
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        true
    }

    unsafe extern "system" fn wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_CLOSE | WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            WM_KEYDOWN if wparam == 0x1B => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    struct Win32Ops {
        hwnd: HWND,
        hinstance: HINSTANCE,
    }

    impl WindowOps for Win32Ops {
        fn surface_target(&self) -> SurfaceTarget {
            SurfaceTarget::win32(self.hwnd as usize, self.hinstance as usize)
        }

        fn pixel_size(&mut self) -> (u32, u32) {
            // SAFETY: the window is alive for the duration of run_window.
            unsafe { client_size(self.hwnd) }
        }

        fn is_suspended(&mut self) -> bool {
            // SAFETY: IsIconic only queries the state of a live window handle.
            unsafe { IsIconic(self.hwnd) != 0 }
        }

        fn pump(&mut self) -> bool {
            // SAFETY: drains queued Win32 messages for the calling thread.
            unsafe { pump() }
        }

        fn wait_suspended(&mut self) {
            // SAFETY: blocks until a message arrives for the calling thread.
            unsafe {
                WaitMessage();
            }
        }
    }

    pub fn run_window(cfg: &Config) -> Result<()> {
        unsafe {
            let hinstance = GetModuleHandleW(std::ptr::null());
            if hinstance.is_null() {
                return Err(anyhow!("GetModuleHandleW failed"));
            }
            let class: Vec<u16> = "gantry-raymarch-showcase\0".encode_utf16().collect();
            let title: Vec<u16> = "Gantry RDNA2 Raymarcher (GFX10 -> SPIR-V -> VkHost)\0"
                .encode_utf16()
                .collect();
            let wc = WNDCLASSW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: (COLOR_WINDOW as isize + 1) as *mut c_void,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
            };
            if RegisterClassW(&wc) == 0 {
                return Err(anyhow!("RegisterClassW failed"));
            }
            let (win_w, win_h) = outer_size(cfg.width, cfg.height);
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                100,
                80,
                win_w,
                win_h,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinstance,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                return Err(anyhow!("CreateWindowExW failed"));
            }
            ShowWindow(hwnd, SW_SHOW);

            let context = Context::new(
                cfg.validation,
                cfg.device,
                Some(WindowTarget { hwnd, hinstance }),
            )?;
            let device_name = context.name.clone();
            let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
            let mut ops = Win32Ops { hwnd, hinstance };
            let res = windowed::render_loop(&*host, &mut ops, cfg, &device_name);
            // Drop host (device + swapchain + surface) before destroying the Win32 window.
            drop(host);
            DestroyWindow(hwnd);
            pump();
            let summary = res?;
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!("{summary}");
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Live animated macOS CAMetalLayer swapchain mode (--window, RFC 0022)

#[cfg(target_os = "macos")]
mod mac_imp {
    use std::time::Duration;

    use anyhow::{ensure, Result};
    use gantry_host::context::{validation_errors, Context};
    use gantry_host::macos;
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::swapchain::SurfaceTarget;
    use gantry_host_api::HostGpu;

    use super::windowed::{self, WindowOps};
    use super::Config;

    struct MacOps<'a> {
        window: &'a mut macos::Window,
    }

    impl WindowOps for MacOps<'_> {
        fn surface_target(&self) -> SurfaceTarget {
            self.window.surface_target()
        }

        fn pixel_size(&mut self) -> (u32, u32) {
            self.window.pixel_size()
        }

        fn is_suspended(&mut self) -> bool {
            self.window.is_suspended()
        }

        fn pump(&mut self) -> bool {
            self.window.pump_events()
        }

        fn wait_suspended(&mut self) {
            std::thread::sleep(Duration::from_millis(16));
        }

        fn summary_label(&mut self) -> Option<String> {
            let (w, h) = self.window.pixel_size();
            let (lw, lh) = self.window.logical_size();
            let scale = self.window.backing_scale();
            Some(format!(
                "macOS CAMetalLayer {w}x{h} px ({lw}x{lh} pt, scale {scale})"
            ))
        }
    }

    pub fn run_window(cfg: &Config) -> Result<()> {
        let mut window =
            macos::Window::new_pixels("Gantry RDNA2 Raymarcher", cfg.width, cfg.height)?;
        let context = Context::new(cfg.validation, cfg.device, Some(window.window_target()))?;
        let device_name = context.name.clone();
        let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
        let mut ops = MacOps {
            window: &mut window,
        };
        let res = windowed::render_loop(&*host, &mut ops, cfg, &device_name);
        // Drop host (device, swapchain, surface) before the window; read the
        // validation count after that teardown.
        drop(host);
        let summary = res?;
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        println!("{summary}");
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unit tests for GFX10 assembly, SPIR-V emission, PNG writer, and CPU scene

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gfx10_raymarch_shader_emits_portable_compute_root_module() {
        // Invariants: the shader compiles via `emit_compute_root`, leaves
        // `required_subgroup_size` unset so both RDNA3 wave64 and Mesa lavapipe
        // accept it, and declares only RFC 0005 storage-image reflection.
        let (module, _) = compile_raymarch_shader().expect("emit_compute_root");
        assert_eq!(module.words[0], 0x0723_0203);
        assert_eq!(module.required_subgroup_size, None);
        assert!(module
            .texture
            .is_some_and(|t| t.uses_storage_images && !t.uses_images && !t.uses_samplers));
    }

    #[test]
    fn cpu_reference_covers_all_scene_regions() {
        let u = build_scene_uniforms(0.75);
        let mut sky = 0u32;
        let mut floor_light = 0u32;
        let mut floor_dark = 0u32;
        let mut shadow = 0u32;
        let mut diffuse = 0u32;
        let mut specular = 0u32;

        for y in 0..144u32 {
            for x in 0..256u32 {
                let (_, region) = cpu_trace_pixel(x, y, 256, 144, 0.75, &u);
                match region {
                    PixelRegion::Sky => sky += 1,
                    PixelRegion::FloorLight => floor_light += 1,
                    PixelRegion::FloorDark => floor_dark += 1,
                    PixelRegion::FloorShadow => shadow += 1,
                    PixelRegion::SphereDiffuse => diffuse += 1,
                    PixelRegion::Specular => specular += 1,
                }
            }
        }

        assert!(sky > 100, "sky={sky}");
        assert!(floor_light > 100, "floor_light={floor_light}");
        assert!(floor_dark > 100, "floor_dark={floor_dark}");
        assert!(shadow > 50, "shadow={shadow}");
        assert!(diffuse > 100, "diffuse={diffuse}");
        assert!(specular > 5, "specular={specular}");
    }

    #[test]
    fn pure_rust_png_writer_produces_valid_ihdr_idat_iend() {
        let width = 2u32;
        let height = 2u32;
        let pixels = [
            255u8, 0, 128, 255, 0, 255, 64, 255, // row 0
            10, 20, 30, 255, 200, 150, 100, 255, // row 1
        ];
        let png = encode_rgba_png(width, height, &pixels).expect("encode PNG");
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let mut cursor = 8usize;
        let mut ihdr_seen = false;
        let mut iend_seen = false;
        let mut idat_zlib = Vec::new();
        while cursor < png.len() {
            let len = u32::from_be_bytes(png[cursor..cursor + 4].try_into().unwrap()) as usize;
            let tag: [u8; 4] = png[cursor + 4..cursor + 8].try_into().unwrap();
            let data_start = cursor + 8;
            let data_end = data_start + len;
            let crc = u32::from_be_bytes(png[data_end..data_end + 4].try_into().unwrap());
            assert_eq!(
                crc,
                crc32(&png[cursor + 4..data_end]),
                "CRC mismatch on chunk {:?}",
                std::str::from_utf8(&tag)
            );
            let payload = &png[data_start..data_end];
            match &tag {
                b"IHDR" => {
                    assert!(!ihdr_seen, "duplicate IHDR");
                    assert_eq!(payload.len(), 13);
                    assert_eq!(&payload[0..4], &width.to_be_bytes());
                    assert_eq!(&payload[4..8], &height.to_be_bytes());
                    assert_eq!(&payload[8..13], &[8, 6, 0, 0, 0]);
                    ihdr_seen = true;
                }
                b"IDAT" => idat_zlib.extend_from_slice(payload),
                b"IEND" => {
                    assert_eq!(len, 0);
                    assert_eq!(data_end + 4, png.len());
                    iend_seen = true;
                }
                other => panic!("unexpected PNG chunk {other:?}"),
            }
            cursor = data_end + 4;
        }
        assert!(ihdr_seen && iend_seen && !idat_zlib.is_empty());

        // Decode stored zlib/DEFLATE stream and verify Adler-32 + round-tripped RGBA rows.
        assert_eq!(&idat_zlib[0..2], &[0x78, 0x01]);
        let mut zpos = 2usize;
        let deflate_end = idat_zlib.len() - 4;
        let mut raw = Vec::new();
        loop {
            let bfinal = idat_zlib[zpos];
            zpos += 1;
            let len = u16::from_le_bytes(idat_zlib[zpos..zpos + 2].try_into().unwrap());
            let nlen = u16::from_le_bytes(idat_zlib[zpos + 2..zpos + 4].try_into().unwrap());
            assert_eq!(len, !nlen);
            zpos += 4;
            raw.extend_from_slice(&idat_zlib[zpos..zpos + len as usize]);
            zpos += len as usize;
            if bfinal & 1 != 0 {
                break;
            }
        }
        assert_eq!(zpos, deflate_end);
        let stored_adler = u32::from_be_bytes(idat_zlib[deflate_end..].try_into().unwrap());
        assert_eq!(stored_adler, adler32(&raw));

        let row_stride = (width as usize) * 4 + 1;
        assert_eq!(raw.len(), row_stride * (height as usize));
        let mut decoded_rgba = Vec::with_capacity(pixels.len());
        for row in raw.chunks_exact(row_stride) {
            assert_eq!(row[0], 0);
            decoded_rgba.extend_from_slice(&row[1..]);
        }
        assert_eq!(decoded_rgba.as_slice(), &pixels);
    }
}
