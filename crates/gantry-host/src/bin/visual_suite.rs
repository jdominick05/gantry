//! Headless visual testing suite for Gantry (`gfx10-spv` + `VkHost`).
//!
//! Renders 6 deterministic offscreen capability scenes, asserts non-blank/landmark
//! CPU invariants and zero Vulkan validation errors, and optionally dumps
//! compressed RGBA PNGs via `--dump-dir <dir>`.
//!
//! ```text
//! cargo run --release --bin visual_suite -- [--all] [--scene <name>]... [--list] [--dump-dir <dir>] [--device N] [--validation]
//! ```

use std::path::PathBuf;

use anyhow::{bail, ensure, Context as AnyhowContext, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;

#[path = "visual_suite/common.rs"]
mod common;
#[path = "visual_suite/depth_blend.rs"]
mod depth_blend;
#[path = "visual_suite/gfxstage.rs"]
mod gfxstage;
#[path = "visual_suite/mesh_shader.rs"]
mod mesh_shader;
#[path = "visual_suite/raymarch.rs"]
mod raymarch;
#[path = "visual_suite/textures_formats.rs"]
mod textures_formats;
#[path = "visual_suite/wave_lds.rs"]
mod wave_lds;

use common::{encode_rgba_png, SceneReport};

type SceneFn = fn(&VkHost) -> Result<SceneReport>;

struct SceneEntry {
    name: &'static str,
    width: u32,
    height: u32,
    description: &'static str,
    run: SceneFn,
}

const SCENES: &[SceneEntry] = &[
    SceneEntry {
        name: "raymarch",
        width: raymarch::WIDTH,
        height: raymarch::HEIGHT,
        description: "Compute SDF raymarcher (loops/branches, v_sin/v_cos/v_rsq, BufferView)",
        run: raymarch::run,
    },
    SceneEntry {
        name: "gfxstage",
        width: gfxstage::WIDTH,
        height: gfxstage::HEIGHT,
        description: "VS+PS raster (flip_y, WQM, OpDemoteToHelperInvocation, textured checker)",
        run: gfxstage::run,
    },
    SceneEntry {
        name: "mesh_shader",
        width: mesh_shader::WIDTH,
        height: mesh_shader::HEIGHT,
        description: "VK_EXT_mesh_shader procedural 3D faceted star + depth-tested crystal ribbons",
        run: mesh_shader::run,
    },
    SceneEntry {
        name: "textures_formats",
        width: textures_formats::WIDTH,
        height: textures_formats::HEIGHT,
        description:
            "2x2 bindless heap contact sheet (BC3, mip LOD, samplers, F16/10:10:10:2/sRGB)",
        run: textures_formats::run,
    },
    SceneEntry {
        name: "wave_lds",
        width: wave_lds::WIDTH,
        height: wave_lds::HEIGHT,
        description: "Compute LDS tile exchange + s_wqm_b32 quad wave op + divergent loops",
        run: wave_lds::run,
    },
    SceneEntry {
        name: "depth_blend",
        width: depth_blend::WIDTH,
        height: depth_blend::HEIGHT,
        description: "D32Float depth occlusion, SrcAlpha blend, scissor clip, smooth interp",
        run: depth_blend::run,
    },
];

struct Cli {
    list: bool,
    scenes: Vec<String>,
    dump_dir: Option<PathBuf>,
    device: Option<usize>,
    validation: bool,
}

fn parse_cli(args: &[String]) -> Result<Cli> {
    let mut list = false;
    let mut all = false;
    let mut scenes = Vec::new();
    let mut dump_dir = None;
    let mut device = None;
    let mut validation = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--list" => {
                list = true;
                i += 1;
            }
            "--all" => {
                all = true;
                i += 1;
            }
            "--validation" => {
                validation = true;
                i += 1;
            }
            "--scene" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--scene requires a scene name"))?;
                scenes.push(name.clone());
                i += 2;
            }
            "--dump-dir" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--dump-dir requires a directory path"))?;
                dump_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            "--device" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--device requires a device index"))?;
                device = Some(
                    raw.parse::<usize>()
                        .with_context(|| format!("invalid --device index: {raw}"))?,
                );
                i += 2;
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    ensure!(
        !(all && !scenes.is_empty()),
        "--all cannot be combined with --scene"
    );

    Ok(Cli {
        list,
        scenes,
        dump_dir,
        device,
        validation,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = parse_cli(&args)?;

    if cli.list {
        for entry in SCENES {
            println!(
                "{:<18} {}x{:<4} {}",
                entry.name, entry.width, entry.height, entry.description
            );
        }
        return Ok(());
    }

    let selected: Vec<&SceneEntry> = if cli.scenes.is_empty() {
        SCENES.iter().collect()
    } else {
        let mut out = Vec::with_capacity(cli.scenes.len());
        for name in &cli.scenes {
            let entry = SCENES
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| anyhow::anyhow!("unknown scene '{name}' (use --list)"))?;
            if !out.iter().any(|e: &&SceneEntry| e.name == entry.name) {
                out.push(entry);
            }
        }
        out
    };

    if let Some(dir) = &cli.dump_dir {
        std::fs::create_dir_all(dir)?;
    }

    let context = Context::new(cli.validation, cli.device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;

    for entry in &selected {
        let report = (entry.run)(&host)
            .with_context(|| format!("scene '{}' failed on {device_name}", entry.name))?;
        if let Some(dir) = &cli.dump_dir {
            let png = encode_rgba_png(report.width, report.height, &report.rgba)?;
            let out_path = dir.join(format!("{}.png", report.name));
            std::fs::write(&out_path, &png)?;
            println!(
                "device: {device_name} | scene={} | {} | png={} ({} bytes)",
                report.name,
                report.summary,
                out_path.display(),
                png.len()
            );
        } else {
            println!(
                "device: {device_name} | scene={} | {}",
                report.name, report.summary
            );
        }
    }

    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | visual_suite PASS ({} scene(s), 0 validation errors)",
        selected.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_cli;

    #[test]
    fn parse_cli_rejects_all_with_scene() {
        let args: Vec<String> = ["--all", "--scene", "raymarch"]
            .into_iter()
            .map(String::from)
            .collect();
        let err = parse_cli(&args)
            .err()
            .expect("expected --all + --scene conflict");
        assert!(err
            .to_string()
            .contains("--all cannot be combined with --scene"));
    }

    #[test]
    fn parse_cli_accepts_repeatable_scene_and_flags() {
        let args: Vec<String> = [
            "--scene",
            "wave_lds",
            "--scene",
            "depth_blend",
            "--device",
            "0",
            "--validation",
            "--dump-dir",
            "target/out",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let cli = parse_cli(&args).expect("parse_cli");
        assert_eq!(cli.scenes, vec!["wave_lds", "depth_blend"]);
        assert_eq!(cli.device, Some(0));
        assert!(cli.validation);
        assert_eq!(cli.dump_dir, Some(std::path::PathBuf::from("target/out")));
    }
}
