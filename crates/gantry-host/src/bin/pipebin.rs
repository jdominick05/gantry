//! Pipelines kept as `VK_KHR_pipeline_binary` data against pipelines from a
//! `VkPipelineCache`: creation time, private memory, and what a second state of
//! the same shaders costs.
//!
//! ```text
//! cargo run --release --features wgsl --bin pipebin -- [--device N]
//!     [--validation] [--sets N] [--ops N] [--file PATH]
//! ```
//!
//! Each way runs in a process of its own, so one does not leave memory or
//! driver state for the next, and each makes shaders from a new seed, so the
//! driver's disk cache cannot answer: `shared` creates into one
//! `VkPipelineCache`, `plain` with none, `capture` with none and the capture
//! flag, keeping the binaries, and `replay` creates `capture`'s pipelines from
//! those bytes. Compute, graphics and mesh shaders are made in `--sets` sets of
//! five pipelines each: state 0, then four other states of the same shaders.

#[path = "pipebin/arm.rs"]
mod arm;
#[path = "pipebin/memory.rs"]
mod memory;
#[path = "pipebin/shaders.rs"]
mod shaders;

use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;

const ARMS: [&str; 4] = ["shared", "plain", "capture", "replay"];

struct Args {
    device: Option<usize>,
    validation: bool,
    sets: u32,
    ops: u32,
    file: Option<PathBuf>,
    arm: Option<String>,
    seed: u64,
}

fn parse() -> Result<Args> {
    let mut args = Args {
        device: None,
        validation: false,
        sets: 20,
        ops: 150,
        file: None,
        arm: None,
        seed: 0,
    };
    let mut rest = std::env::args().skip(1);
    while let Some(name) = rest.next() {
        if name == "--validation" {
            args.validation = true;
            continue;
        }
        let value = rest.next().ok_or_else(|| anyhow!("{name} needs a value"))?;
        match name.as_str() {
            "--device" => args.device = Some(value.parse()?),
            "--sets" => args.sets = value.parse()?,
            "--ops" => args.ops = value.parse()?,
            "--file" => args.file = Some(value.into()),
            "--arm" => args.arm = Some(value),
            "--seed" => args.seed = value.parse()?,
            _ => bail!("unknown argument {name}"),
        }
    }
    Ok(args)
}

fn main() -> Result<()> {
    let args = parse()?;
    match &args.arm {
        Some(arm) => {
            let file = args
                .file
                .as_deref()
                .ok_or_else(|| anyhow!("--arm needs --file"))?;
            arm::run(&args, arm, file)
        }
        None => run_all(&args),
    }
}

fn run_all(args: &Args) -> Result<()> {
    let kept = args.file.clone();
    let file = kept.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("gantry-pipebin-{}.bin", std::process::id()))
    });
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u64;
    let exe = std::env::current_exe()?;
    let mut failed = Vec::new();
    for (index, arm) in (0u64..).zip(ARMS) {
        // `replay` needs the shaders `capture` made.
        let seed = seed.wrapping_add(index.min(2));
        let mut command = std::process::Command::new(&exe);
        command
            .args(["--arm", arm, "--seed", &seed.to_string()])
            .args(["--sets", &args.sets.to_string()])
            .args(["--ops", &args.ops.to_string()])
            .arg("--file")
            .arg(&file);
        if let Some(device) = args.device {
            command.args(["--device", &device.to_string()]);
        }
        if args.validation {
            command.arg("--validation");
        }
        // The arms after a failed one still run: each is a process of its own,
        // and `replay` alone needs another's file.
        if !command.status()?.success() {
            failed.push(arm);
        }
    }
    if kept.is_none() {
        let _ = std::fs::remove_file(&file);
    }
    if !failed.is_empty() {
        bail!("arm failed: {failed:?}");
    }
    Ok(())
}
