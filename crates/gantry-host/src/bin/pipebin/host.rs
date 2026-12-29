//! The same extension through the host: two hosts, each on a device of its own,
//! share one in-memory store. The first compiles and captures, the second must
//! find every pipeline by its key.

use super::{shaders, Args};
use anyhow::{anyhow, bail, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::handle::RootSignatureId;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthBias, DepthState, GraphicsPipelineDesc, MeshPipelineDesc,
    MeshPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    GpuError, HostGpu, PipelineBinary, PipelineBinaryStore, PipelineContent, PipelineOrigin,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The driver's key and the host's content hash.
type Name = (Vec<u8>, PipelineContent);

/// The counters of [`Memory`], in the order they are printed.
const COUNTERS: [&str; 9] = [
    "store",
    "driver",
    "old",
    "old_unsaved",
    "compiled",
    "old_asked",
    "refused",
    "modules",
    "captured",
];
const STORE: usize = 0;
const DRIVER: usize = 1;
const OLD: usize = 2;
const OLD_UNSAVED: usize = 3;
const COMPILED: usize = 4;
const OLD_ASKED: usize = 5;
const REFUSED: usize = 6;
const MODULES: usize = 7;
const CAPTURED: usize = 8;

#[derive(Default)]
struct Memory {
    records: Mutex<HashMap<Name, Vec<PipelineBinary>>>,
    /// The driver cache an earlier version of the application would have saved.
    old: Vec<u8>,
    counters: [AtomicUsize; 9],
}

impl Memory {
    fn count(&self, counter: usize) {
        self.counters[counter].fetch_add(1, Ordering::Relaxed);
    }
}

impl PipelineBinaryStore for Memory {
    fn open(&self, _driver_key: &[u8]) -> std::io::Result<()> {
        Ok(())
    }

    fn load(&self, pipeline_key: &[u8], content: &PipelineContent) -> Option<Vec<PipelineBinary>> {
        self.records
            .lock()
            .ok()?
            .get(&(pipeline_key.to_vec(), *content))
            .cloned()
    }

    fn wants(&self, _pipeline_key: &[u8], _content: &PipelineContent) -> bool {
        true
    }

    fn save(&self, pipeline_key: &[u8], content: &PipelineContent, binaries: Vec<PipelineBinary>) {
        if let Ok(mut records) = self.records.lock() {
            records.insert((pipeline_key.to_vec(), *content), binaries);
        }
    }

    fn old_cache(&self) -> Option<Vec<u8>> {
        self.count(OLD_ASKED);
        Some(self.old.clone())
    }

    fn made(&self, origin: PipelineOrigin) {
        match origin {
            PipelineOrigin::Store => self.count(STORE),
            PipelineOrigin::DriverBinaries => self.count(DRIVER),
            PipelineOrigin::OldCache { saved } => {
                self.count(OLD);
                if !saved {
                    self.count(OLD_UNSAVED);
                }
            }
            PipelineOrigin::Compiled { captured } => {
                self.count(COMPILED);
                if captured {
                    self.count(CAPTURED);
                }
            }
        }
    }

    fn module_created(&self) {
        self.count(MODULES);
    }

    fn refused(&self, _pipeline_key: &[u8], _content: &PipelineContent) {
        self.count(REFUSED);
    }
}

/// Run `create` with each lane count until the host takes one. A refused size
/// is not a failure: the device may pin none.
fn pinned(what: &str, mut create: impl FnMut(u32) -> Result<(), GpuError>) -> Result<usize> {
    for size in [64, 32, 8] {
        match create(size) {
            Ok(()) => {
                println!("[pipebin] arm=host {what} pinned to {size} lanes");
                return Ok(1);
            }
            Err(GpuError::Unsupported(_) | GpuError::InvalidArgument(_)) => {}
            Err(error) => return Err(error.into()),
        }
    }
    println!("[pipebin] arm=host {what} not pinned on this device");
    Ok(0)
}

/// A rect list adds a geometry stage of the host's own.
fn rect_list(
    host: &VkHost,
    root: RootSignatureId,
    [head, tail]: [u64; 2],
    ops: u32,
) -> Result<usize> {
    let vertex = shaders::vertex(head, ops, true)?;
    let fragment = shaders::fragment(tail, ops, true)?;
    let shader = |stage, words| ShaderDesc::new(stage, ShaderCode::Spirv(words), "main");
    let made = host.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: root,
        vertex: shader(ShaderStage::Vertex, &vertex),
        fragment: shader(ShaderStage::Fragment, &fragment),
        vertices: &[],
        topology: PrimitiveTopology::RectList,
        render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    });
    match made {
        Ok(_) => Ok(1),
        Err(GpuError::Unsupported(what)) => {
            println!("[pipebin] arm=host rect list: {what}");
            Ok(0)
        }
        Err(error) => Err(error.into()),
    }
}

/// Compute, graphics with two blend states, mesh where the host has it, and a
/// compute and a mesh pipeline with a required subgroup size, whose stages chain
/// two structures.
fn create_all(host: &VkHost, args: &Args, base: u64) -> Result<usize> {
    let root = host.create_root_signature(&RootSignatureDesc {
        parameters: &[],
        static_samplers: &[],
    })?;
    let mesh = host.features().mesh_shaders;
    let mut created = 0;
    for set in 0..u64::from(args.sets) {
        let seed = |stage: u64| base.wrapping_mul(1_000_003) ^ (set << 8 | stage);
        let compute = shaders::compute_alone(seed(0), args.ops)?;
        let vertex = shaders::vertex(seed(1), args.ops, true)?;
        let fragment = shaders::fragment(seed(2), args.ops, true)?;
        let shader = |stage, words| ShaderDesc::new(stage, ShaderCode::Spirv(words), "main");
        host.create_compute_pipeline(&ComputePipelineDesc::new(
            root,
            shader(ShaderStage::Compute, &compute),
        ))?;
        created += 1;
        let plain = RenderTargetState::new(Format::R8G8B8A8Unorm);
        let mut masked = plain;
        masked.format = Format::R16G16B16A16Float;
        for target in [plain, masked] {
            host.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: root,
                vertex: shader(ShaderStage::Vertex, &vertex),
                fragment: shader(ShaderStage::Fragment, &fragment),
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[target],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            created += 1;
        }
        if mesh {
            let head = shaders::mesh(seed(3), args.ops, true)?;
            host.create_mesh_pipeline(&MeshPipelineDesc {
                root_signature: root,
                task: None,
                mesh: shader(ShaderStage::Mesh, &head),
                fragment: shader(ShaderStage::Fragment, &fragment),
                render_targets: &[plain],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            created += 1;
        }
    }
    let shader = |stage, words| ShaderDesc::new(stage, ShaderCode::Spirv(words), "main");
    let seed = |stage: u64| base.wrapping_mul(1_000_003) ^ (1 << 32 | stage);
    let compute = shaders::compute_alone(seed(4), args.ops)?;
    created += pinned("compute", |size| {
        let desc = ComputePipelineDesc::new(root, shader(ShaderStage::Compute, &compute));
        host.create_compute_pipeline(&desc.with_subgroup_size(size))
            .map(drop)
    })?;
    if mesh {
        let head = shaders::mesh(seed(5), args.ops, true)?;
        let fragment = shaders::fragment(seed(6), args.ops, true)?;
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        created += pinned("mesh", |size| {
            host.create_mesh_pipeline_ex(&MeshPipelineDescEx {
                base: MeshPipelineDesc {
                    root_signature: root,
                    task: None,
                    mesh: shader(ShaderStage::Mesh, &head),
                    fragment: shader(ShaderStage::Fragment, &fragment),
                    render_targets: &targets,
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                },
                subgroup_size: Some(size),
                fragment_subgroup_size: None,
                depth_bias: DepthBias::NONE,
                render_target_slots: None,
            })
            .map(drop)
        })?;
    }
    created += rect_list(host, root, [seed(7), seed(8)], args.ops)?;
    Ok(created)
}

/// A host of its own, or `None` where the device keeps no binaries.
fn host(args: &Args) -> Result<Option<VkHost>> {
    let context = Context::new(args.validation, args.device, None)?;
    let host = VkHost::new(context).map_err(|error| anyhow!("VkHost: {error}"))?;
    Ok(host.features().pipeline_binaries.then_some(host))
}

/// The way from a driver cache to a store: fill a cache as a version without
/// the store would, then create the same pipelines with an empty store and that
/// cache, again with the store so filled, once more with one record gone, and
/// then pipelines that neither holds. Give a `--seed` not used before, or the
/// driver's own cache still holds the last ones.
pub fn run(args: &Args) -> Result<()> {
    let Some(before) = host(args)? else {
        println!("[pipebin] arm=host not supported: the host keeps its pipeline cache");
        return Ok(());
    };
    create_all(&before, args, args.seed)?;
    let store = Arc::new(Memory {
        old: before.pipeline_cache_data()?,
        ..Memory::default()
    });
    drop(before);
    // Whether the store holds every pipeline once the first step is done.
    let mut complete = false;
    for step in ["migrate", "again", "one-short", "new"] {
        if step == "one-short" {
            if let Ok(mut records) = store.records.lock() {
                if let Some(name) = records.keys().next().cloned() {
                    records.remove(&name);
                }
            }
        }
        let Some(host) = host(args)? else {
            bail!("the second device keeps no binaries");
        };
        host.set_pipeline_binary_store(store.clone())?;
        let counts = || {
            store
                .counters
                .each_ref()
                .map(|counter| counter.load(Ordering::Relaxed))
        };
        let start = counts();
        let base = args.seed.wrapping_add(u64::from(step == "new"));
        let created = create_all(&host, args, base)?;
        let now = counts();
        let made: [usize; 9] = std::array::from_fn(|at| now[at] - start[at]);
        let shown: Vec<String> = COUNTERS
            .iter()
            .zip(made)
            .map(|(name, count)| format!("{name}={count}"))
            .collect();
        println!(
            "[pipebin] arm=host step={step} pipelines={created} {}",
            shown.join(" ")
        );
        if made[MODULES] > 0 || made[REFUSED] > 0 {
            bail!("a shader module was created or a record refused");
        }
        if step == "new" {
            continue;
        }
        if made[COMPILED] > 0 {
            bail!("a pipeline the old cache holds was compiled");
        }
        if step == "migrate" {
            complete = made[OLD_UNSAVED] == 0;
        } else if complete {
            let short = usize::from(step == "one-short");
            if made[STORE] != created - short || made[DRIVER] + made[OLD] != short {
                bail!("the store did not give what it held");
            }
            if made[OLD_ASKED] != made[OLD] {
                bail!("the old cache was read without being needed");
            }
        }
    }
    if args.validation && validation_errors() > 0 {
        bail!("{} Vulkan validation error(s)", validation_errors());
    }
    Ok(())
}
