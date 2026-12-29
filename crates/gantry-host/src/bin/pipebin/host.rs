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
use gantry_host_api::{GpuError, HostGpu, PipelineBinary, PipelineBinaryStore, PipelineContent};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The driver's key and the host's content hash.
type Name = (Vec<u8>, PipelineContent);

#[derive(Default)]
struct Memory {
    records: Mutex<HashMap<Name, Vec<PipelineBinary>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
    saved: AtomicUsize,
    refused: AtomicUsize,
    /// Shader modules the host created with this store set.
    modules: AtomicUsize,
}

impl PipelineBinaryStore for Memory {
    fn open(&self, _driver_key: &[u8]) -> std::io::Result<()> {
        Ok(())
    }

    fn load(&self, pipeline_key: &[u8], content: &PipelineContent) -> Option<Vec<PipelineBinary>> {
        let found = self.records.lock().map_or(None, |records| {
            records.get(&(pipeline_key.to_vec(), *content)).cloned()
        });
        let counter = if found.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    fn wants(&self, _pipeline_key: &[u8], _content: &PipelineContent) -> bool {
        true
    }

    fn save(&self, pipeline_key: &[u8], content: &PipelineContent, binaries: Vec<PipelineBinary>) {
        self.saved.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut records) = self.records.lock() {
            records.insert((pipeline_key.to_vec(), *content), binaries);
        }
    }

    fn module_created(&self) {
        self.modules.fetch_add(1, Ordering::Relaxed);
    }

    fn refused(&self, _pipeline_key: &[u8], _content: &PipelineContent) {
        self.refused.fetch_add(1, Ordering::Relaxed);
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
fn create_all(host: &VkHost, args: &Args) -> Result<usize> {
    let root = host.create_root_signature(&RootSignatureDesc {
        parameters: &[],
        static_samplers: &[],
    })?;
    let mesh = host.features().mesh_shaders;
    let mut created = 0;
    for set in 0..u64::from(args.sets) {
        let seed = |stage: u64| args.seed.wrapping_mul(1_000_003) ^ (set << 8 | stage);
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
    let seed = |stage: u64| args.seed.wrapping_mul(1_000_003) ^ (1 << 32 | stage);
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

pub fn run(args: &Args) -> Result<()> {
    let store = Arc::new(Memory::default());
    // What the first host looked up: the second has to find all of it.
    let mut first = 0;
    for round in 1..=2 {
        let context = Context::new(args.validation, args.device, None)?;
        let host = VkHost::new(context).map_err(|error| anyhow!("VkHost: {error}"))?;
        if !host.features().pipeline_binaries {
            println!("[pipebin] arm=host not supported: the host keeps its pipeline cache");
            return Ok(());
        }
        host.set_pipeline_binary_store(store.clone())?;
        let counts = || {
            [&store.hits, &store.misses, &store.saved]
                .map(|counter| counter.load(Ordering::Relaxed))
        };
        let before = counts();
        let created = create_all(&host, args)?;
        let after = counts();
        let [hits, misses, saved] = [0, 1, 2].map(|at| after[at] - before[at]);
        let refused = store.refused.load(Ordering::Relaxed);
        let modules = store.modules.load(Ordering::Relaxed);
        println!(
            "[pipebin] arm=host round={round} pipelines={created} hits={hits} misses={misses} saved={saved} refused={refused} modules={modules}"
        );
        if modules > 0 {
            bail!("the host created shader modules with a store set");
        }
        if round == 1 {
            first = hits + misses;
            if first < created || saved != misses {
                bail!("not every pipeline was looked up and captured");
            }
        } else if hits != first || misses > 0 || saved > 0 || refused > 0 {
            bail!("the second host did not find every pipeline");
        }
    }
    if args.validation && validation_errors() > 0 {
        bail!("{} Vulkan validation error(s)", validation_errors());
    }
    Ok(())
}
