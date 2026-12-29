//! The same extension through the host: two hosts, each on a device of its own,
//! share one in-memory store. The first compiles and captures, the second must
//! find every pipeline by its key.

use super::{shaders, Args};
use anyhow::{anyhow, bail, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, MeshPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{HostGpu, PipelineBinary, PipelineBinaryStore};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Memory {
    records: Mutex<HashMap<Vec<u8>, Vec<PipelineBinary>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
    saved: AtomicUsize,
    refused: AtomicUsize,
}

impl PipelineBinaryStore for Memory {
    fn open(&self, _driver_key: &[u8]) -> std::io::Result<()> {
        Ok(())
    }

    fn load(&self, pipeline_key: &[u8]) -> Option<Vec<PipelineBinary>> {
        let found = self
            .records
            .lock()
            .map_or(None, |records| records.get(pipeline_key).cloned());
        let counter = if found.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    fn wants(&self, _pipeline_key: &[u8]) -> bool {
        true
    }

    fn save(&self, pipeline_key: &[u8], binaries: Vec<PipelineBinary>) {
        self.saved.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut records) = self.records.lock() {
            records.insert(pipeline_key.to_vec(), binaries);
        }
    }

    fn refused(&self, _pipeline_key: &[u8]) {
        self.refused.fetch_add(1, Ordering::Relaxed);
    }
}

/// Compute, graphics with two blend states, and mesh where the host has it.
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
        println!(
            "[pipebin] arm=host round={round} pipelines={created} hits={hits} misses={misses} saved={saved} refused={refused}"
        );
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
