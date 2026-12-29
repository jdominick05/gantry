//! One way of creating the pipelines, measured.

use super::memory::private_mib;
use super::{shaders, Args};
use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline_binary::{self, Binary, Key, PipelineBinaries};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

/// Pipelines per set.
const STATES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Compute,
    Graphics,
    Mesh,
}

struct Shaders {
    kind: Kind,
    stages: Vec<Vec<u32>>,
}

/// One pipeline to create: shaders in one of the states.
struct Job {
    shaders: Rc<Shaders>,
    state: usize,
}

/// Sets of five pipelines measured together. In a plain group a set is one
/// pair of shaders in five states; in a `SameHead` group it is one first stage
/// with five fragment shaders in one state.
struct Group {
    label: &'static str,
    sets: Vec<Vec<Job>>,
}

struct Layouts {
    sets: Vec<vk::DescriptorSetLayout>,
    compute: [vk::PipelineLayout; STATES],
    graphics: vk::PipelineLayout,
}

enum Info<'a> {
    Compute(vk::ComputePipelineCreateInfo<'a>),
    Graphics(vk::GraphicsPipelineCreateInfo<'a>),
}

impl Info<'_> {
    fn as_ptr(&self) -> *const c_void {
        match self {
            Info::Compute(info) => (&raw const *info).cast(),
            Info::Graphics(info) => (&raw const *info).cast(),
        }
    }

    fn p_next(&mut self) -> &mut *const c_void {
        match self {
            Info::Compute(info) => &mut info.p_next,
            Info::Graphics(info) => &mut info.p_next,
        }
    }

    fn create(&self, device: &ash::Device, cache: vk::PipelineCache) -> Result<vk::Pipeline> {
        // SAFETY: every handle and slice the info borrows is live.
        let made = unsafe {
            match self {
                Info::Compute(info) => {
                    device.create_compute_pipelines(cache, std::slice::from_ref(info), None)
                }
                Info::Graphics(info) => {
                    device.create_graphics_pipelines(cache, std::slice::from_ref(info), None)
                }
            }
        };
        made.map(|pipelines| pipelines[0])
            .map_err(|(_, error)| anyhow!("vkCreate*Pipelines: {error}"))
    }
}

/// Build the create info of `state` over `shaders` and pass it to `use_it`.
/// With `modules` the SPIR-V is chained into each stage (maintenance5).
fn with_info<R>(
    layouts: &Layouts,
    shaders: &Shaders,
    state: usize,
    flags: vk::PipelineCreateFlags2KHR,
    modules: bool,
    use_it: impl FnOnce(Info<'_>) -> R,
) -> R {
    let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(flags);
    let mut code: Vec<vk::ShaderModuleCreateInfo<'_>> = shaders
        .stages
        .iter()
        .map(|words| vk::ShaderModuleCreateInfo::default().code(words))
        .collect();
    let kinds = match shaders.kind {
        Kind::Compute => &[vk::ShaderStageFlags::COMPUTE][..],
        Kind::Graphics => &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
        Kind::Mesh => &[
            vk::ShaderStageFlags::MESH_EXT,
            vk::ShaderStageFlags::FRAGMENT,
        ],
    };
    let stages: Vec<_> = kinds
        .iter()
        .zip(code.iter_mut())
        .map(|(&kind, code)| {
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(kind)
                .name(c"main");
            if modules {
                stage.push_next(code)
            } else {
                stage
            }
        })
        .collect();
    if shaders.kind == Kind::Compute {
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stages[0])
            .layout(layouts.compute[state])
            .push_next(&mut flags2);
        return use_it(Info::Compute(info));
    }
    // The five states: plain, culled, blended, another format, depth tested.
    let colour = [if state == 3 {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }];
    let depth_tested = state == 4;
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&colour)
        .depth_attachment_format(if depth_tested {
            vk::Format::D32_SFLOAT
        } else {
            vk::Format::UNDEFINED
        });
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .line_width(1.0)
        .cull_mode(if state == 1 {
            vk::CullModeFlags::BACK
        } else {
            vk::CullModeFlags::NONE
        })
        .front_face(if state == 1 {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        });
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_tested)
        .depth_write_enable(depth_tested)
        .depth_compare_op(vk::CompareOp::LESS);
    let mut attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    if state == 2 {
        attachment = attachment
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD);
    }
    let attachments = [attachment];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layouts.graphics)
        .push_next(&mut rendering)
        .push_next(&mut flags2);
    if shaders.kind == Kind::Graphics {
        info = info
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly);
    }
    use_it(Info::Graphics(info))
}

fn layouts(device: &ash::Device) -> Result<Layouts> {
    let mut sets = Vec::new();
    let mut compute = [vk::PipelineLayout::null(); STATES];
    // Five compute "states": the same shader over five layouts.
    let shapes: [(u32, u32); STATES] = [(1, 0), (1, 16), (1, 64), (2, 0), (3, 0)];
    for (slot, (bindings, push)) in compute.iter_mut().zip(shapes) {
        let bindings: Vec<_> = (0..bindings)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: a complete create info of a live device, here and below.
        let set = unsafe { device.create_descriptor_set_layout(&info, None) }?;
        sets.push(set);
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push)];
        let set_layouts = [set];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if push > 0 {
            info = info.push_constant_ranges(&ranges);
        }
        *slot = unsafe { device.create_pipeline_layout(&info, None) }?;
    }
    let graphics =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }?;
    Ok(Layouts {
        sets,
        compute,
        graphics,
    })
}

fn generate(args: &Args, mesh: bool) -> Result<Vec<Group>> {
    let kinds: &[(&str, Kind, bool)] = &[
        ("Compute", Kind::Compute, false),
        ("Graphics", Kind::Graphics, false),
        ("GraphicsSameHead", Kind::Graphics, true),
        ("Mesh", Kind::Mesh, false),
        ("MeshSameHead", Kind::Mesh, true),
    ];
    let mut groups = Vec::new();
    for (k, &(label, kind, same_head)) in (0u64..).zip(kinds) {
        if kind == Kind::Mesh && !mesh {
            continue;
        }
        let mut sets = Vec::new();
        for set in 0..u64::from(args.sets) {
            let seed =
                |stage: u64| args.seed.wrapping_mul(1_000_003) ^ (k << 40 | set << 8 | stage);
            let head = match kind {
                Kind::Compute => shaders::compute(seed(0), args.ops)?,
                Kind::Graphics => shaders::vertex(seed(1), args.ops, false)?,
                Kind::Mesh => shaders::mesh(seed(2), args.ops, false)?,
            };
            let pipelines = |fragment: u64| -> Result<Rc<Shaders>> {
                let mut stages = vec![head.clone()];
                if kind != Kind::Compute {
                    stages.push(shaders::fragment(seed(16 + fragment), args.ops, false)?);
                }
                Ok(Rc::new(Shaders { kind, stages }))
            };
            let mut jobs = Vec::new();
            if same_head {
                for fragment in 0..STATES {
                    jobs.push(Job {
                        shaders: pipelines(fragment as u64)?,
                        state: 0,
                    });
                }
            } else {
                let shaders = pipelines(0)?;
                jobs.extend((0..STATES).map(|state| Job {
                    shaders: Rc::clone(&shaders),
                    state,
                }));
            }
            sets.push(jobs);
        }
        groups.push(Group { label, sets });
    }
    Ok(groups)
}

/// A record: the pipeline's key, then its binaries in order.
fn write_record(out: &mut impl Write, pipeline: Key, binaries: &[Binary]) -> Result<()> {
    write_key(out, pipeline)?;
    out.write_all(&(binaries.len() as u32).to_le_bytes())?;
    for binary in binaries {
        write_key(out, binary.key)?;
        out.write_all(&(binary.data.len() as u64).to_le_bytes())?;
        out.write_all(&binary.data)?;
    }
    Ok(())
}

fn write_key(out: &mut impl Write, key: Key) -> Result<()> {
    out.write_all(&(key.as_bytes().len() as u32).to_le_bytes())?;
    out.write_all(key.as_bytes())?;
    Ok(())
}

fn read_u32(input: &mut impl Read) -> Result<u32> {
    let mut word = [0; 4];
    input.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

fn read_size(input: &mut impl Read) -> Result<u64> {
    let mut size = [0; 8];
    input.read_exact(&mut size)?;
    Ok(u64::from_le_bytes(size))
}

fn read_key(input: &mut impl Read) -> Result<Key> {
    let mut key = vec![0; read_u32(input)? as usize];
    input.read_exact(&mut key)?;
    Key::new(&key).context("a key of a wrong length")
}

fn read_binaries(input: &mut impl Read) -> Result<Vec<Binary>> {
    let mut binaries = Vec::new();
    for _ in 0..read_u32(input)? {
        let key = read_key(input)?;
        let mut data = vec![0; usize::try_from(read_size(input)?)?];
        input.read_exact(&mut data)?;
        binaries.push(Binary { key, data });
    }
    Ok(binaries)
}

/// The records of a capture, found by pipeline key. Only offsets are held.
struct Records {
    input: BufReader<File>,
    at: HashMap<Key, u64>,
}

impl Records {
    fn open(file: &Path) -> Result<Self> {
        let length = std::fs::metadata(file)?.len();
        let mut input = BufReader::new(File::open(file)?);
        let mut at = HashMap::new();
        while input.stream_position()? < length {
            let key = read_key(&mut input)?;
            at.insert(key, input.stream_position()?);
            for _ in 0..read_u32(&mut input)? {
                read_key(&mut input)?;
                let size = i64::try_from(read_size(&mut input)?)?;
                input.seek_relative(size)?;
            }
        }
        Ok(Self { input, at })
    }

    fn get(&mut self, key: Key) -> Result<Option<Vec<Binary>>> {
        let Some(&at) = self.at.get(&key) else {
            return Ok(None);
        };
        self.input.seek(SeekFrom::Start(at))?;
        read_binaries(&mut self.input).map(Some)
    }
}

/// Totals of one kind of pipeline.
#[derive(Default)]
struct Tally {
    first_ms: f64,
    again_ms: f64,
    key_ms: f64,
    read_ms: f64,
    binaries_ms: f64,
    capture_ms: f64,
    binaries: usize,
    bytes: u64,
    largest: u64,
    /// Bytes of the binaries whose key no earlier pipeline of the kind had.
    new_bytes: u64,
    seen: HashSet<Key>,
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

struct Run<'a> {
    device: &'a ash::Device,
    layouts: Layouts,
    binaries: PipelineBinaries,
    cache: vk::PipelineCache,
    out: Option<BufWriter<File>>,
    input: Option<Records>,
    capture: bool,
    pipelines: Vec<vk::Pipeline>,
    /// Pipeline keys this run asked about, and those the records did not hold.
    keys: HashSet<Key>,
    missed: usize,
}

impl Run<'_> {
    /// The key of `job`, asked with the SPIR-V chained and no capture flag.
    fn key(&self, job: &Job) -> Result<Key> {
        let binaries = &self.binaries;
        let plain = vk::PipelineCreateFlags2KHR::empty();
        let key = with_info(
            &self.layouts,
            &job.shaders,
            job.state,
            plain,
            true,
            |info| {
                // SAFETY: a complete create info that outlives the call.
                unsafe { binaries.pipeline_key(info.as_ptr()) }
            },
        )?;
        Ok(key)
    }

    /// Create `job`, from the records where `replay` finds its key. `first`
    /// says which column of the times it counts into.
    fn one(&mut self, job: &Job, first: bool, tally: &mut Tally) -> Result<()> {
        let plain = vk::PipelineCreateFlags2KHR::empty();
        let flags = if self.capture {
            pipeline_binary::capture_flags()
        } else {
            plain
        };
        let (shaders, state) = (&*job.shaders, job.state);
        let (device, cache) = (self.device, self.cache);
        let captured_key = if self.capture {
            Some(self.key(job)?)
        } else {
            None
        };
        let started = Instant::now();
        let mut found = None;
        if self.input.is_some() {
            let key_started = Instant::now();
            let key = self.key(job)?;
            tally.key_ms += ms(key_started);
            self.keys.insert(key);
            let read_started = Instant::now();
            found = self.input.as_mut().context("no records")?.get(key)?;
            tally.read_ms += ms(read_started);
            self.missed += usize::from(found.is_none());
        }
        let pipeline = if let Some(record) = found {
            tally.binaries += record.len();
            tally.bytes += record.iter().map(|b| b.data.len() as u64).sum::<u64>();
            let set_started = Instant::now();
            let set = self.binaries.create(&record)?;
            tally.binaries_ms += ms(set_started);
            with_info(&self.layouts, shaders, state, plain, false, |mut info| {
                let link = set.link(*info.p_next());
                *info.p_next() = link.as_p_next();
                info.create(device, vk::PipelineCache::null())
            })?
        } else {
            with_info(&self.layouts, shaders, state, flags, true, |info| {
                info.create(device, cache)
            })?
        };
        let spent = ms(started);
        if first {
            tally.first_ms += spent;
        } else {
            tally.again_ms += spent;
        }
        self.pipelines.push(pipeline);
        if let Some(pipeline_key) = captured_key {
            let started = Instant::now();
            let record = self.binaries.take_captured(pipeline)?;
            tally.capture_ms += ms(started);
            let bytes: u64 = record.iter().map(|b| b.data.len() as u64).sum();
            tally.binaries += record.len();
            tally.bytes += bytes;
            tally.largest = tally.largest.max(bytes);
            for binary in &record {
                if tally.seen.insert(binary.key) {
                    tally.new_bytes += binary.data.len() as u64;
                }
            }
            write_record(self.out.as_mut().context("no file")?, pipeline_key, &record)?;
        }
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn run(args: &Args, arm: &str, file: &Path) -> Result<()> {
    let context = Context::new(args.validation, args.device, None)?;
    let Some(properties) = context.features.pipeline_binaries else {
        println!("[pipebin] not supported: no VK_KHR_pipeline_binary on this device");
        return Ok(());
    };
    let binaries = context
        .pipeline_binaries()
        .context("the extension's entry points are missing")?;
    let device = &*context.device;
    if arm == "shared" {
        println!(
            "[pipebin] device={} internal_cache={} control={} prefers_internal={} precompiled={} compressed={}",
            context.name,
            properties.internal_cache,
            properties.internal_cache_control,
            properties.prefers_internal_cache,
            properties.precompiled_internal_cache,
            properties.compressed_data,
        );
    }
    let mut generated = generate(args, context.features.mesh_shader)?;
    let cache = if arm == "shared" {
        // SAFETY: a live device.
        unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?
    } else {
        vk::PipelineCache::null()
    };
    let mut run = Run {
        device,
        layouts: layouts(device)?,
        binaries,
        cache,
        out: None,
        input: None,
        capture: false,
        pipelines: Vec::new(),
        keys: HashSet::new(),
        missed: 0,
    };
    match arm {
        "shared" | "plain" => {}
        "capture" => {
            run.capture = true;
            run.out = Some(BufWriter::new(File::create(file)?));
        }
        "replay" => run.input = Some(Records::open(file)?),
        // Creates nothing. With one seed on two devices, equal lines mean one
        // store serves both.
        "keys" => {
            println!(
                "[pipebin] arm=keys device={} global_key={}",
                context.name,
                hex(run.binaries.global_key()?.as_bytes()),
            );
            for group in &generated {
                let key = run.key(&group.sets[0][0])?;
                println!(
                    "[pipebin] arm=keys kind={} pipeline_key={}",
                    group.label,
                    hex(key.as_bytes()),
                );
            }
            generated.clear();
        }
        other => bail!("unknown arm {other}"),
    }
    let memory = || private_mib().unwrap_or(f64::NAN);
    let start = memory();
    let mut last = start;
    // `replay` goes backwards, so no record is read in the order it was written.
    let reverse = run.input.is_some();
    let order = |length: usize| -> Vec<usize> {
        if reverse {
            (0..length).rev().collect()
        } else {
            (0..length).collect()
        }
    };
    for group_at in order(generated.len()) {
        let group = &generated[group_at];
        let mut tally = Tally::default();
        for set in order(group.sets.len()) {
            for at in order(STATES) {
                run.one(&group.sets[set][at], at == order(STATES)[0], &mut tally)?;
            }
        }
        let now = memory();
        let sets = group.sets.len() as f64;
        let each = sets * STATES as f64;
        let mut line = format!(
            "[pipebin] arm={arm} kind={} pipelines={each} first_ms={:.2} again_ms={:.2} total_ms={:.0} private_mib=+{:.0}",
            group.label,
            tally.first_ms / sets,
            tally.again_ms / (each - sets),
            tally.first_ms + tally.again_ms,
            now - last,
        );
        if run.capture {
            line += &format!(
                " capture_ms={:.2} binaries_per_pipeline={:.1} kib_per_pipeline={:.1} largest_kib={:.1} kib_per_pipeline_if_shared_keys_stored_once={:.1}",
                tally.capture_ms / each,
                tally.binaries as f64 / each,
                tally.bytes as f64 / each / 1024.0,
                tally.largest as f64 / 1024.0,
                tally.new_bytes as f64 / each / 1024.0,
            );
        }
        if run.input.is_some() {
            line += &format!(
                " of_which_key_ms={:.3} read_ms={:.3} binaries_ms={:.3}",
                tally.key_ms / each,
                tally.read_ms / each,
                tally.binaries_ms / each,
            );
        }
        println!("{line}");
        last = now;
    }
    if arm == "shared" {
        // SAFETY: a live cache.
        let size = unsafe { device.get_pipeline_cache_data(cache) }?.len();
        println!(
            "[pipebin] arm={arm} cache_data_mib={:.1}",
            size as f64 / f64::from(1 << 20)
        );
    }
    if run.input.is_some() {
        println!(
            "[pipebin] arm={arm} keys_found={} of {} distinct_pipeline_keys={}",
            run.pipelines.len() - run.missed,
            run.pipelines.len(),
            run.keys.len(),
        );
    }
    if let Some(mut out) = run.out.take() {
        out.flush()?;
    }
    let live = memory();
    // SAFETY: nothing was recorded or submitted with any of these.
    unsafe {
        for &pipeline in &run.pipelines {
            device.destroy_pipeline(pipeline, None);
        }
    }
    let destroyed = memory();
    // SAFETY: the pipelines that used them are gone.
    unsafe {
        device.destroy_pipeline_cache(cache, None);
        device.destroy_pipeline_layout(run.layouts.graphics, None);
        for layout in run.layouts.compute {
            device.destroy_pipeline_layout(layout, None);
        }
        for &set in &run.layouts.sets {
            device.destroy_descriptor_set_layout(set, None);
        }
    }
    println!(
        "[pipebin] arm={arm} all pipelines={} private_mib_live=+{:.0} after_destroy=+{:.0} after_cache_destroy=+{:.0}",
        run.pipelines.len(),
        live - start,
        destroyed - start,
        memory() - start,
    );
    context.finish()
}
