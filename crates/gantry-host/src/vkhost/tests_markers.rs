//! The submission markers on a device. Like the conformance suite, only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`). The lists are empty; nothing
//! here faults, hangs or loses the device.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    ColorAttachment, CommandListKind, DispatchArgs, DrawArgs, RenderPassDesc, ScissorRect,
    SubmitDesc, Viewport,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    Format, ResourceState, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{CommandListId, HostGpu};

use super::call_marks::CallMarks;
use super::markers::{marks_between, Markers};
use super::roots::root_layout;
use super::shaders::{Module, SubgroupCaps, COMPUTE_MODEL, FRAGMENT_MODEL, VERTEX_MODEL};
use super::tables::lock_list;
use super::VkHost;
use crate::context::{validation_errors, Context};

static DEVICE_LOCK: Mutex<()> = Mutex::new(());

fn host() -> Option<(VkHost, MutexGuard<'static, ()>)> {
    host_with(true)
}

/// Without the validation layer for what measures a cost.
fn host_with(validation: bool) -> Option<(VkHost, MutexGuard<'static, ()>)> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the marker tests did not run");
        return None;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let context = Context::new(validation, device, None).expect("a headless Vulkan device");
    Some((VkHost::new(context).expect("a VkHost"), guard))
}

fn empty_lists(host: &VkHost, count: usize) -> Vec<CommandListId> {
    (0..count)
        .map(|_| {
            let list = host.create_command_list(CommandListKind::Graphics).unwrap();
            host.begin_command_list(list).unwrap();
            host.end_command_list(list).unwrap();
            list
        })
        .collect()
}

#[test]
fn each_submission_of_lists_leaves_a_start_and_an_end_mark() {
    let Some((host, _device)) = host() else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let lists = empty_lists(&host, 8);
    for &list in &lists {
        host.submit(&SubmitDesc::new(&[list])).unwrap();
    }
    host.wait_idle().unwrap();
    let marked = host.markers.read();
    assert!(marked.len() >= lists.len(), "{marked:?}");
    assert!(
        marked
            .iter()
            .all(|(_, started, ended, _)| *started && *ended),
        "{marked:?}"
    );
    for list in lists {
        host.destroy_command_list(list);
    }
}

/// Prints what a submission of four lists costs the CPU with no marks, with the two at its
/// ends, and with one after each list as well, in turn.
#[test]
fn what_the_marks_between_lists_cost() {
    const ROUND: usize = 250;
    let Some((mut host, _device)) = host_with(false) else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let mut totals = [Duration::ZERO; 3];
    for round in 0..18 {
        let kind = round % 3;
        host.wait_idle().unwrap();
        host.markers.destroy(&host.context.device, &host.allocator);
        host.context.submit_markers_per_list = kind == 2;
        if kind != 0 {
            host.markers = Markers::new(&host.context, &host.allocator);
        }
        let lists = empty_lists(&host, ROUND * 4);
        let start = Instant::now();
        for four in lists.chunks(4) {
            host.submit(&SubmitDesc::new(four)).unwrap();
        }
        let submitted = start.elapsed();
        host.wait_idle().unwrap();
        for list in lists {
            host.destroy_command_list(list);
        }
        if kind == 2 {
            // The words themselves: once the queue is idle the end mark alone already says
            // that every list ended.
            let marked = host.markers.set_between_lists();
            let fours = marked.iter().filter(|(record, _)| record.lists == 4);
            assert_eq!(fours.clone().count(), ROUND, "{marked:?}");
            assert!(
                fours.clone().all(|(_, set)| *set == marks_between(4)),
                "{marked:?}"
            );
        }
        // The first three warm up.
        if round >= 3 {
            totals[kind] += submitted;
        }
    }
    for (name, total) in ["no marks", "marks at the ends", "marks after each list"]
        .iter()
        .zip(totals)
    {
        println!(
            "{name}: {:.2} us to submit four lists",
            total.as_secs_f64() * 1e6 / (ROUND * 5) as f64
        );
    }
}

/// Prints, for rounds with and without markers in turn, what a submission of one empty list
/// costs the CPU and how long the queue takes to drain.
#[test]
fn what_markers_cost_a_submission() {
    const ROUND: usize = 500;
    let Some((mut host, _device)) = host_with(false) else {
        return;
    };
    println!("markers: {}", host.markers.state());
    if !matches!(host.markers, Markers::On(_)) {
        return;
    }
    let mut totals = [(Duration::ZERO, Duration::ZERO); 2];
    for round in 0..12 {
        let with = round % 2 == 0;
        host.wait_idle().unwrap();
        host.markers.destroy(&host.context.device, &host.allocator);
        if with {
            host.markers = Markers::new(&host.context, &host.allocator);
        }
        let lists = empty_lists(&host, ROUND);
        let start = Instant::now();
        for &list in &lists {
            host.submit(&SubmitDesc::new(&[list])).unwrap();
        }
        let submitted = start.elapsed();
        host.wait_idle().unwrap();
        let drained = start.elapsed();
        for list in lists {
            host.destroy_command_list(list);
        }
        // The first pair warms up.
        if round >= 2 {
            totals[usize::from(with)].0 += submitted;
            totals[usize::from(with)].1 += drained;
        }
    }
    for (with, (submitted, drained)) in totals.iter().enumerate() {
        let count = (ROUND * 5) as f64;
        println!(
            "markers {}: submit {:.2} us each, submit to idle {:.2} us each",
            if with == 1 { "on" } else { "off" },
            submitted.as_secs_f64() * 1e6 / count,
            drained.as_secs_f64() * 1e6 / count,
        );
    }
}

/// Minimal valid SPIR-V 1.5 shader matching an empty root signature (`struct { u32 }`
/// in `PushConstant` at offset 0) for `VERTEX_MODEL`, `FRAGMENT_MODEL`, or `COMPUTE_MODEL`.
fn noop_spirv(model: u32) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, 0, 0];
    let mut next = 1u32;
    let mut id = || {
        let out = next;
        next += 1;
        out
    };
    let push_op = |w: &mut Vec<u32>, opcode: u16, operands: &[u32]| {
        let count = (1 + operands.len()) as u32;
        w.push((count << 16) | u32::from(opcode));
        w.extend_from_slice(operands);
    };

    let graphics = model != COMPUTE_MODEL;
    let main = id();
    let push = id();
    let output = id();
    let block = id();
    let void = id();
    let fn_ty = id();
    let uint = id();
    let push_ptr = id();
    let member_ptr = id();
    let zero = id();

    push_op(&mut words, 17, &[1]); // OpCapability Shader
    push_op(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![model, main, u32::from_le_bytes(*b"main"), 0, push];
    if graphics {
        entry.push(output);
    }
    push_op(&mut words, 15, &entry); // OpEntryPoint
    match model {
        COMPUTE_MODEL => push_op(&mut words, 16, &[main, 17, 1, 1, 1]), // LocalSize 1 1 1
        FRAGMENT_MODEL => push_op(&mut words, 16, &[main, 7]),          // OriginUpperLeft
        _ => {}
    }

    push_op(&mut words, 71, &[block, 2]); // OpDecorate %block Block
    push_op(&mut words, 72, &[block, 0, 35, 0]); // OpMemberDecorate %block 0 Offset 0
    match model {
        VERTEX_MODEL => push_op(&mut words, 71, &[output, 11, 0]), // BuiltIn Position
        FRAGMENT_MODEL => push_op(&mut words, 71, &[output, 30, 0]), // Location 0
        _ => {}
    }

    push_op(&mut words, 19, &[void]); // OpTypeVoid
    push_op(&mut words, 33, &[fn_ty, void]); // OpTypeFunction
    push_op(&mut words, 21, &[uint, 32, 0]); // OpTypeInt 32 0
    push_op(&mut words, 30, &[block, uint]); // OpTypeStruct
    push_op(&mut words, 32, &[push_ptr, 9, block]); // OpTypePointer PushConstant
    push_op(&mut words, 32, &[member_ptr, 9, uint]); // OpTypePointer PushConstant u32
    push_op(&mut words, 59, &[push_ptr, push, 9]); // OpVariable PushConstant
    push_op(&mut words, 43, &[uint, zero, 0]); // OpConstant u32 0

    let color = if graphics {
        let float = id();
        let vec4 = id();
        let out_ptr = id();
        let f0 = id();
        let f1 = id();
        let color = id();
        push_op(&mut words, 22, &[float, 32]); // OpTypeFloat 32
        push_op(&mut words, 23, &[vec4, float, 4]); // OpTypeVector vec4
        push_op(&mut words, 32, &[out_ptr, 3, vec4]); // OpTypePointer Output vec4
        push_op(&mut words, 59, &[out_ptr, output, 3]); // OpVariable Output
        push_op(&mut words, 43, &[float, f0, 0]); // 0.0
        push_op(&mut words, 43, &[float, f1, 1.0f32.to_bits()]); // 1.0
        push_op(&mut words, 44, &[vec4, color, f0, f0, f0, f1]); // vec4(0, 0, 0, 1)
        color
    } else {
        0
    };

    let label = id();
    let ptr = id();
    let val = id();
    push_op(&mut words, 54, &[void, main, 0, fn_ty]); // OpFunction
    push_op(&mut words, 248, &[label]); // OpLabel
    push_op(&mut words, 65, &[member_ptr, ptr, push, zero]); // OpAccessChain
    push_op(&mut words, 61, &[uint, val, ptr]); // OpLoad
    if graphics {
        push_op(&mut words, 62, &[output, color]); // OpStore
    }
    push_op(&mut words, 253, &[]); // OpReturn
    push_op(&mut words, 56, &[]); // OpFunctionEnd
    words[3] = next;
    words
}

fn noop_compute_spirv() -> Vec<u32> {
    noop_spirv(COMPUTE_MODEL)
}

fn noop_vertex_spirv() -> Vec<u32> {
    noop_spirv(VERTEX_MODEL)
}

fn noop_fragment_spirv() -> Vec<u32> {
    noop_spirv(FRAGMENT_MODEL)
}

#[test]
fn call_marks_test_shaders_pass_module_scan_and_check() {
    let layout = root_layout(&RootSignatureDesc::new(&[]), 32).unwrap();
    let subgroup_caps = SubgroupCaps::default();
    for (model, words) in [
        (COMPUTE_MODEL, noop_compute_spirv()),
        (VERTEX_MODEL, noop_vertex_spirv()),
        (FRAGMENT_MODEL, noop_fragment_spirv()),
    ] {
        let module = Module::scan(&words).expect("shader scans");
        module
            .check(model, "main", &layout, &subgroup_caps)
            .expect("shader matches empty root signature");
        module
            .check_image_caps(false, false, false, false, false)
            .expect("shader needs no optional image caps");
        if model == FRAGMENT_MODEL {
            module
                .check_outputs("main", &[RenderTargetState::new(Format::R8G8B8A8Unorm)])
                .expect("fragment output matches R8G8B8A8Unorm");
        }
    }
}

#[test]
fn call_marks_record_reached_and_finished_for_dispatches() {
    let Some((mut host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    println!("markers: {}", host.markers.state());
    if host.context.buffer_marker.is_none() || !host.markers.is_on() {
        return;
    }
    host.call_marks.destroy(&host.allocator);
    host.context.submit_markers_calls = true;
    host.call_marks = CallMarks::new(&host.context, &host.allocator, host.markers.is_on());
    assert!(host.call_marks.is_on());

    let words = noop_compute_spirv();
    let root = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let pipe = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            root,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Compute).unwrap();

    // First recording: 4 dispatches.
    host.begin_command_list(list).unwrap();
    host.bind_compute_pipeline(list, pipe).unwrap();
    for _ in 0..4 {
        host.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    }
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list])).unwrap();
    let first_serial = host.submission_count();
    host.wait_idle().unwrap();
    assert_eq!(
        host.call_marks.read_submission_words(first_serial),
        Some(vec![(4, 4, 4)])
    );

    // Second recording of the same list: 2 dispatches get fresh/reset words.
    host.begin_command_list(list).unwrap();
    host.bind_compute_pipeline(list, pipe).unwrap();
    for _ in 0..2 {
        host.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    }
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list])).unwrap();
    let second_serial = host.submission_count();
    host.wait_idle().unwrap();
    assert_eq!(
        host.call_marks.read_submission_words(second_serial),
        Some(vec![(2, 2, 2)])
    );

    host.destroy_command_list(list);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(root);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn call_marks_unset_records_no_mark() {
    let Some((mut host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    // Explicitly test the unset/default state regardless of process env.
    host.call_marks.destroy(&host.allocator);
    host.context.submit_markers_calls = false;
    host.call_marks = CallMarks::new(&host.context, &host.allocator, host.markers.is_on());
    assert!(!host.call_marks.is_on());

    let words = noop_compute_spirv();
    let root = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let pipe = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            root,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Compute).unwrap();

    host.begin_command_list(list).unwrap();
    host.bind_compute_pipeline(list, pipe).unwrap();
    for _ in 0..3 {
        host.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    }
    {
        let entry_arc = host.list_entry(list).unwrap();
        let entry = lock_list(&entry_arc);
        assert!(entry.call_marks.is_none());
    }
    host.end_command_list(list).unwrap();
    host.submit(&SubmitDesc::new(&[list])).unwrap();
    let serial = host.submission_count();
    host.wait_idle().unwrap();
    assert_eq!(host.call_marks.read_submission_words(serial), None);

    host.destroy_command_list(list);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(root);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn call_marks_record_draws_in_dynamic_rendering_and_dispatches_outside() {
    let Some((mut host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    println!("markers: {}", host.markers.state());
    if host.context.buffer_marker.is_none() || !host.markers.is_on() {
        return;
    }
    host.call_marks.destroy(&host.allocator);
    host.context.submit_markers_calls = true;
    host.call_marks = CallMarks::new(&host.context, &host.allocator, host.markers.is_on());
    assert!(host.call_marks.is_on());

    let root = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let vs_words = noop_vertex_spirv();
    let fs_words = noop_fragment_spirv();
    let cs_words = noop_compute_spirv();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let gfx_pipe = host
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: root,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs_words), "main"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let cmp_pipe = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            root,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&cs_words), "main"),
        ))
        .unwrap();
    let target = host
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET)
                .starting_in(ResourceState::RenderTarget),
        )
        .unwrap();
    let target_view = host
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .unwrap();

    let gfx_list = host.create_command_list(CommandListKind::Graphics).unwrap();
    let cmp_list = host.create_command_list(CommandListKind::Compute).unwrap();

    // Several draws inside one dynamic rendering scope.
    let colors = [ColorAttachment::clear(target_view, [0.0, 0.0, 0.0, 1.0])];
    host.begin_command_list(gfx_list).unwrap();
    host.begin_render_pass(gfx_list, &RenderPassDesc::color(&colors))
        .unwrap();
    host.bind_graphics_pipeline(gfx_list, gfx_pipe).unwrap();
    host.set_viewports(gfx_list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(gfx_list, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();
    for _ in 0..3 {
        host.draw(gfx_list, DrawArgs::new(3)).unwrap();
    }
    host.end_render_pass(gfx_list).unwrap();
    host.end_command_list(gfx_list).unwrap();

    // Several dispatches outside any render pass.
    host.begin_command_list(cmp_list).unwrap();
    host.bind_compute_pipeline(cmp_list, cmp_pipe).unwrap();
    for _ in 0..4 {
        host.dispatch(cmp_list, DispatchArgs::new(1, 1, 1)).unwrap();
    }
    host.end_command_list(cmp_list).unwrap();

    host.submit(&SubmitDesc::new(&[gfx_list, cmp_list]))
        .unwrap();
    let serial = host.submission_count();
    host.wait_idle().unwrap();
    assert_eq!(
        host.call_marks.read_submission_words(serial),
        Some(vec![(3, 3, 3), (4, 4, 4)])
    );

    host.destroy_command_list(cmp_list);
    host.destroy_command_list(gfx_list);
    host.destroy_compute_pipeline(cmp_pipe);
    host.destroy_graphics_pipeline(gfx_pipe);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
    host.destroy_root_signature(root);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}
