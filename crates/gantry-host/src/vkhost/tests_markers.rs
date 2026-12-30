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

/// Minimal valid SPIR-V 1.5 compute shader (`LocalSize 1 1 1`, empty `main`).
fn noop_compute_spirv() -> [u32; 35] {
    const fn op(opcode: u16, word_count: u16) -> u32 {
        ((word_count as u32) << 16) | (opcode as u32)
    }
    let main_word = u32::from_le_bytes(*b"main");
    [
        0x0723_0203,
        0x0001_0500,
        0,
        5,
        0,
        op(17, 2),
        1,
        op(14, 3),
        0,
        1,
        op(15, 5),
        5,
        3,
        main_word,
        0,
        op(16, 6),
        3,
        17,
        1,
        1,
        1,
        op(19, 2),
        1,
        op(33, 3),
        2,
        1,
        op(54, 5),
        1,
        3,
        0,
        2,
        op(248, 2),
        4,
        op(253, 1),
        op(56, 1),
    ]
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

/// Minimal valid SPIR-V 1.5 vertex shader writing `gl_Position = vec4(0, 0, 0, 1)`.
fn noop_vertex_spirv() -> Vec<u32> {
    const fn op(opcode: u16, word_count: u16) -> u32 {
        ((word_count as u32) << 16) | (opcode as u32)
    }
    let main_word = u32::from_le_bytes(*b"main");
    vec![
        0x0723_0203,
        0x0001_0500,
        0,
        12,
        0,
        op(17, 2),
        1,
        op(14, 3),
        0,
        1,
        op(15, 6),
        0,
        3,
        main_word,
        0,
        6,
        op(71, 4),
        6,
        11,
        0,
        op(19, 2),
        1,
        op(33, 3),
        2,
        1,
        op(22, 3),
        4,
        32,
        op(23, 4),
        5,
        4,
        4,
        op(32, 4),
        7,
        3,
        5,
        op(59, 4),
        7,
        6,
        3,
        op(43, 4),
        4,
        8,
        0,
        op(43, 4),
        4,
        9,
        1.0f32.to_bits(),
        op(44, 7),
        5,
        10,
        8,
        8,
        8,
        9,
        op(54, 5),
        1,
        3,
        0,
        2,
        op(248, 2),
        11,
        op(62, 3),
        6,
        10,
        op(253, 1),
        op(56, 1),
    ]
}

/// Minimal valid SPIR-V 1.5 fragment shader writing `vec4(0, 0, 0, 1)` to location 0.
fn noop_fragment_spirv() -> Vec<u32> {
    const fn op(opcode: u16, word_count: u16) -> u32 {
        ((word_count as u32) << 16) | (opcode as u32)
    }
    let main_word = u32::from_le_bytes(*b"main");
    vec![
        0x0723_0203,
        0x0001_0500,
        0,
        12,
        0,
        op(17, 2),
        1,
        op(14, 3),
        0,
        1,
        op(15, 6),
        4,
        3,
        main_word,
        0,
        6,
        op(16, 3),
        3,
        7,
        op(71, 4),
        6,
        30,
        0,
        op(19, 2),
        1,
        op(33, 3),
        2,
        1,
        op(22, 3),
        4,
        32,
        op(23, 4),
        5,
        4,
        4,
        op(32, 4),
        7,
        3,
        5,
        op(59, 4),
        7,
        6,
        3,
        op(43, 4),
        4,
        8,
        0,
        op(43, 4),
        4,
        9,
        1.0f32.to_bits(),
        op(44, 7),
        5,
        10,
        8,
        8,
        8,
        9,
        op(54, 5),
        1,
        3,
        0,
        2,
        op(248, 2),
        11,
        op(62, 3),
        6,
        10,
        op(253, 1),
        op(56, 1),
    ]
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
