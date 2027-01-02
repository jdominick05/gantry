//! V5 (#170, #174): the portable `HostGpu` conformance suite and the
//! buffer-copy trace, run on `VkHost`.
//!
//! Both tests need a Vulkan 1.3 device. Without
//! `GANTRY_VKHOST_CONFORMANCE=1` they print a `SKIPPED:` line and return
//! (a plain `cargo test` must not require a GPU). With it, a missing device is
//! a hard failure naming the variable and index, never a silent pass.
//! Set `GANTRY_VKHOST_CONFORMANCE=1` to run them and
//! `GANTRY_VKHOST_DEVICE=N` to pick the device (`probe` lists the
//! indices; the default is 0, the only device under lavapipe):
//!
//! ```text
//! GANTRY_VKHOST_CONFORMANCE=1 GANTRY_VKHOST_DEVICE=2 \
//!     cargo test --release -p gantry-host --test conformance -- --nocapture
//! ```
//!
//! (#189) `global_barriers_follow_their_flag_on_vkhost_and_mock` runs RFC
//! 0010's global-barrier contract case alone, since the full suite stops at
//! #180's case before the table reaches it. (#193)
//! `neutral_formats_follow_rfc_0011_on_vkhost_and_mock` does the same for RFC
//! 0011's neutral-format case.
//!
//! The trace compare runs in `scripts/linux-validation.sh`. The portable
//! suite is `#[ignore]`d until VkHost can pass it (#170). Since descriptor
//! heaps landed (#177) and the boot path's barriers were fixed (#184), eleven
//! of its twelve contract cases pass. Since #184 a
//! `clear_render_target` or `clear_depth_stencil` inside an open render pass is
//! `vkCmdClearAttachments` on the pass's own rendering instance, so
//! `the_boot_path_records_every_v0_object` runs past it. The case then copied
//! one depth plane (a buffer into a `D32FloatS8Uint` texture, then the texture
//! back into the same buffer) and omitted the barriers the neutral contract
//! requires: the texture and the buffer leaving `Common`, and the `CopyDest ->
//! CopySource` / `CopySource -> CopyDest` transitions between the copies. The
//! validation layer reported three errors at the second copy (the image's
//! layout `TRANSFER_DST_OPTIMAL` then `TRANSFER_SRC_OPTIMAL`, a
//! read-after-write on the image and a write-after-read on the buffer).
//! MockHost does not track state, so it never noticed; VkHost keeps no state
//! either, so it cannot infer the transitions and promotes nothing. The owner
//! approved the case fix on #184: the case now records both barrier batches (a
//! combined format's texture barrier names the `DepthStencil` aspect, because
//! `separateDepthStencilLayouts` is off) and its data and expected values are
//! unchanged.
//! `draws_match_the_bound_pipeline_sample_count` keeps recording after it
//! destroys a view an ended pass used, which VkHost answers with
//! `InvalidHandle` until a destroy-while-recording policy is decided (#180).
//! Add `-- --ignored` to the command above to run it.
//!
//! Every context is headless and has the validation layer on. A validation
//! error anywhere in a test fails it, counted after every host is dropped so
//! device destruction is included. The tests hold one lock, so they never
//! share the device count or the GPU.

use std::sync::{Mutex, MutexGuard};

use gantry_host::context::{validation_errors, Context, SubgroupOps};
use gantry_host::vkhost::VkHost;
use gantry_host_api::conformance::{
    conformance_case_with_fixtures, conformance_with_fixtures, FixtureShader, Fixtures,
    ShaderProvider, ShaderRequest,
};
use gantry_host_api::device::A8Support;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc, ShaderFormat, ShaderStage};
use gantry_host_api::trace::{
    fixture, sha256, Expect, Pattern, Report, Trace, TraceOp, TracePlayer,
};
use gantry_host_api::HostGpu;

/// The variable that turns the device tests on.
const ENABLE: &str = "GANTRY_VKHOST_CONFORMANCE";
/// The variable that names the device index.
const DEVICE: &str = "GANTRY_VKHOST_DEVICE";

/// One test on the device at a time.
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

/// The device index to run on, or `None` when the tests are not enabled.
fn device() -> Option<usize> {
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        println!(
            "SKIPPED: {ENABLE} is not 1; the VkHost device conformance tests did not run \
             (set {ENABLE}=1 and {DEVICE}=N to run them)"
        );
        return None;
    }
    let device = match std::env::var(DEVICE) {
        Ok(index) => index
            .parse()
            .unwrap_or_else(|_| panic!("{DEVICE}={index:?} is not a device index")),
        Err(_) => 0,
    };
    Some(device)
}

fn lock() -> MutexGuard<'static, ()> {
    DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

/// A `VkHost` over a fresh headless context on `device`, validation on. When
/// the tests are enabled but the device is absent, this is a hard failure: a
/// green test must mean the device ran.
fn vkhost(device: usize) -> VkHost {
    let context = Context::new(true, Some(device), None).unwrap_or_else(|error| {
        panic!(
            "{ENABLE}=1 but no headless Vulkan device at index {device}: {error}; \
             run `cargo run --release --bin probe` and set {DEVICE}"
        )
    });
    VkHost::new(context).unwrap_or_else(|error| {
        panic!("{ENABLE}=1 but VkHost could not open device {device}: {error}")
    })
}

/// Fail when the validation layer counted an error since `before`.
fn assert_validation_clean(before: usize) {
    let errors = validation_errors() - before;
    assert_eq!(errors, 0, "{errors} Vulkan validation error(s)");
}

/// Check the pipeline-creation-feedback counters for internal consistency and
/// return whether the host's pipeline cache should report dirty.
///
/// Software rasterizers may leave `VALID_BIT` clear, so only relations that hold
/// for every driver are asserted: every valid feedback is exactly one hit or one
/// miss, valid feedback never exceeds the successful physical pipelines, and a
/// pipeline whose feedback is unknown or a miss dirties the cache.
fn assert_feedback_consistent(m: &gantry_host::vkhost::PipelineMetricsSnapshot) -> bool {
    let kinds = [
        (
            "graphics",
            m.physical_graphics_ok,
            m.feedback_valid_graphics,
            m.feedback_cache_hit_graphics,
            m.feedback_cache_miss_graphics,
        ),
        (
            "mesh",
            m.physical_mesh_ok,
            m.feedback_valid_mesh,
            m.feedback_cache_hit_mesh,
            m.feedback_cache_miss_mesh,
        ),
        (
            "compute",
            m.physical_compute_ok,
            m.feedback_valid_compute,
            m.feedback_cache_hit_compute,
            m.feedback_cache_miss_compute,
        ),
    ];
    let mut dirty = false;
    for (name, ok, valid, hit, miss) in kinds {
        assert_eq!(valid, hit + miss, "{name}: valid != hit + miss");
        assert!(
            valid <= ok,
            "{name}: {valid} valid feedback for {ok} pipelines"
        );
        dirty |= miss > 0 || valid < ok;
    }
    assert!(
        m.feedback_base_accel_count
            <= m.feedback_valid_graphics + m.feedback_valid_mesh + m.feedback_valid_compute
    );
    dirty || m.feedback_base_accel_count > 0
}

/// One push-block member's type (RFC 0008 section 6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Member {
    U32,
    UVec2,
    UVec4,
}

/// RFC 0008 section 2.2's field list of `signature`, as `(byte offset,
/// type)`, written from the RFC: constants at the current dword, a V# on a
/// multiple of 4, a `uvec2` per table range on an even dword, the S# table
/// address last, and one `u32` at 0 for an empty block. `None` for a
/// parameter the RFC does not map, which no host accepts either.
fn root_fields(signature: &RootSignatureDesc<'_>) -> Option<Vec<(u32, Member)>> {
    let mut fields = Vec::new();
    let mut at = 0u32;
    for parameter in signature.parameters {
        match *parameter {
            RootParameter::Constants { dword_count, .. } => {
                fields.extend((at..at + dword_count).map(|dword| (4 * dword, Member::U32)));
                at += dword_count;
            }
            RootParameter::Cbv { .. } | RootParameter::Srv { .. } | RootParameter::Uav { .. } => {
                at = at.next_multiple_of(4);
                fields.push((4 * at, Member::UVec4));
                at += 4;
            }
            RootParameter::Table { ranges, .. } => {
                at = at.next_multiple_of(2);
                for _ in ranges {
                    fields.push((4 * at, Member::UVec2));
                    at += 2;
                }
            }
            _ => return None,
        }
    }
    if !signature.static_samplers.is_empty() {
        at = at.next_multiple_of(2);
        fields.push((4 * at, Member::UVec2));
    }
    if fields.is_empty() {
        fields.push((0, Member::U32));
    }
    Some(fields)
}

/// SPIR-V words in instruction order, with ids handed out from 1.
struct Words {
    words: Vec<u32>,
    next: u32,
}

impl Words {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.words
            .push(((operands.len() as u32 + 1) << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    fn value(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = Vec::with_capacity(operands.len() + 2);
        all.push(ty);
        all.push(id);
        all.extend_from_slice(operands);
        self.op(opcode, &all);
        id
    }
}

/// The entry point of every [`RootFields`] module.
const ENTRY_POINT: &str = "main";

/// The stage's module for a pipeline on a signature with `fields`: one entry
/// point `main` that returns at once and one `PushConstant` `Block` variable
/// whose members are exactly `fields` (RFC 0008 section 6.3). It declares no
/// descriptor set, no binding and no buffer variable.
fn root_fields_module(stage: ShaderStage, fields: &[(u32, Member)]) -> Option<Vec<u32>> {
    // (execution model, execution mode operands after the entry id)
    let (model, mode): (u32, &[u32]) = match stage {
        ShaderStage::Vertex => (0, &[]),
        // OriginUpperLeft, as Vulkan requires.
        ShaderStage::Fragment => (4, &[7]),
        // LocalSize 1 1 1.
        ShaderStage::Compute => (5, &[17, 1, 1, 1]),
        _ => return None,
    };
    // Header: magic, SPIR-V 1.0, generator 0, the bound (patched), schema 0.
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0000, 0, 0, 0],
        next: 1,
    };
    let (main, block, push) = (w.id(), w.id(), w.id());
    w.op(17, &[1]); // OpCapability Shader
    w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![model, main];
    entry.extend(
        ENTRY_POINT
            .as_bytes()
            .iter()
            .copied()
            .chain([0])
            .collect::<Vec<u8>>()
            .chunks(4)
            .map(|chunk| {
                let mut word = [0u8; 4];
                word[..chunk.len()].copy_from_slice(chunk);
                u32::from_le_bytes(word)
            }),
    );
    w.op(15, &entry); // OpEntryPoint
    if !mode.is_empty() {
        let mut execution_mode = vec![main];
        execution_mode.extend_from_slice(mode);
        w.op(16, &execution_mode); // OpExecutionMode
    }
    w.op(71, &[block, 2]); // OpDecorate %block Block
    for (index, &(offset, _)) in fields.iter().enumerate() {
        w.op(72, &[block, index as u32, 35, offset]); // OpMemberDecorate Offset
    }
    let (void, function, uint, uvec2, uvec4) = (w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(19, &[void]); // OpTypeVoid
    w.op(33, &[function, void]); // OpTypeFunction
    w.op(21, &[uint, 32, 0]); // OpTypeInt 32 unsigned
    w.op(23, &[uvec2, uint, 2]); // OpTypeVector
    w.op(23, &[uvec4, uint, 4]);
    let mut members = vec![block];
    members.extend(fields.iter().map(|&(_, member)| match member {
        Member::U32 => uint,
        Member::UVec2 => uvec2,
        Member::UVec4 => uvec4,
    }));
    w.op(30, &members); // OpTypeStruct
    let pointer = w.id();
    w.op(32, &[pointer, 9, block]); // OpTypePointer PushConstant
    w.op(59, &[pointer, push, 9]); // OpVariable PushConstant
    let label = w.id();
    w.op(54, &[void, main, 0, function]); // OpFunction
    w.op(248, &[label]); // OpLabel
    w.op(253, &[]); // OpReturn
    w.op(56, &[]); // OpFunctionEnd
    w.words[3] = w.next;
    Some(w.words)
}

/// VkHost's [`ShaderProvider`]: a module that declares the requested
/// signature's RFC 0008 push fields (section 6.3), built from
/// [`ShaderRequest::root_signature`], for the three stages the suite uses.
/// The built-in `MinimalSpirv` declares no push block, which VkHost refuses
/// by name for every signature, because it checks each field.
struct RootFields;

impl ShaderProvider for RootFields {
    fn shader(&self, request: &ShaderRequest<'_>) -> Option<FixtureShader> {
        if request.format != ShaderFormat::Spirv {
            return None;
        }
        let fields = root_fields(request.root_signature)?;
        let words = root_fields_module(request.stage, &fields)?;
        Some(FixtureShader::spirv(words, ENTRY_POINT))
    }
}

#[test]
#[ignore = "blocked on the destroy-while-recording policy (#180); the boot path passes since #184"]
fn vkhost_runs_the_portable_hostgpu_conformance_suite() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let name = vkhost(device).adapter_info().name.clone();
    println!("conformance device {device}: {name}");
    conformance_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
    );
    assert_validation_clean(before);
}

/// (#189) RFC 0010's `global_barriers_follow_their_flag`: on VkHost the flag
/// is true, so the case runs its behaviour half (the pipeline sync, a narrow
/// barrier, no-ops, every refusal row with its string, and a submission that
/// carries them); on MockHost the flag is false and the same case asserts the
/// refusal half, so it skips the behaviour by name.
#[test]
fn global_barriers_follow_their_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "global_barriers_follow_their_flag";
    assert!(!MockHost::new().features().global_barriers);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    assert!(host.features().global_barriers);
    assert!(!host.features().memory_commands && !host.features().value_waits);
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: refusal half on MockHost, behaviour half on VkHost");
    assert_validation_clean(before);
}

/// `neutral_formats_follow_rfc_0011`: the three new
/// formats' row sizes, D3D12's typeless copy groups, integer clears in all
/// three places and the A8 rule, as one contract case on both hosts. On
/// MockHost the rule is native for every colour usage, so `A8Unorm` textures
/// are created; on VkHost the device's own rule decides, and the case creates
/// each texture the rule gives a path and refuses by name the ones it does
/// not. The case runs alone, like the barriers case above, since
/// the full suite stops at #180's case first.
#[test]
fn neutral_formats_follow_rfc_0011_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "neutral_formats_follow_rfc_0011";
    let mock = MockHost::new();
    assert_ne!(mock.features().a8, A8Support::NONE);
    assert!(!mock.features().a8.fallback);
    drop(mock);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    println!(
        "conformance:   VkHost reports A8Support {:?} on this device",
        host.features().a8
    );
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: A8 native on MockHost, the reported rule on VkHost");
    assert_validation_clean(before);
}

#[test]
fn extended_uncompressed_and_bc_formats_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "extended_uncompressed_and_bc_formats_round_trip";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

#[test]
fn compressed_uncompressed_copies_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "compressed_uncompressed_copies_follow_size_compatibility";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

#[test]
fn separate_alpha_blending_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "separate_alpha_blending_is_accepted_on_render_targets";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: accepted on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn standard_vertex_formats_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "standard_vertex_formats_are_accepted_in_graphics_pipelines";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: accepted on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn compute_subgroup_size_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "compute_subgroup_size_is_validated_and_optional";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: validated on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn structured_buffer_views_on_vkhost_and_mock() {
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::Format;
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "structured_buffer_views_are_validated";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );

    // Hardware range caps stay Unsupported on VkHost while MockHost accepts
    // them; typed views are now accepted on both hosts (`typed_buffer_views == true`).
    let mock = MockHost::new();
    let vk = vkhost(device);
    assert!(mock.features().typed_buffer_views);
    assert!(vk.features().typed_buffer_views);
    let mock_heap = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let vk_heap = vk
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let over_stride = BufferView::structured(0x1000, 0x4000 * 2, 0x4000);
    let over_records = BufferView::structured(0x1000, (u64::from(u32::MAX) + 1) * 16, 16);
    let typed = BufferView {
        format: Some(Format::R32Float),
        ..BufferView::raw(0x1000, 64)
    };
    assert_eq!(
        mock.write_descriptors(
            mock_heap,
            0,
            &[
                Descriptor::Buffer(over_stride),
                Descriptor::Buffer(over_records),
                Descriptor::Buffer(typed),
            ],
        ),
        Ok(())
    );
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Buffer(over_stride)]),
        Err(GpuError::Unsupported("structured buffer stride"))
    );
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Buffer(over_records)]),
        Err(GpuError::Unsupported("buffer view size"))
    );
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Buffer(typed)]),
        Ok(())
    );
    vk.destroy_descriptor_heap(vk_heap);
    mock.destroy_descriptor_heap(mock_heap);

    println!("{case}: validated on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn typed_buffer_views_follow_their_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "typed_buffer_views_follow_their_flag";
    assert!(MockHost::new().features().typed_buffer_views);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    assert!(host.features().typed_buffer_views);
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    println!("{case}: validated on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn sampled_3d_texture_views_on_vkhost_and_mock() {
    use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::{
        Format, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
    };
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let mock = MockHost::new();
    let vk = vkhost(device);

    let view_3d_of = |texture, format, mip_count| TextureViewDesc {
        texture,
        dimension: TextureViewDimension::D3,
        format,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count,
        base_layer: 0,
        layer_count: 1,
    };

    let tex_2d = vk
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view_2d = vk
        .create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))
        .unwrap();
    let tex_3d = vk
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view_3d = vk
        .create_texture_view(&view_3d_of(tex_3d, Format::R8G8B8A8Unorm, 1))
        .unwrap();

    let slot_2d = vk.image_slot(view_2d).unwrap();
    let slot_3d = vk.image_slot(view_3d).unwrap();
    assert_ne!(slot_2d, 0);
    assert_ne!(slot_3d, 0);
    assert_ne!(slot_2d, slot_3d);
    assert_eq!(vk.image_slot(view_3d), Ok(slot_3d));

    // Mixed 2D + 3D sampled texture views in the same SRV descriptor heap.
    let vk_heap = vk
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    assert_eq!(
        vk.write_descriptors(
            vk_heap,
            0,
            &[Descriptor::Texture(view_2d), Descriptor::Texture(view_3d)],
        ),
        Ok(())
    );

    let mock_tex_2d = mock
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let mock_view_2d = mock
        .create_texture_view(&TextureViewDesc::level_zero(
            mock_tex_2d,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let mock_tex_3d = mock
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let mock_view_3d = mock
        .create_texture_view(&view_3d_of(mock_tex_3d, Format::R8G8B8A8Unorm, 1))
        .unwrap();
    let mock_heap = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    assert_eq!(
        mock.write_descriptors(
            mock_heap,
            0,
            &[
                Descriptor::Texture(mock_view_2d),
                Descriptor::Texture(mock_view_3d),
            ],
        ),
        Ok(())
    );

    // Multi-mip 3D sampled views and integer 3D sampled views are accepted; non-sampled 3D is refused.
    let mipped_3d = vk
        .create_texture(
            &TextureDesc::texture_3d(4, 4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_mips(2),
        )
        .unwrap();
    let mipped_3d_view = vk
        .create_texture_view(&view_3d_of(mipped_3d, Format::R8G8B8A8Unorm, 2))
        .unwrap();
    assert!(vk.image_slot(mipped_3d_view).is_ok());
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Texture(mipped_3d_view)]),
        Ok(())
    );

    let int_3d = vk
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R32Uint,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let int_3d_view = vk
        .create_texture_view(&view_3d_of(int_3d, Format::R32Uint, 1))
        .unwrap();
    assert!(vk.image_slot(int_3d_view).is_ok());
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Texture(int_3d_view)]),
        Ok(())
    );

    let storage_only_3d = vk
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let storage_only_3d_view = vk
        .create_texture_view(&view_3d_of(storage_only_3d, Format::R8G8B8A8Unorm, 1))
        .unwrap();
    assert_eq!(
        vk.image_slot(storage_only_3d_view),
        Err(GpuError::InvalidArgument(
            "texture slot needs a sampled view"
        ))
    );
    assert_eq!(
        vk.write_descriptors(vk_heap, 0, &[Descriptor::Texture(storage_only_3d_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not a shader resource"
        ))
    );

    // 3D A8Unorm view on whichever path (native or fallback) the device gives.
    let a8_3d_desc = TextureDesc::texture_3d(4, 4, 4, Format::A8Unorm, TextureUsage::SAMPLED);
    if vk.features().a8.path(&a8_3d_desc).is_some() {
        let a8_3d = vk.create_texture(&a8_3d_desc).unwrap();
        let a8_3d_view = vk
            .create_texture_view(&view_3d_of(a8_3d, Format::A8Unorm, 1))
            .unwrap();
        let a8_slot = vk.image_slot(a8_3d_view).unwrap();
        assert_ne!(a8_slot, 0);
        assert_eq!(
            vk.write_descriptors(vk_heap, 0, &[Descriptor::Texture(a8_3d_view)]),
            Ok(())
        );
        vk.destroy_texture_view(a8_3d_view);
        vk.destroy_texture(a8_3d);
    }

    vk.destroy_descriptor_heap(vk_heap);
    for view in [
        storage_only_3d_view,
        int_3d_view,
        mipped_3d_view,
        view_3d,
        view_2d,
    ] {
        vk.destroy_texture_view(view);
    }
    for tex in [storage_only_3d, int_3d, mipped_3d, tex_3d, tex_2d] {
        vk.destroy_texture(tex);
    }
    mock.destroy_descriptor_heap(mock_heap);
    for view in [mock_view_3d, mock_view_2d] {
        mock.destroy_texture_view(view);
    }
    for tex in [mock_tex_3d, mock_tex_2d] {
        mock.destroy_texture(tex);
    }
    println!("sampled_3d_texture_views: validated on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn sampled_and_storage_dimensions_on_vkhost_and_mock() {
    use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::{
        Format, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
    };
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let mock = MockHost::new();
    let vk = vkhost(device);

    let both_usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        ..TextureUsage::NONE
    };
    for (host, is_vk) in [(&mock as &dyn HostGpu, false), (&vk as &dyn HostGpu, true)] {
        let t1d = host
            .create_texture(&TextureDesc::texture_1d(
                4,
                Format::R8G8B8A8Unorm,
                both_usage,
            ))
            .unwrap();
        let t1da = host
            .create_texture(
                &TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, both_usage).with_layers(3),
            )
            .unwrap();
        let t2da = host
            .create_texture(
                &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, both_usage).with_layers(12),
            )
            .unwrap();
        let v1d = host
            .create_texture_view(&TextureViewDesc {
                dimension: TextureViewDimension::D1,
                ..TextureViewDesc::level_zero(t1d, Format::R8G8B8A8Unorm)
            })
            .unwrap();
        let v1da = host
            .create_texture_view(&TextureViewDesc {
                dimension: TextureViewDimension::D1Array,
                ..TextureViewDesc::array(t1da, Format::R8G8B8A8Unorm, 3)
            })
            .unwrap();
        let v2da = host
            .create_texture_view(&TextureViewDesc::array(t2da, Format::R8G8B8A8Unorm, 4))
            .unwrap();
        let vcube = host
            .create_texture_view(&TextureViewDesc {
                texture: t2da,
                dimension: TextureViewDimension::Cube,
                format: Format::R8G8B8A8Unorm,
                aspect: TextureAspect::Color,
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 6,
            })
            .unwrap();

        let srv = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                4,
            ))
            .unwrap();
        assert_eq!(
            host.write_descriptors(
                srv,
                0,
                &[
                    Descriptor::Texture(v1d),
                    Descriptor::Texture(v1da),
                    Descriptor::Texture(v2da),
                    Descriptor::Texture(vcube),
                ],
            ),
            Ok(())
        );
        let uav = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::UnorderedAccessView,
                3,
            ))
            .unwrap();
        assert_eq!(
            host.write_descriptors(
                uav,
                0,
                &[
                    Descriptor::StorageTexture(v1d),
                    Descriptor::StorageTexture(v1da),
                    Descriptor::StorageTexture(v2da),
                ],
            ),
            Ok(())
        );
        let cube_uav = host.write_descriptors(uav, 0, &[Descriptor::StorageTexture(vcube)]);
        if is_vk {
            assert_eq!(cube_uav, Err(GpuError::Unsupported("storage slot view")));
        } else {
            assert_eq!(cube_uav, Ok(()));
        }

        host.destroy_descriptor_heap(uav);
        host.destroy_descriptor_heap(srv);
        for v in [vcube, v2da, v1da, v1d] {
            host.destroy_texture_view(v);
        }
        for t in [t2da, t1da, t1d] {
            host.destroy_texture(t);
        }
    }

    let cube_tex = vk
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(12),
        )
        .unwrap();
    let cube_arr_desc = TextureViewDesc {
        texture: cube_tex,
        dimension: TextureViewDimension::CubeArray,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 12,
    };
    if vk.context().features.image_cube_array {
        let v = vk.create_texture_view(&cube_arr_desc).unwrap();
        assert_ne!(vk.image_slot(v).unwrap(), 0);
        vk.destroy_texture_view(v);
    } else {
        assert_eq!(
            vk.create_texture_view(&cube_arr_desc),
            Err(GpuError::Unsupported("cube array views"))
        );
    }
    vk.destroy_texture(cube_tex);
    println!("sampled_and_storage_dimensions: validated on MockHost and VkHost");
    assert_validation_clean(before);
}

#[test]
fn the_buffer_copy_trace_plays_the_same_on_mock_and_vkhost() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();

    // The canonical recording replays on both hosts: every outcome, fence
    // value, description and readback matches, by logical id.
    let trace = Trace::from_jsonl(fixture::BUFFER_COPY_JSONL).expect("canonical trace");
    let player = TracePlayer::new(&trace).expect("valid trace");
    let ops = trace.ops.len();
    assert_eq!(
        player.play(&MockHost::new()),
        Report::Pass { ops },
        "MockHost"
    );
    assert_eq!(player.play(&vkhost(device)), Report::Pass { ops }, "VkHost");

    // The same script recorded on each host. A recording writes down what
    // its host actually returned, so comparing the two compares the
    // readbacks themselves, not only whether each replay passed.
    let on_mock = fixture::record_buffer_copy(Box::new(MockHost::new())).expect("MockHost run");
    let on_vk = fixture::record_buffer_copy(Box::new(vkhost(device))).expect("VkHost run");
    let names = |trace: &Trace| trace.ops.iter().map(TraceOp::name).collect::<Vec<_>>();
    assert_eq!(
        names(&on_vk),
        names(&on_mock),
        "the script took another path"
    );
    assert_eq!(on_vk.ops.len(), ops);
    let observed = |trace: &Trace| {
        trace
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    TraceOp::Read { .. } | TraceOp::FenceValue { .. } | TraceOp::BufferDesc { .. }
                )
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        observed(&on_vk),
        observed(&on_mock),
        "VkHost and MockHost read back different bytes, fence values or descriptions"
    );
    // Both read back exactly the pattern the script uploaded: the whole
    // readback buffer (as its digest) and its first 16 bytes.
    let pattern =
        Pattern::xorshift32(fixture::BUFFER_COPY_SEED, fixture::BUFFER_COPY_BYTES).bytes();
    let readbacks: Vec<(u64, u64, Expect)> = on_vk
        .ops
        .iter()
        .filter_map(|op| match op {
            TraceOp::Read {
                offset,
                size,
                outcome: Ok(expect),
                ..
            } => Some((*offset, *size, expect.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        readbacks,
        [
            (0, fixture::BUFFER_COPY_BYTES, Expect::of(&pattern)),
            (0, 16, Expect::of(&pattern[..16])),
        ]
    );
    // And VkHost's recording replays on MockHost, the fixture's second
    // direction.
    let back = TracePlayer::new(&on_vk).expect("valid VkHost recording");
    assert_eq!(back.play(&MockHost::new()), Report::Pass { ops });
    println!(
        "buffer_copy trace: {ops} ops pass on MockHost and VkHost; both read back {} B with sha256 {}",
        pattern.len(),
        hex(&sha256(&pattern))
    );
    assert_validation_clean(before);
}

#[test]
fn indirect_draws_follow_their_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "indirect_draws_follow_their_flag";
    assert!(!MockHost::new().features().indirect_draws);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    assert!(host.features().indirect_draws);
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

#[test]
fn queries_and_timestamps_follow_their_flags_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "queries_and_timestamps_follow_their_flags";
    let mock = MockHost::new();
    assert!(!mock.features().queries && !mock.features().timestamps);
    drop(mock);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

#[test]
fn selective_depth_stencil_clears_follow_their_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "selective_depth_stencil_clears_follow_their_flag";
    assert!(!MockHost::new().features().selective_depth_stencil_clears);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    assert!(host.features().selective_depth_stencil_clears);
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

/// (#274) `sampler_mirror_once_follows_its_flag`: MockHost reports the flag
/// false and the case asserts the refusal half; VkHost reports exactly what
/// the device's `samplerMirrorClampToEdge` says, so the case runs its
/// behaviour half where the feature exists and the refusal half (the feature
/// absent, named) where it does not.
#[test]
fn sampler_mirror_once_follows_its_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "sampler_mirror_once_follows_its_flag";
    assert!(!MockHost::new().features().sampler_mirror_once);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    let supported = host.context().features.sampler_mirror_clamp_to_edge;
    assert_eq!(host.features().sampler_mirror_once, supported);
    println!(
        "{case}: samplerMirrorClampToEdge {} on {}",
        if supported { "present" } else { "ABSENT" },
        host.adapter_info().name
    );
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

/// (#344) `stencil_reference_follows_its_flag`: MockHost reports the flag
/// false and the case asserts the refusal half (its stencil state is still
/// recorded); VkHost implements the reference, so the case runs its
/// behaviour half: a stencil state without a stencil plane refused by name,
/// one with a stencil format created, and the reference accepted repeatedly
/// on a graphics list.
#[test]
fn stencil_reference_follows_its_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "stencil_reference_follows_its_flag";
    assert!(!MockHost::new().features().stencil_reference);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    assert!(host.features().stencil_reference);
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

/// (#360) `depth_bounds_follow_its_flag`: MockHost reports the flag false
/// and the case asserts the refusal half (its bounds-test enable is still
/// recorded); VkHost reports exactly what the device's core `depthBounds`
/// feature says, so the case runs its behaviour half where the feature
/// exists and the refusal half (named `"depth bounds"`) where it does not.
#[test]
fn depth_bounds_follow_its_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "depth_bounds_follow_its_flag";
    assert!(!MockHost::new().features().depth_bounds);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    let supported = host.context().features.depth_bounds;
    assert_eq!(host.features().depth_bounds, supported);
    println!(
        "{case}: depthBounds {} on {}",
        if supported { "present" } else { "ABSENT" },
        host.adapter_info().name
    );
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

/// (#360) `conservative_rasterization_follows_its_flag`: MockHost reports
/// the flag false and the case asserts the refusal half; VkHost reports
/// exactly what the device's `VK_EXT_conservative_rasterization` says, so
/// the case runs its behaviour half where the extension exists and the
/// refusal half (named) where it does not.
#[test]
fn conservative_rasterization_follows_its_flag_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "conservative_rasterization_follows_its_flag";
    assert!(!MockHost::new().features().conservative_rasterization);
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    let host = vkhost(device);
    let supported = host.context().features.conservative_rasterization;
    assert_eq!(host.features().conservative_rasterization, supported);
    println!(
        "{case}: VK_EXT_conservative_rasterization {} on {} (primitiveOverestimationSize {})",
        if supported { "present" } else { "ABSENT" },
        host.adapter_info().name,
        host.context()
            .features
            .conservative_raster_limits
            .primitive_overestimation_size
    );
    drop(host);
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_validation_clean(before);
}

#[test]
fn graphics_subgroup_size_on_vkhost_and_mock() {
    use ash::vk;
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, DrawArgs,
        Extent3, Offset3, RenderPassDesc, ScissorRect, SubmitDesc, TextureSubresource, Viewport,
    };
    use gantry_host_api::pipeline::{
        DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
        MeshPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState, ShaderCode,
        ShaderDesc,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "graphics_subgroup_size_is_validated_and_optional";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );

    let vk = vkhost(device);
    let features = &vk.context().features;
    let control = features.subgroup_size_control;
    let min_size = features.min_subgroup_size;
    let max_size = features.max_subgroup_size;
    let req_stages = features.required_subgroup_size_stages;
    let can_frag_subgroup = features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::FRAGMENT)
        && features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC);
    let can_vertex_subgroup = features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::VERTEX)
        && features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC);

    let str_words = |text: &str| -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let build_vs = |read_sg: bool| -> Vec<u32> {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0300, 0, 0, 0],
            next: 1,
        };
        let (main, in_vid, out_pos, out_v_sg, push, block) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        let in_sg = read_sg.then(|| w.id());
        w.op(17, &[1]); // OpCapability Shader
        if read_sg {
            w.op(17, &[61]); // OpCapability GroupNonUniform
        }
        w.op(14, &[0, 1]);
        let mut entry = vec![0, main];
        entry.extend(str_words(ENTRY_POINT));
        entry.extend_from_slice(&[in_vid, out_pos, out_v_sg]);
        if let Some(sg) = in_sg {
            entry.push(sg);
        }
        w.op(15, &entry);
        w.op(71, &[in_vid, 11, 42]);
        w.op(71, &[out_pos, 11, 0]);
        w.op(71, &[out_v_sg, 30, 0]);
        if let Some(sg) = in_sg {
            w.op(71, &[sg, 11, 36]);
        }
        w.op(71, &[block, 2]);
        w.op(72, &[block, 0, 35, 0]);
        let (void, fn_ty, bool_ty, uint, float, vec4) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(20, &[bool_ty]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[vec4, float, 4]);
        w.op(30, &[block, uint]);
        let (c0u, c1u, c2u) = (w.id(), w.id(), w.id());
        w.op(43, &[uint, c0u, 0]);
        w.op(43, &[uint, c1u, 1]);
        w.op(43, &[uint, c2u, 2]);
        let (cm1, c3, c0, c1) = (w.id(), w.id(), w.id(), w.id());
        w.op(43, &[float, cm1, (-1.0f32).to_bits()]);
        w.op(43, &[float, c3, 3.0f32.to_bits()]);
        w.op(43, &[float, c0, 0.0f32.to_bits()]);
        w.op(43, &[float, c1, 1.0f32.to_bits()]);
        let (ptr_in_uint, ptr_out_uint, ptr_out_vec4, ptr_push) = (w.id(), w.id(), w.id(), w.id());
        w.op(32, &[ptr_in_uint, 1, uint]);
        w.op(32, &[ptr_out_uint, 3, uint]);
        w.op(32, &[ptr_out_vec4, 3, vec4]);
        w.op(32, &[ptr_push, 9, block]);
        w.op(59, &[ptr_in_uint, in_vid, 1]);
        w.op(59, &[ptr_out_vec4, out_pos, 3]);
        w.op(59, &[ptr_out_uint, out_v_sg, 3]);
        w.op(59, &[ptr_push, push, 9]);
        if let Some(sg) = in_sg {
            w.op(59, &[ptr_in_uint, sg, 1]);
        }
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        let vid = w.value(61, uint, &[in_vid]);
        let is_1 = w.value(170, bool_ty, &[vid, c1u]);
        let is_2 = w.value(170, bool_ty, &[vid, c2u]);
        let x = w.value(169, float, &[is_1, c3, cm1]);
        let y = w.value(169, float, &[is_2, c3, cm1]);
        let pos = w.value(80, vec4, &[x, y, c0, c1]);
        w.op(62, &[out_pos, pos]);
        let v_sg = match in_sg {
            Some(sg) => w.value(61, uint, &[sg]),
            None => c0u,
        };
        w.op(62, &[out_v_sg, v_sg]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    let build_fs_sg = || -> Vec<u32> {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0300, 0, 0, 0],
            next: 1,
        };
        let (main, in_v_sg, in_f_sg, out_color, push, block) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]);
        w.op(17, &[61]);
        w.op(14, &[0, 1]);
        let mut entry = vec![4, main];
        entry.extend(str_words(ENTRY_POINT));
        entry.extend_from_slice(&[in_v_sg, in_f_sg, out_color]);
        w.op(15, &entry);
        w.op(16, &[main, 7]);
        w.op(71, &[in_v_sg, 30, 0]);
        w.op(71, &[in_v_sg, 14]);
        w.op(71, &[in_f_sg, 11, 36]);
        w.op(71, &[in_f_sg, 14]);
        w.op(71, &[out_color, 30, 0]);
        w.op(71, &[block, 2]);
        w.op(72, &[block, 0, 35, 0]);
        let (void, fn_ty, uint, uvec2) = (w.id(), w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(23, &[uvec2, uint, 2]);
        w.op(30, &[block, uint]);
        let (ptr_in_uint, ptr_out_uvec2, ptr_push) = (w.id(), w.id(), w.id());
        w.op(32, &[ptr_in_uint, 1, uint]);
        w.op(32, &[ptr_out_uvec2, 3, uvec2]);
        w.op(32, &[ptr_push, 9, block]);
        w.op(59, &[ptr_in_uint, in_v_sg, 1]);
        w.op(59, &[ptr_in_uint, in_f_sg, 1]);
        w.op(59, &[ptr_out_uvec2, out_color, 3]);
        w.op(59, &[ptr_push, push, 9]);
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        let v_sg = w.value(61, uint, &[in_v_sg]);
        let f_sg = w.value(61, uint, &[in_f_sg]);
        let out = w.value(80, uvec2, &[v_sg, f_sg]);
        w.op(62, &[out_color, out]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    let sig_desc = RootSignatureDesc::new(&[]);
    let signature = vk.create_root_signature(&sig_desc).unwrap();
    let fields = root_fields(&sig_desc).unwrap();
    let vs_plain = build_vs(false);
    let vs_sg = build_vs(true);
    let fs_noop = root_fields_module(ShaderStage::Fragment, &fields).unwrap();
    let fs_sg = build_fs_sg();
    let fs_words = if can_frag_subgroup { &fs_sg } else { &fs_noop };
    let targets = [RenderTargetState::new(if can_frag_subgroup {
        Format::R32G32Uint
    } else {
        Format::R8G8B8A8Unorm
    })];
    let base = GraphicsPipelineDesc {
        root_signature: signature,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_plain),
            ENTRY_POINT,
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(fs_words),
            ENTRY_POINT,
        ),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    for invalid in [0, 3] {
        assert_eq!(
            vk.create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(base).with_vertex_subgroup_size(invalid),
            ),
            Err(GpuError::InvalidArgument("subgroup size"))
        );
        assert_eq!(
            vk.create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(invalid),
            ),
            Err(GpuError::InvalidArgument("subgroup size"))
        );
    }
    assert_eq!(
        vk.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(1024),
        ),
        Err(GpuError::Unsupported("subgroup size"))
    );

    // RFC 0024's shared predicate, not the explicit-only gate: both shaders
    // that read SubgroupSize declare GroupNonUniform (BASIC). On a fallback
    // device (for example MoltenVK: requiredSubgroupSizeStages empty, default
    // width 32), a supported stage accepts width 32 and refuses other widths.
    let stage_supports = |stage: vk::ShaderStageFlags, width: u32| {
        features
            .subgroup_size_plan(width, stage, SubgroupOps::default(), false, None)
            .is_ok()
    };
    let mut widths = vec![8u32, 32u32, 64u32];
    if min_size > 0 && !widths.contains(&min_size) {
        widths.push(min_size);
    }
    if max_size > 0 && !widths.contains(&max_size) {
        widths.push(max_size);
    }

    const DIM: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const READBACK_BYTES: u64 = (ROW_PITCH * DIM) as u64;
    let rt_format = targets[0].format;
    let rt = vk
        .create_texture(&TextureDesc::texture_2d(
            DIM,
            DIM,
            rt_format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let view = vk
        .create_texture_view(&TextureViewDesc::level_zero(rt, rt_format))
        .unwrap();
    let readback = vk
        .create_buffer(
            &BufferDesc::new(READBACK_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    let fence = vk.create_fence(0).unwrap();
    let mut fence_value = 0u64;

    let mut draw_and_read_u32x2 = |pipeline, mesh_draw: bool| -> Vec<[u32; 2]> {
        vk.begin_command_list(list).unwrap();
        vk.barriers(
            list,
            &[Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .unwrap();
        vk.begin_render_pass(
            list,
            &RenderPassDesc::color(&[ColorAttachment::clear(view, [0.0; 4])]),
        )
        .unwrap();
        vk.set_viewports(list, &[Viewport::new(0.0, 0.0, DIM as f32, DIM as f32)])
            .unwrap();
        vk.set_scissors(list, &[ScissorRect::new(0, 0, DIM, DIM)])
            .unwrap();
        vk.bind_graphics_pipeline(list, pipeline).unwrap();
        if mesh_draw {
            vk.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))
                .unwrap();
        } else {
            vk.draw(list, DrawArgs::new(3)).unwrap();
        }
        vk.end_render_pass(list).unwrap();
        let colour = SubresourceRange::single(TextureAspect::Color);
        vk.barriers(
            list,
            &[
                Barrier::texture(
                    rt,
                    colour,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )
        .unwrap();
        vk.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: ROW_PITCH,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: colour,
                    offset: Offset3::ZERO,
                },
                extent: Extent3::texture_2d(DIM, DIM),
            },
        )
        .unwrap();
        vk.barriers(
            list,
            &[
                Barrier::texture(rt, colour, ResourceState::CopySource, ResourceState::Common),
                Barrier::buffer(readback, ResourceState::CopyDest, ResourceState::Common),
            ],
        )
        .unwrap();
        vk.end_command_list(list).unwrap();
        fence_value += 1;
        vk.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_value))
            .unwrap();
        vk.wait_fence(fence, fence_value, Some(10_000_000_000))
            .unwrap();
        let mut raw = vec![0u8; READBACK_BYTES as usize];
        let mut win = vk.map_buffer(readback, 0, READBACK_BYTES).unwrap();
        win.read(0, &mut raw).unwrap();
        vk.unmap_buffer(win);
        let mut pixels = Vec::with_capacity((DIM * DIM) as usize);
        for y in 0..DIM as usize {
            let row = &raw[y * ROW_PITCH as usize..][..(DIM as usize * 8)];
            for px in row.chunks_exact(8) {
                pixels.push([
                    u32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                    u32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                ]);
            }
        }
        pixels
    };

    let mut observed_frag = Vec::new();
    let mut observed_vertex = Vec::new();
    for &width in &widths {
        let vs_desc = if can_vertex_subgroup {
            GraphicsPipelineDesc {
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vs_sg),
                    ENTRY_POINT,
                ),
                ..base
            }
        } else {
            base
        };
        let vs_res = vk.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(vs_desc).with_vertex_subgroup_size(width),
        );
        if stage_supports(vk::ShaderStageFlags::VERTEX, width) {
            let p = vs_res.unwrap();
            if can_vertex_subgroup && can_frag_subgroup {
                let pixels = draw_and_read_u32x2(p, false);
                assert!(
                    pixels.iter().all(|&px| px[0] == width),
                    "vertex subgroup size {width} mismatch: {pixels:?}"
                );
                observed_vertex.push(pixels[0][0]);
            }
            vk.destroy_graphics_pipeline(p);
        } else {
            assert_eq!(vs_res, Err(GpuError::Unsupported("subgroup size")));
        }

        let fs_res = vk.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(width),
        );
        if stage_supports(vk::ShaderStageFlags::FRAGMENT, width) {
            let p = fs_res.unwrap();
            if can_frag_subgroup {
                let pixels = draw_and_read_u32x2(p, false);
                assert!(
                    pixels.iter().all(|&px| px == [0, width]),
                    "fragment subgroup size {width} mismatch: {pixels:?}"
                );
                observed_frag.push(pixels[0][1]);
            }
            vk.destroy_graphics_pipeline(p);
        } else {
            assert_eq!(fs_res, Err(GpuError::Unsupported("subgroup size")));
        }
    }

    // Also exercise multi-variant A8 pipeline creation when A8 render targets are supported.
    let a8_desc = TextureDesc::texture_2d(4, 4, Format::A8Unorm, TextureUsage::RENDER_TARGET);
    if vk.features().a8.path(&a8_desc).is_some()
        && stage_supports(vk::ShaderStageFlags::FRAGMENT, min_size)
    {
        let a8_targets = [RenderTargetState::new(Format::A8Unorm)];
        let a8_base = GraphicsPipelineDesc {
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fs_noop),
                ENTRY_POINT,
            ),
            render_targets: &a8_targets,
            ..base
        };
        let p = vk
            .create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(a8_base).with_fragment_subgroup_size(min_size),
            )
            .unwrap();
        vk.destroy_graphics_pipeline(p);
    }

    // Exercise MeshPipelineDescEx::with_fragment_subgroup_size when mesh shaders are supported.
    let mut observed_mesh_frag = Vec::new();
    if vk.features().mesh_shaders {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0600, 0, 0, 0],
            next: 1,
        };
        let (main, verts, indices, out_v_sg, push, push_block, vtx_block) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]); // OpCapability Shader
        w.op(17, &[5283]); // OpCapability MeshShadingEXT
        w.op(10, &str_words("SPV_EXT_mesh_shader"));
        w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
        let mut entry = vec![5365, main];
        entry.extend(str_words(ENTRY_POINT));
        entry.extend_from_slice(&[verts, indices, out_v_sg, push]);
        w.op(15, &entry);
        w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
        w.op(16, &[main, 26, 3]); // OutputVertices 3
        w.op(16, &[main, 5270, 1]); // OutputPrimitivesEXT 1
        w.op(16, &[main, 5298]); // OutputTrianglesEXT
        w.op(71, &[push_block, 2]);
        w.op(72, &[push_block, 0, 35, 0]);
        w.op(71, &[vtx_block, 2]);
        w.op(72, &[vtx_block, 0, 11, 0]);
        w.op(71, &[indices, 11, 5296]);
        w.op(71, &[out_v_sg, 30, 0]);
        let (void, fn_ty, uint, float, uvec3, vec4) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[uvec3, uint, 3]);
        w.op(23, &[vec4, float, 4]);
        let (c0u, c1u, c2u, c3u) = (w.id(), w.id(), w.id(), w.id());
        w.op(43, &[uint, c0u, 0]);
        w.op(43, &[uint, c1u, 1]);
        w.op(43, &[uint, c2u, 2]);
        w.op(43, &[uint, c3u, 3]);
        let (cm1, c3, c0, c1) = (w.id(), w.id(), w.id(), w.id());
        w.op(43, &[float, cm1, (-1.0f32).to_bits()]);
        w.op(43, &[float, c3, 3.0f32.to_bits()]);
        w.op(43, &[float, c0, 0.0f32.to_bits()]);
        w.op(43, &[float, c1, 1.0f32.to_bits()]);
        let (vtx_arr, idx_arr, sg_arr) = (w.id(), w.id(), w.id());
        w.op(30, &[vtx_block, vec4]);
        w.op(28, &[vtx_arr, vtx_block, c3u]);
        w.op(28, &[idx_arr, uvec3, c1u]);
        w.op(28, &[sg_arr, uint, c3u]);
        w.op(30, &[push_block, uint]);
        let (ptr_verts, ptr_indices, ptr_sg_arr, ptr_vec4, ptr_uvec3, ptr_uint, ptr_push) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(32, &[ptr_verts, 3, vtx_arr]);
        w.op(32, &[ptr_indices, 3, idx_arr]);
        w.op(32, &[ptr_sg_arr, 3, sg_arr]);
        w.op(32, &[ptr_vec4, 3, vec4]);
        w.op(32, &[ptr_uvec3, 3, uvec3]);
        w.op(32, &[ptr_uint, 3, uint]);
        w.op(32, &[ptr_push, 9, push_block]);
        w.op(59, &[ptr_verts, verts, 3]);
        w.op(59, &[ptr_indices, indices, 3]);
        w.op(59, &[ptr_sg_arr, out_v_sg, 3]);
        w.op(59, &[ptr_push, push, 9]);
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        w.op(5295, &[c3u, c1u]);
        for (idx, x, y) in [(c0u, cm1, cm1), (c1u, c3, cm1), (c2u, cm1, c3)] {
            let pos = w.value(80, vec4, &[x, y, c0, c1]);
            let pos_ptr = w.value(65, ptr_vec4, &[verts, idx, c0u]);
            w.op(62, &[pos_ptr, pos]);
            let sg_ptr = w.value(65, ptr_uint, &[out_v_sg, idx]);
            w.op(62, &[sg_ptr, c0u]);
        }
        let tri = w.value(80, uvec3, &[c0u, c1u, c2u]);
        let tri_ptr = w.value(65, ptr_uvec3, &[indices, c0u]);
        w.op(62, &[tri_ptr, tri]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;

        let mesh_base = MeshPipelineDesc {
            root_signature: signature,
            task: None,
            mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&w.words), ENTRY_POINT),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(fs_words),
                ENTRY_POINT,
            ),
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        for invalid in [0, 3] {
            assert_eq!(
                vk.create_mesh_pipeline_ex(
                    &MeshPipelineDescEx::new(mesh_base).with_fragment_subgroup_size(invalid),
                ),
                Err(GpuError::InvalidArgument("subgroup size"))
            );
        }
        assert_eq!(
            vk.create_mesh_pipeline_ex(
                &MeshPipelineDescEx::new(mesh_base).with_fragment_subgroup_size(1024),
            ),
            Err(GpuError::Unsupported("subgroup size"))
        );
        for &width in &widths {
            let res = vk.create_mesh_pipeline_ex(
                &MeshPipelineDescEx::new(mesh_base).with_fragment_subgroup_size(width),
            );
            if stage_supports(vk::ShaderStageFlags::FRAGMENT, width) {
                let p = res.unwrap();
                if can_frag_subgroup {
                    let pixels = draw_and_read_u32x2(p, true);
                    assert!(
                        pixels.iter().all(|&px| px == [0, width]),
                        "mesh fragment subgroup size {width} mismatch: {pixels:?}"
                    );
                    observed_mesh_frag.push(pixels[0][1]);
                }
                vk.destroy_graphics_pipeline(p);
            } else {
                assert_eq!(res, Err(GpuError::Unsupported("subgroup size")));
            }
        }
    }

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_buffer(readback);
    vk.destroy_texture_view(view);
    vk.destroy_texture(rt);
    vk.destroy_root_signature(signature);
    println!(
        "{case}: validated on {} (control={}, min..=max={}..={}, stages={:?}, readback_frag={:?}, readback_vertex={:?}, readback_mesh_frag={:?})",
        vk.adapter_info().name,
        control,
        min_size,
        max_size,
        req_stages,
        observed_frag,
        observed_vertex,
        observed_mesh_frag,
    );
    drop(vk);
    assert_validation_clean(before);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn issue_532_contract_cases_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let cases = [
        "read_only_depth_attachment_rules",
        "blend_factor_follows_its_flag",
        "dual_source_blend_follows_its_flag",
        "sparse_render_targets_follow_its_flag",
        "indirect_dispatch_ex_follows_its_flags",
    ];
    for case in cases {
        conformance_case_with_fixtures(
            || Box::new(MockHost::new()) as Box<dyn HostGpu>,
            &Fixtures::new(&RootFields),
            case,
        );
        conformance_case_with_fixtures(
            || Box::new(vkhost(device)) as Box<dyn HostGpu>,
            &Fixtures::new(&RootFields),
            case,
        );
    }
    let host = vkhost(device);
    let f = host.features();
    assert!(f.blend_factor);
    assert!(f.sparse_render_targets);
    assert!(f.indirect_dispatch_multi);
    assert!(f.indirect_dispatch_count);
    println!(
        "issue_532_contract_cases: depth_bias_clamp={} dual_source_blend={}",
        f.depth_bias_clamp, f.dual_source_blend
    );
    drop(host);
    assert_validation_clean(before);
}

fn str_to_spirv(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn build_fullscreen_vs_with_z() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        next: 1,
    };
    let (main, vidx, pos, push, block) = (w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]);
    w.op(14, &[0, 1]);
    let mut ep = vec![0, main];
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.extend_from_slice(&[vidx, pos, push]);
    w.op(15, &ep);
    w.op(71, &[vidx, 11, 42]);
    w.op(71, &[pos, 11, 0]);
    w.op(71, &[block, 2]);
    w.op(72, &[block, 0, 35, 0]);
    w.op(72, &[block, 1, 35, 4]);
    let void = w.id();
    let fn_ty = w.id();
    let bool_ty = w.id();
    let uint = w.id();
    let float = w.id();
    let vec4 = w.id();
    let ptr_in_u = w.id();
    let ptr_out_v4 = w.id();
    let ptr_push_blk = w.id();
    let ptr_push_u32 = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(20, &[bool_ty]);
    w.op(21, &[uint, 32, 0]);
    w.op(22, &[float, 32]);
    w.op(23, &[vec4, float, 4]);
    w.op(30, &[block, uint, uint]);
    w.op(32, &[ptr_in_u, 1, uint]);
    w.op(32, &[ptr_out_v4, 3, vec4]);
    w.op(32, &[ptr_push_blk, 9, block]);
    w.op(32, &[ptr_push_u32, 9, uint]);
    let (c1, c2, fm1, f1, f3) = (w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(43, &[uint, c1, 1]);
    w.op(43, &[uint, c2, 2]);
    w.op(43, &[float, fm1, (-1.0f32).to_bits()]);
    w.op(43, &[float, f1, 1.0f32.to_bits()]);
    w.op(43, &[float, f3, 3.0f32.to_bits()]);
    w.op(59, &[ptr_in_u, vidx, 1]);
    w.op(59, &[ptr_out_v4, pos, 3]);
    w.op(59, &[ptr_push_blk, push, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let idx = w.value(61, uint, &[vidx]);
    let is1 = w.value(170, bool_ty, &[idx, c1]);
    let is2 = w.value(170, bool_ty, &[idx, c2]);
    let x = w.value(169, float, &[is1, f3, fm1]);
    let y = w.value(169, float, &[is2, f3, fm1]);
    let pz = w.value(65, ptr_push_u32, &[push, c1]);
    let z_u = w.value(61, uint, &[pz]);
    let z = w.value(124, float, &[z_u]);
    let out_v = w.value(80, vec4, &[x, y, z, f1]);
    w.op(62, &[pos, out_v]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

fn build_depth_fetch_fs_with_set0() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        next: 1,
    };
    let (main, out_c, imgs, push, block) = (w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]); // Shader
    w.op(17, &[5302]); // RuntimeDescriptorArray
    w.op(14, &[0, 1]);
    let mut ep = vec![4, main];
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.extend_from_slice(&[out_c, imgs, push]);
    w.op(15, &ep);
    w.op(16, &[main, 7]); // OriginUpperLeft
    w.op(71, &[out_c, 30, 0]);
    w.op(71, &[imgs, 34, 0]); // DescriptorSet 0
    w.op(71, &[imgs, 33, 0]); // Binding 0
    w.op(71, &[block, 2]);
    w.op(72, &[block, 0, 35, 0]); // u32 img_slot
    w.op(72, &[block, 1, 35, 4]); // u32 depth_z
    let void = w.id();
    let fn_ty = w.id();
    let uint = w.id();
    let sint = w.id();
    let float = w.id();
    let vec4 = w.id();
    let ivec2 = w.id();
    let img_ty = w.id();
    let rarr_img = w.id();
    let ptr_uc_rarr = w.id();
    let ptr_uc_img = w.id();
    let ptr_out_v4 = w.id();
    let ptr_push_blk = w.id();
    let ptr_push_u32 = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(21, &[sint, 32, 1]);
    w.op(22, &[float, 32]);
    w.op(23, &[vec4, float, 4]);
    w.op(23, &[ivec2, sint, 2]);
    // OpTypeImage float, 2D(1), depth(0), arrayed(0), ms(0), sampled(1), Unknown(0)
    w.op(25, &[img_ty, float, 1, 0, 0, 0, 1, 0]);
    w.op(29, &[rarr_img, img_ty]); // OpTypeRuntimeArray
    w.op(32, &[ptr_uc_rarr, 0, rarr_img]); // UniformConstant
    w.op(32, &[ptr_uc_img, 0, img_ty]);
    w.op(32, &[ptr_out_v4, 3, vec4]);
    w.op(30, &[block, uint, uint]);
    w.op(32, &[ptr_push_blk, 9, block]);
    w.op(32, &[ptr_push_u32, 9, uint]);
    let (c0u, c0i, f0, f1) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[uint, c0u, 0]);
    w.op(43, &[sint, c0i, 0]);
    w.op(43, &[float, f0, 0.0f32.to_bits()]);
    w.op(43, &[float, f1, 1.0f32.to_bits()]);
    let coord0 = w.id();
    w.op(44, &[ivec2, coord0, c0i, c0i]); // OpConstantComposite ivec2(0,0)
    w.op(59, &[ptr_out_v4, out_c, 3]);
    w.op(59, &[ptr_uc_rarr, imgs, 0]);
    w.op(59, &[ptr_push_blk, push, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let pslot = w.value(65, ptr_push_u32, &[push, c0u]);
    let slot = w.value(61, uint, &[pslot]);
    let pimg = w.value(65, ptr_uc_img, &[imgs, slot]);
    let img = w.value(61, img_ty, &[pimg]);
    // OpImageFetch with Lod(2) = 0i
    let sample = w.value(95, vec4, &[img, coord0, 2, c0i]);
    let r = w.value(81, float, &[sample, 0]);
    let out_v = w.value(80, vec4, &[r, f0, f0, f1]);
    w.op(62, &[out_c, out_v]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

#[test]
fn vkhost_read_only_depth_concurrent_sampling_has_zero_validation_errors() {
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DepthAttachment, DrawArgs,
        Extent3, RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource,
        Viewport,
    };
    use gantry_host_api::descriptor::CompareOp;
    use gantry_host_api::pipeline::{
        DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
        RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    };

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let vk = vkhost(device);
    if !vk.features().extended_samplers {
        println!("read_only_depth_concurrent_sampling: SKIPPED (no extended_samplers)");
        return;
    }

    let rt = vk
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R32G32B32A32Float,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = vk
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R32G32B32A32Float))
        .unwrap();
    let depth_tex = vk
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let depth_view = vk
        .create_texture_view(&TextureViewDesc::level_zero(depth_tex, Format::D32Float))
        .unwrap();
    let img_slot = vk.image_slot(depth_view).unwrap();
    let readback = vk
        .create_buffer(
            &BufferDesc::new(1024, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&params))
        .unwrap();
    let vs = build_fullscreen_vs_with_z();
    let fs = build_depth_fetch_fs_with_set0();
    let targets = [RenderTargetState::new(Format::R32G32B32A32Float)];
    let pipe = vk
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs), ENTRY_POINT),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs), ENTRY_POINT),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState {
                test: true,
                write: false,
                compare: CompareOp::Less,
                ..DepthState::disabled()
            },
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();

    let list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    vk.begin_command_list(list).unwrap();
    vk.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                depth_tex,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
        ],
    )
    .unwrap();
    vk.clear_depth_stencil(list, depth_view, 0.5, 0).unwrap();
    vk.barriers(
        list,
        &[Barrier::texture(
            depth_tex,
            SubresourceRange::single(TextureAspect::Depth),
            ResourceState::DepthStencilWrite,
            ResourceState::DepthStencilRead,
        )],
    )
    .unwrap();

    // Pass 1: z = 0.25 (< 0.5 depth buffer) passes depth test AND fragment shader samples same depth texture via SRV.
    vk.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [0.0; 4])])
            .with_depth(DepthAttachment::read_only(depth_view)),
    )
    .unwrap();
    vk.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    vk.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();
    vk.bind_graphics_pipeline(list, pipe).unwrap();
    let pass_consts = [img_slot, 0.25f32.to_bits()];
    vk.set_root_constants(list, RootConstants::new(0, &pass_consts))
        .unwrap();
    vk.draw(list, DrawArgs::new(3)).unwrap();
    vk.end_render_pass(list).unwrap();

    vk.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 0,
            texture: TextureSubresource::whole(rt, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();
    vk.end_command_list(list).unwrap();

    let fence = vk.create_fence(0).unwrap();
    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut raw = [0u8; 16];
    let mut win = vk.map_buffer(readback, 0, 16).unwrap();
    win.read(0, &mut raw).unwrap();
    vk.unmap_buffer(win);
    let r = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    assert!(
        (r - 0.5).abs() < 1e-4,
        "expected concurrent depth SRV fetch == 0.5 while depth test active, got {r}"
    );

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_graphics_pipeline(pipe);
    vk.destroy_root_signature(sig);
    vk.destroy_buffer(readback);
    vk.destroy_texture_view(depth_view);
    vk.destroy_texture(depth_tex);
    vk.destroy_texture_view(rt_view);
    vk.destroy_texture(rt);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn vkhost_fixed_function_ex_and_pipeline_cache_on_gpu() {
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3,
        RenderPassDescEx, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView, Viewport,
    };
    use gantry_host_api::pipeline::{
        BlendFactor, BlendState, DepthBias, DepthState, GraphicsPipelineDesc,
        GraphicsPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState,
        RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexBindingDesc, VertexElement,
        VertexFormat,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    };

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    use gantry_host::vkhost::{PipelineCacheInitStatus, PipelineCacheRejectReason};
    let vk0 = vkhost(device);
    assert_eq!(
        vk0.pipeline_cache_init_status(),
        PipelineCacheInitStatus::NotSupplied
    );
    drop(vk0);

    let vk =
        VkHost::with_pipeline_cache(Context::new(true, Some(device), None).unwrap(), &[]).unwrap();
    assert_eq!(
        vk.pipeline_cache_init_status(),
        PipelineCacheInitStatus::EmptySupplied
    );

    // Fullscreen triangle vertex shader reading per-vertex slot 0 (vec2 pos) + per-instance slot 1 (vec4 color)
    let build_inst_vs = || -> Vec<u32> {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (main, in_pos, in_col, out_pos, out_col, push, block) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]);
        w.op(14, &[0, 1]);
        let mut ep = vec![0, main];
        ep.extend(str_to_spirv(ENTRY_POINT));
        ep.extend_from_slice(&[in_pos, in_col, out_pos, out_col, push]);
        w.op(15, &ep);
        w.op(71, &[in_pos, 30, 0]);
        w.op(71, &[in_col, 30, 1]);
        w.op(71, &[out_pos, 11, 0]);
        w.op(71, &[out_col, 30, 0]);
        w.op(71, &[block, 2]);
        w.op(72, &[block, 0, 35, 0]);
        let void = w.id();
        let fn_ty = w.id();
        let uint = w.id();
        let float = w.id();
        let vec2 = w.id();
        let vec4 = w.id();
        let ptr_in_v2 = w.id();
        let ptr_in_v4 = w.id();
        let ptr_out_v4 = w.id();
        let ptr_push_blk = w.id();
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[vec2, float, 2]);
        w.op(23, &[vec4, float, 4]);
        w.op(30, &[block, uint]);
        w.op(32, &[ptr_in_v2, 1, vec2]);
        w.op(32, &[ptr_in_v4, 1, vec4]);
        w.op(32, &[ptr_out_v4, 3, vec4]);
        w.op(32, &[ptr_push_blk, 9, block]);
        let (f0, f1) = (w.id(), w.id());
        w.op(43, &[float, f0, 0.0f32.to_bits()]);
        w.op(43, &[float, f1, 1.0f32.to_bits()]);
        w.op(59, &[ptr_in_v2, in_pos, 1]);
        w.op(59, &[ptr_in_v4, in_col, 1]);
        w.op(59, &[ptr_out_v4, out_pos, 3]);
        w.op(59, &[ptr_out_v4, out_col, 3]);
        w.op(59, &[ptr_push_blk, push, 9]);
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        let p = w.value(61, vec2, &[in_pos]);
        let px = w.value(81, float, &[p, 0]);
        let py = w.value(81, float, &[p, 1]);
        let pos4 = w.value(80, vec4, &[px, py, f0, f1]);
        w.op(62, &[out_pos, pos4]);
        let col = w.value(61, vec4, &[in_col]);
        w.op(62, &[out_col, col]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    // Fragment shader writing to location 1 (for sparse slot [None, Some(rt1)])
    let build_sparse_fs = || -> Vec<u32> {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (main, in_col, out_c1, push, block) = (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]);
        w.op(14, &[0, 1]);
        let mut ep = vec![4, main];
        ep.extend(str_to_spirv(ENTRY_POINT));
        ep.extend_from_slice(&[in_col, out_c1, push]);
        w.op(15, &ep);
        w.op(16, &[main, 7]);
        w.op(71, &[in_col, 30, 0]);
        w.op(71, &[out_c1, 30, 1]); // Location = 1!
        w.op(71, &[block, 2]);
        w.op(72, &[block, 0, 35, 0]);
        let void = w.id();
        let fn_ty = w.id();
        let uint = w.id();
        let float = w.id();
        let vec4 = w.id();
        let ptr_in_v4 = w.id();
        let ptr_out_v4 = w.id();
        let ptr_push_blk = w.id();
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[vec4, float, 4]);
        w.op(30, &[block, uint]);
        w.op(32, &[ptr_in_v4, 1, vec4]);
        w.op(32, &[ptr_out_v4, 3, vec4]);
        w.op(32, &[ptr_push_blk, 9, block]);
        w.op(59, &[ptr_in_v4, in_col, 1]);
        w.op(59, &[ptr_out_v4, out_c1, 3]);
        w.op(59, &[ptr_push_blk, push, 9]);
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        let c = w.value(61, vec4, &[in_col]);
        w.op(62, &[out_c1, c]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    let rt = vk
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = vk
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();
    let vb_pos = vk
        .create_buffer(&BufferDesc::new(64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload))
        .unwrap();
    let vb_inst = vk
        .create_buffer(&BufferDesc::new(64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload))
        .unwrap();
    let readback = vk
        .create_buffer(
            &BufferDesc::new(1024, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();

    // Upload fullscreen triangle vertices and 2 instance colors (instance 0 = red, instance 1 = [1, 1, 1, 1])
    let tri: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let mut win = vk.map_buffer(vb_pos, 0, 24).unwrap();
    win.write(
        0,
        &tri.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    vk.unmap_buffer(win);
    let inst_cols: [f32; 8] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut win = vk.map_buffer(vb_inst, 0, 32).unwrap();
    win.write(
        0,
        &inst_cols
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    vk.unmap_buffer(win);

    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let vs = build_inst_vs();
    let fs = build_sparse_fs();
    let vertices = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 1, 0, VertexFormat::Float32x4),
    ];
    let bindings = [VertexBindingDesc::vertex(0), VertexBindingDesc::instance(1)];
    let blend = BlendState {
        src: BlendFactor::ConstantColor,
        dst: BlendFactor::Zero,
        ..BlendState::alpha()
    };
    let slots = [
        None,
        Some(RenderTargetState {
            blend,
            ..RenderTargetState::new(Format::R8G8B8A8Unorm)
        }),
    ];
    let clamp = if vk.features().depth_bias_clamp {
        0.05
    } else {
        0.0
    };
    let pipe_desc = GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs), ENTRY_POINT),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs), ENTRY_POINT),
        vertices: &vertices,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })
    .with_depth_bias(DepthBias::new(1.0, clamp, 0.5))
    .with_vertex_bindings(&bindings)
    .with_render_target_slots(&slots);
    let pipe = vk.create_graphics_pipeline_ex(&pipe_desc).unwrap();

    let list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    vk.begin_command_list(list).unwrap();
    vk.barriers(
        list,
        &[Barrier::texture(
            rt,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    let pass_slots = [
        None,
        Some(ColorAttachment::clear(rt_view, [0.0, 0.0, 0.0, 1.0])),
    ];
    vk.begin_render_pass_ex(list, &RenderPassDescEx::new(&pass_slots))
        .unwrap();
    vk.set_viewports(list, &[Viewport::new(0.0, 0.0, 2.0, 2.0)])
        .unwrap();
    vk.set_scissors(list, &[ScissorRect::new(0, 0, 2, 2)])
        .unwrap();
    vk.set_blend_factor(list, [0.0, 0.5, 1.0, 1.0]).unwrap();
    vk.set_vertex_buffers(
        list,
        0,
        &[
            VertexBufferView {
                buffer: vb_pos,
                offset: 0,
                size: 24,
                stride: 8,
            },
            VertexBufferView {
                buffer: vb_inst,
                offset: 0,
                size: 32,
                stride: 16,
            },
        ],
    )
    .unwrap();
    vk.bind_graphics_pipeline(list, pipe).unwrap();
    // Draw 2 instances: instance 1 outputs [1,1,1,1] * ConstantColor([0, 0.5, 1, 1]) -> [0, 128, 255, 255]!
    vk.draw(
        list,
        DrawArgs {
            vertex_count: 3,
            instance_count: 2,
            first_vertex: 0,
            first_instance: 0,
        },
    )
    .unwrap();
    vk.end_render_pass(list).unwrap();
    vk.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 0,
            texture: TextureSubresource::whole(rt, TextureAspect::Color),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    vk.end_command_list(list).unwrap();

    let fence = vk.create_fence(0).unwrap();
    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut rgba = [0u8; 4];
    let mut win = vk.map_buffer(readback, 0, 4).unwrap();
    win.read(0, &mut rgba).unwrap();
    vk.unmap_buffer(win);
    assert_eq!(rgba[0], 0);
    assert!((126..=130).contains(&rgba[1]), "got {:?}", rgba);
    assert_eq!(rgba[2], 255);

    // Pipeline creation feedback: counters are consistent, and the cache is
    // dirty after compiling into an empty cache until it has been fetched.
    let compiled = vk.pipeline_metrics();
    assert!(compiled.physical_graphics_ok >= 1);
    assert_eq!(compiled.physical_mesh_ok, 0);
    let expect_dirty = assert_feedback_consistent(&compiled);
    assert_eq!(vk.pipeline_cache_dirty(), expect_dirty);
    assert!(
        vk.pipeline_cache_dirty(),
        "a fresh compile into an empty cache must dirty it"
    );

    // Verify pipeline_cache_data roundtrip & corrupt bytes fallback!
    let cache_bytes = vk.pipeline_cache_data().unwrap();
    assert!(!cache_bytes.is_empty());
    assert!(
        !vk.pipeline_cache_dirty(),
        "a completed fetch must leave the cache clean"
    );

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_graphics_pipeline(pipe);
    vk.destroy_root_signature(sig);
    vk.destroy_buffer(readback);
    vk.destroy_buffer(vb_inst);
    vk.destroy_buffer(vb_pos);
    vk.destroy_texture_view(rt_view);
    vk.destroy_texture(rt);
    drop(vk);

    // Seed second host with serialized cache bytes and rebuild same pipeline
    let vk2 = VkHost::with_pipeline_cache(
        Context::new(true, Some(device), None).unwrap(),
        &cache_bytes,
    )
    .unwrap();
    let accepted_status = vk2.pipeline_cache_init_status();
    assert!(
        accepted_status.was_accepted(),
        "expected Accepted, got {accepted_status:?}"
    );
    assert!(!accepted_status.was_replaced_with_empty());
    assert_eq!(accepted_status.supplied_bytes(), cache_bytes.len());
    let accepted_post_init = accepted_status
        .post_init_bytes()
        .expect("post-init pipeline cache size probe should succeed");
    let empty_baseline = accepted_status
        .empty_baseline_bytes()
        .expect("empty pipeline cache baseline probe should succeed");
    assert!(
        accepted_post_init >= 32,
        "expected >= 32-byte pipeline cache header, got {accepted_post_init}"
    );
    assert!(
        empty_baseline >= 32,
        "expected >= 32-byte empty pipeline cache baseline, got {empty_baseline}"
    );
    assert_eq!(
        accepted_status.driver_retained_data(),
        Some(accepted_post_init > empty_baseline)
    );
    assert_eq!(
        accepted_status.is_warm_accepted(),
        accepted_post_init > empty_baseline
    );
    let sig2 = vk2
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let pipe2 = vk2
        .create_graphics_pipeline_ex(&GraphicsPipelineDescEx {
            base: GraphicsPipelineDesc {
                root_signature: sig2,
                ..pipe_desc.base
            },
            ..pipe_desc
        })
        .unwrap();
    // A freshly seeded host starts clean; the rebuilt pipeline is a cache hit
    // where the driver reports feedback, and unknown feedback fails safe to dirty.
    let rebuilt = vk2.pipeline_metrics();
    let expect_dirty = assert_feedback_consistent(&rebuilt);
    assert_eq!(vk2.pipeline_cache_dirty(), expect_dirty);
    if rebuilt.feedback_valid_graphics > 0 {
        assert_eq!(
            rebuilt.feedback_valid_graphics,
            rebuilt.feedback_cache_hit_graphics + rebuilt.feedback_cache_miss_graphics
        );
    }
    vk2.destroy_graphics_pipeline(pipe2);
    vk2.destroy_root_signature(sig2);
    drop(vk2);

    // Corrupt/stale cache bytes fall back cleanly with exact reject reasons and no VVL errors.
    let vk3 = VkHost::with_pipeline_cache(
        Context::new(true, Some(device), None).unwrap(),
        &[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02],
    )
    .unwrap();
    let short_status = vk3.pipeline_cache_init_status();
    assert!(matches!(
        short_status,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes: 6,
            reason: PipelineCacheRejectReason::TooShort,
            post_init_bytes: Some(n),
        } if n >= 32
    ));
    assert!(short_status.was_replaced_with_empty());
    assert!(!short_status.was_accepted());
    assert_eq!(short_status.driver_retained_data(), None);
    drop(vk3);

    let mut bad_header = vec![0u8; 64];
    bad_header[0..4].copy_from_slice(&32u32.to_le_bytes());
    bad_header[4..8].copy_from_slice(&99u32.to_le_bytes());
    let vk4 =
        VkHost::with_pipeline_cache(Context::new(true, Some(device), None).unwrap(), &bad_header)
            .unwrap();
    let bad_ver_status = vk4.pipeline_cache_init_status();
    assert!(matches!(
        bad_ver_status,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes: 64,
            reason: PipelineCacheRejectReason::InvalidHeaderVersion,
            post_init_bytes: Some(n),
        } if n >= 32
    ));
    drop(vk4);

    let mut bad_vendor = cache_bytes.clone();
    bad_vendor[8] ^= 0xFF;
    let vk5 =
        VkHost::with_pipeline_cache(Context::new(true, Some(device), None).unwrap(), &bad_vendor)
            .unwrap();
    let bad_vendor_status = vk5.pipeline_cache_init_status();
    assert!(matches!(
        bad_vendor_status,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes,
            reason: PipelineCacheRejectReason::VendorMismatch,
            post_init_bytes: Some(n),
        } if supplied_bytes == cache_bytes.len() && n >= 32
    ));
    drop(vk5);

    let mut bad_uuid = cache_bytes.clone();
    bad_uuid[16] ^= 0xFF;
    let vk6 =
        VkHost::with_pipeline_cache(Context::new(true, Some(device), None).unwrap(), &bad_uuid)
            .unwrap();
    let bad_uuid_status = vk6.pipeline_cache_init_status();
    assert!(matches!(
        bad_uuid_status,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes,
            reason: PipelineCacheRejectReason::UuidMismatch,
            post_init_bytes: Some(n),
        } if supplied_bytes == cache_bytes.len() && n >= 32
    ));
    drop(vk6);

    println!(
        "pipeline_cache_init_status: exported={} B | accepted={accepted_status:?} | short={short_status:?} | bad_ver={bad_ver_status:?} | bad_vendor={bad_vendor_status:?} | bad_uuid={bad_uuid_status:?}",
        cache_bytes.len()
    );
    assert_validation_clean(before);
}

#[test]
fn vkhost_dispatch_indirect_ex_multi_and_gpu_count_on_gpu() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferRange, CommandListKind, IndirectArgs, RootConstants,
        RootDescriptor, SubmitDesc,
    };
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let vk = vkhost(device);

    // Compute shader (LocalSize 1 1 1): push { uvec4 out_desc; u32 tag; }
    // Writes tag to out_desc.xy + (WorkgroupId.x * 4) using pure 32-bit math (no Int64)
    let build_write_wg_cs = || -> Vec<u32> {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (main, wg_var, push_var, push_blk, elem_blk) = (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]); // Shader
        w.op(17, &[5347]); // PhysicalStorageBufferAddresses
        w.op(14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
        let mut ep = vec![5, main];
        ep.extend(str_to_spirv(ENTRY_POINT));
        ep.extend_from_slice(&[wg_var, push_var]);
        w.op(15, &ep);
        w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
        w.op(71, &[wg_var, 11, 26]); // WorkgroupId
        w.op(71, &[push_blk, 2]);
        w.op(72, &[push_blk, 0, 35, 0]); // uvec4 out_desc
        w.op(72, &[push_blk, 1, 35, 16]); // u32 tag
        w.op(71, &[elem_blk, 2]);
        w.op(72, &[elem_blk, 0, 35, 0]);
        let void = w.id();
        let fn_ty = w.id();
        let uint = w.id();
        let uvec2 = w.id();
        let uvec3 = w.id();
        let uvec4 = w.id();
        let res_pair = w.id();
        let ptr_in_uvec3 = w.id();
        let ptr_in_u32 = w.id();
        let ptr_push_blk = w.id();
        let ptr_push_uv4 = w.id();
        let ptr_push_u32 = w.id();
        let ptr_psb_elem = w.id();
        let ptr_psb_u32 = w.id();
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(23, &[uvec2, uint, 2]);
        w.op(23, &[uvec3, uint, 3]);
        w.op(23, &[uvec4, uint, 4]);
        w.op(30, &[res_pair, uint, uint]);
        w.op(30, &[push_blk, uvec4, uint]);
        w.op(30, &[elem_blk, uint]);
        w.op(32, &[ptr_in_uvec3, 1, uvec3]);
        w.op(32, &[ptr_in_u32, 1, uint]);
        w.op(32, &[ptr_push_blk, 9, push_blk]);
        w.op(32, &[ptr_push_uv4, 9, uvec4]);
        w.op(32, &[ptr_push_u32, 9, uint]);
        w.op(32, &[ptr_psb_elem, 5349, elem_blk]);
        w.op(32, &[ptr_psb_u32, 5349, uint]);
        let (c0, c1, c4) = (w.id(), w.id(), w.id());
        w.op(43, &[uint, c0, 0]);
        w.op(43, &[uint, c1, 1]);
        w.op(43, &[uint, c4, 4]);
        w.op(59, &[ptr_in_uvec3, wg_var, 1]);
        w.op(59, &[ptr_push_blk, push_var, 9]);
        let label = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[label]);
        let pw = w.value(65, ptr_in_u32, &[wg_var, c0]);
        let wg_x = w.value(61, uint, &[pw]);
        let pa = w.value(65, ptr_push_uv4, &[push_var, c0]);
        let desc = w.value(61, uvec4, &[pa]);
        let pt = w.value(65, ptr_push_u32, &[push_var, c1]);
        let tag = w.value(61, uint, &[pt]);
        let mul = w.value(151, res_pair, &[wg_x, c4]);
        let m_lo = w.value(81, uint, &[mul, 0]);
        let m_hi = w.value(81, uint, &[mul, 1]);
        let b_lo = w.value(81, uint, &[desc, 0]);
        let b_hi = w.value(81, uint, &[desc, 1]);
        let add = w.value(149, res_pair, &[b_lo, m_lo]);
        let a_lo = w.value(81, uint, &[add, 0]);
        let carry = w.value(81, uint, &[add, 1]);
        let hi1 = w.value(128, uint, &[b_hi, m_hi]);
        let a_hi = w.value(128, uint, &[hi1, carry]);
        let addr_uv2 = w.value(80, uvec2, &[a_lo, a_hi]);
        let p_elem = w.value(124, ptr_psb_elem, &[addr_uv2]);
        let p_u32 = w.value(65, ptr_psb_u32, &[p_elem, c0]);
        w.op(62, &[p_u32, tag, 2, 4]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    let params = [
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
    ];
    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&params))
        .unwrap();
    let cs = build_write_wg_cs();
    let pipe = vk
        .create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&cs), ENTRY_POINT),
        ))
        .unwrap();

    let indirect_usage = BufferUsage {
        indirect: true,
        copy_dest: true,
        ..BufferUsage::NONE
    };
    let args_buf = vk
        .create_buffer(&BufferDesc::new(128, indirect_usage))
        .unwrap();
    let count_buf = vk
        .create_buffer(&BufferDesc::new(16, indirect_usage))
        .unwrap();
    let out_buf = vk
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let stage = vk
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let readback = vk
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();

    // Records at stride 16: slot0=(1,1,1), slot1=(2,1,1), slot2=(3,1,1), slot3=(4,1,1); count=2.
    let mut stage_bytes = vec![0u8; 256];
    for i in 0..4u32 {
        let base = (i * 16) as usize;
        stage_bytes[base..base + 4].copy_from_slice(&(i + 1).to_le_bytes());
        stage_bytes[base + 4..base + 8].copy_from_slice(&1u32.to_le_bytes());
        stage_bytes[base + 8..base + 12].copy_from_slice(&1u32.to_le_bytes());
    }
    stage_bytes[64..68].copy_from_slice(&2u32.to_le_bytes());
    // out_zero bytes [128..192] remain 0
    let mut win = vk.map_buffer(stage, 0, 256).unwrap();
    win.write(0, &stage_bytes).unwrap();
    vk.unmap_buffer(win);

    let list = vk.create_command_list(CommandListKind::Compute).unwrap();
    vk.begin_command_list(list).unwrap();
    vk.barriers(
        list,
        &[
            Barrier::buffer(stage, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(args_buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(count_buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(out_buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(stage, 0, 64), args_buf, 0),
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(stage, 64, 4), count_buf, 0),
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(stage, 128, 32), out_buf, 0),
    )
    .unwrap();
    vk.barriers(
        list,
        &[
            Barrier::buffer(
                args_buf,
                ResourceState::CopyDest,
                ResourceState::IndirectArgument,
            ),
            Barrier::buffer(
                count_buf,
                ResourceState::CopyDest,
                ResourceState::IndirectArgument,
            ),
            Barrier::buffer(
                out_buf,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            ),
        ],
    )
    .unwrap();

    vk.bind_compute_pipeline(list, pipe).unwrap();
    let out_addr = vk.buffer_address(out_buf).unwrap();
    vk.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: out_addr,
            size: 32,
        },
    )
    .unwrap();
    vk.set_root_constants(list, RootConstants::new(1, &[0xCAFE_1234]))
        .unwrap();

    // Test 1: GPU-counted (max_count = 4, *count_addr = 2) -> only wg.x 0 and 1 run -> slots 0, 1 written; slots 2, 3 untouched (0)
    vk.dispatch_indirect_ex(
        list,
        IndirectArgs {
            count_address: Some(vk.buffer_address(count_buf).unwrap()),
            ..IndirectArgs::dispatches(vk.buffer_address(args_buf).unwrap(), 4, 16)
        },
    )
    .unwrap();
    // Test 2: uncounted multi-dispatch (count = 4) reusing the EXACT same `args_buf` ->
    // proves the preceding GPU-counted clamp did not mutate caller's argument buffer in place!
    vk.barriers(
        list,
        &[Barrier::buffer(
            out_buf,
            ResourceState::UnorderedAccess,
            ResourceState::UnorderedAccess,
        )],
    )
    .unwrap();
    vk.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: out_addr + 16,
            size: 16,
        },
    )
    .unwrap();
    vk.set_root_constants(list, RootConstants::new(1, &[0xBEEF_5678]))
        .unwrap();
    vk.dispatch_indirect_ex(
        list,
        IndirectArgs::dispatches(vk.buffer_address(args_buf).unwrap(), 4, 16),
    )
    .unwrap();

    vk.barriers(
        list,
        &[Barrier::buffer(
            out_buf,
            ResourceState::UnorderedAccess,
            ResourceState::CopySource,
        )],
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, 32), readback, 0),
    )
    .unwrap();
    vk.end_command_list(list).unwrap();

    let fence = vk.create_fence(0).unwrap();
    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut out = [0u8; 32];
    let mut win = vk.map_buffer(readback, 0, 32).unwrap();
    win.read(0, &mut out).unwrap();
    vk.unmap_buffer(win);
    let words: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        words[..4],
        [0xCAFE_1234, 0xCAFE_1234, 0, 0],
        "GPU-counted clamp mismatch: {words:?}"
    );
    assert_eq!(
        words[4..8],
        [0xBEEF_5678, 0xBEEF_5678, 0xBEEF_5678, 0xBEEF_5678],
        "multi-dispatch reusing caller args_buf mismatch: {words:?}"
    );

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_compute_pipeline(pipe);
    vk.destroy_root_signature(sig);
    vk.destroy_buffer(readback);
    vk.destroy_buffer(stage);
    vk.destroy_buffer(out_buf);
    vk.destroy_buffer(count_buf);
    vk.destroy_buffer(args_buf);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn placed_resources_and_aliased_heaps_on_vkhost() {
    use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
    };
    use gantry_host_api::{GpuError, MemoryHeapDesc};

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let vk = vkhost(device);
    assert!(vk.features().placed_resources);

    let buf_desc = BufferDesc::new(256, BufferUsage::STAGING);
    let tex_desc =
        TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET);
    let buf_req = vk.buffer_memory_requirements(&buf_desc).unwrap();
    let tex_req = vk.texture_memory_requirements(&tex_desc).unwrap();
    assert!(buf_req.size >= 256);
    assert!(buf_req.alignment.is_power_of_two());
    assert!(tex_req.size > 0);
    assert!(tex_req.alignment.is_power_of_two());

    assert!(matches!(
        vk.create_heap(&MemoryHeapDesc::new(0, MemoryClass::Device)),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        vk.create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Device).with_alignment(0)),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        vk.create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Device).with_alignment(3)),
        Err(GpuError::InvalidArgument(_))
    ));

    let dev_size = buf_req.size.max(tex_req.size).max(64 * 1024);
    let dev_align = buf_req.alignment.max(tex_req.alignment);
    let dev_heap = vk
        .create_heap(
            &gantry_host_api::MemoryHeapDesc::new(dev_size, MemoryClass::Device)
                .with_alignment(dev_align),
        )
        .unwrap();
    let upload_heap = vk
        .create_heap(&gantry_host_api::MemoryHeapDesc::new(
            64 * 1024,
            MemoryClass::Upload,
        ))
        .unwrap();
    let readback_heap = vk
        .create_heap(&gantry_host_api::MemoryHeapDesc::new(
            64 * 1024,
            MemoryClass::Readback,
        ))
        .unwrap();

    // Validation checks.
    assert!(matches!(
        vk.create_placed_buffer(dev_heap, 0, &buf_desc.in_memory(MemoryClass::Upload)),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        vk.create_placed_buffer(dev_heap, dev_size, &buf_desc),
        Err(GpuError::OutOfRange)
    ));
    if buf_req.alignment > 1 {
        assert!(matches!(
            vk.create_placed_buffer(dev_heap, 1, &buf_desc),
            Err(GpuError::InvalidArgument(_))
        ));
    }

    let placed_upload = vk
        .create_placed_buffer(upload_heap, 0, &buf_desc.in_memory(MemoryClass::Upload))
        .unwrap();
    let upload_off = buf_req.size.next_multiple_of(buf_req.alignment);
    let placed_upload_off = vk
        .create_placed_buffer(
            upload_heap,
            upload_off,
            &buf_desc.in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let placed_readback = vk
        .create_placed_buffer(readback_heap, 0, &buf_desc.in_memory(MemoryClass::Readback))
        .unwrap();
    let placed_dev_buf = vk.create_placed_buffer(dev_heap, 0, &buf_desc).unwrap();
    let placed_dev_tex = vk.create_placed_texture(dev_heap, 0, &tex_desc).unwrap();
    assert!(vk.buffer_address(placed_dev_buf).unwrap() != 0);

    // Destroy heaps before resources to verify Arc<HeapBacking> keeps VkDeviceMemory alive.
    vk.destroy_heap(dev_heap);
    vk.destroy_heap(upload_heap);
    vk.destroy_heap(readback_heap);
    assert_eq!(
        vk.create_placed_buffer(dev_heap, 0, &buf_desc),
        Err(GpuError::InvalidHandle)
    );

    let pattern: Vec<u8> = (0..256).map(|i| (i as u8).wrapping_mul(3)).collect();
    {
        let mut map = vk.map_buffer(placed_upload, 0, 256).unwrap();
        map.write(0, &pattern).unwrap();
        vk.unmap_buffer(map);
    }
    let off_pattern: Vec<u8> = (0..128)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(1))
        .collect();
    {
        let mut map = vk.map_buffer(placed_upload_off, 64, 128).unwrap();
        map.write(0, &off_pattern).unwrap();
        vk.unmap_buffer(map);
    }

    let list = vk.create_command_list(CommandListKind::Compute).unwrap();
    vk.begin_command_list(list).unwrap();
    vk.barriers(
        list,
        &[
            Barrier::buffer(
                placed_upload,
                ResourceState::Common,
                ResourceState::CopySource,
            ),
            Barrier::buffer(
                placed_upload_off,
                ResourceState::Common,
                ResourceState::CopySource,
            ),
            Barrier::buffer(
                placed_dev_buf,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
        ],
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(placed_upload, 0, 128), placed_dev_buf, 0),
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(placed_upload_off, 64, 128),
            placed_dev_buf,
            128,
        ),
    )
    .unwrap();
    vk.barriers(
        list,
        &[
            Barrier::buffer(
                placed_dev_buf,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
            Barrier::buffer(
                placed_readback,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
        ],
    )
    .unwrap();
    vk.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(placed_dev_buf, 0, 256), placed_readback, 0),
    )
    .unwrap();
    vk.end_command_list(list).unwrap();

    let fence = vk.create_fence(0).unwrap();
    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut readback = vec![0u8; 256];
    {
        let mut map = vk.map_buffer(placed_readback, 0, 256).unwrap();
        map.read(0, &mut readback).unwrap();
        vk.unmap_buffer(map);
    }
    assert_eq!(&readback[..128], &pattern[..128]);
    assert_eq!(&readback[128..256], &off_pattern[..]);

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_texture(placed_dev_tex);
    vk.destroy_buffer(placed_dev_buf);
    vk.destroy_buffer(placed_readback);
    vk.destroy_buffer(placed_upload_off);
    vk.destroy_buffer(placed_upload);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn placed_depth_texture_and_aliased_buffers_on_vkhost() {
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, CommandListKind, Extent3, SubmitDesc, TextureSubresource,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::MemoryHeapDesc;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let vk = vkhost(device);
    assert!(vk.features().placed_resources);

    let depth_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::D32Float,
        TextureUsage {
            depth_stencil: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    );
    let depth_req = vk.texture_memory_requirements(&depth_desc).unwrap();
    assert!(depth_req.size > 0);
    assert!(depth_req.alignment.is_power_of_two());

    let heap = vk
        .create_heap(
            &MemoryHeapDesc::new(depth_req.size.max(64 * 1024), MemoryClass::Device)
                .with_alignment(depth_req.alignment),
        )
        .unwrap();
    let placed_depth = vk.create_placed_texture(heap, 0, &depth_desc).unwrap();
    let depth_view = vk
        .create_texture_view(&TextureViewDesc::level_zero(placed_depth, Format::D32Float))
        .unwrap();

    // Two placed buffers aliased at the same offset on a separate upload heap:
    // destroying one must leave the surviving alias live.
    let alias_heap = vk
        .create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Upload))
        .unwrap();
    let alias_a = vk
        .create_placed_buffer(
            alias_heap,
            0,
            &BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let alias_b = vk
        .create_placed_buffer(
            alias_heap,
            0,
            &BufferDesc::new(512, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let addr_a = vk.buffer_address(alias_a).unwrap();
    let addr_b = vk.buffer_address(alias_b).unwrap();
    assert_eq!(addr_a, addr_b);
    vk.destroy_buffer(alias_a);
    assert_eq!(vk.buffer_address(alias_b).unwrap(), addr_b);

    let readback = vk
        .create_buffer(
            &BufferDesc::new(1024, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    vk.begin_command_list(list).unwrap();
    vk.barriers(
        list,
        &[Barrier::texture(
            placed_depth,
            SubresourceRange::single(TextureAspect::Depth),
            ResourceState::Common,
            ResourceState::DepthStencilWrite,
        )],
    )
    .unwrap();
    vk.clear_depth_stencil(list, depth_view, 0.25, 0).unwrap();
    vk.barriers(
        list,
        &[
            Barrier::texture(
                placed_depth,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::DepthStencilWrite,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 0,
            texture: TextureSubresource::whole(placed_depth, TextureAspect::Depth),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();
    vk.end_command_list(list).unwrap();

    let fence = vk.create_fence(0).unwrap();
    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut bytes = vec![0u8; 4 * 256];
    {
        let mut map = vk.map_buffer(readback, 0, bytes.len() as u64).unwrap();
        map.read(0, &mut bytes).unwrap();
        vk.unmap_buffer(map);
    }
    let expected = 0.25f32.to_le_bytes();
    for row in 0..4 {
        for col in 0..4 {
            let off = row * 256 + col * 4;
            assert_eq!(
                &bytes[off..off + 4],
                &expected,
                "placed depth pixel ({col}, {row}) mismatch"
            );
        }
    }

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_buffer(readback);
    vk.destroy_buffer(alias_b);
    vk.destroy_heap(alias_heap);
    vk.destroy_texture_view(depth_view);
    vk.destroy_texture(placed_depth);
    vk.destroy_heap(heap);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn transfer_clears_and_resolve_on_vkhost() {
    use gantry_host_api::command::{
        Barrier, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment, CommandListKind,
        Extent3, Offset3, RenderPassDesc, SubmitDesc, TextureResolve, TextureSubresource,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let vk = vkhost(device);
    assert!(vk.features().transfer_clears_and_resolve);

    let copy_rw = BufferUsage {
        copy_source: true,
        copy_dest: true,
        ..BufferUsage::NONE
    };
    let tex_usage = TextureUsage {
        copy_source: true,
        copy_dest: true,
        render_target: true,
        ..TextureUsage::NONE
    };

    // 1. fill_buffer: subrange [16, 48) of a 64-byte buffer with 0xDEAD_BEEF,
    //    preserving sentinel bytes outside [16, 48), plus Copy-list fill.
    let fill_buf = vk.create_buffer(&BufferDesc::new(64, copy_rw)).unwrap();
    let copy_fill_buf = vk.create_buffer(&BufferDesc::new(16, copy_rw)).unwrap();
    let read_64 = vk
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let read_16 = vk
        .create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();

    // 2. clear_color_texture (float): 2-mip, 2-layer RGBA8Unorm.
    let mip_tex = vk
        .create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, tex_usage)
                .with_mips(2)
                .with_layers(2),
        )
        .unwrap();
    // 4x4 (64 bytes) + 2x2 (16 bytes) readback.
    let read_mip0 = vk
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let read_mip1 = vk
        .create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();

    // 3. clear_color_texture (exact Uint & Int above 2^24).
    let uint_tex = vk
        .create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Uint, tex_usage))
        .unwrap();
    let sint_tex = vk
        .create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Sint, tex_usage))
        .unwrap();
    let read_uint = vk
        .create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let read_sint = vk
        .create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();

    // 4. clear_color_texture + resolve_texture (4x MSAA -> 1x RGBA8Unorm).
    let msaa_tex = vk
        .create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, tex_usage)
        })
        .unwrap();
    let resolved_tex = vk
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            tex_usage,
        ))
        .unwrap();
    let read_resolved = vk
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();

    let gfx = vk.create_command_list(CommandListKind::Graphics).unwrap();
    let cmp = vk.create_command_list(CommandListKind::Compute).unwrap();
    let cpy = vk.create_command_list(CommandListKind::Copy).unwrap();
    let fence = vk.create_fence(0).unwrap();

    let full_color = SubresourceRange::single(TextureAspect::Color);
    let mip0_l0 = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    let mip1_l1 = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: 1,
        mip_count: 1,
        base_layer: 1,
        layer_count: 1,
    };

    vk.begin_command_list(gfx).unwrap();
    vk.begin_command_list(cmp).unwrap();
    vk.begin_command_list(cpy).unwrap();

    // Validation refusals (wrong kind & open render pass).
    assert_eq!(
        vk.clear_color_texture(
            cpy,
            mip_tex,
            full_color,
            ClearColor::Float([0.0, 0.0, 0.0, 1.0]),
        ),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    let dummy_resolve = TextureResolve::new(
        TextureSubresource::whole(msaa_tex, TextureAspect::Color),
        TextureSubresource::whole(resolved_tex, TextureAspect::Color),
        Extent3::texture_2d(4, 4),
    );
    assert_eq!(
        vk.resolve_texture(cpy, &dummy_resolve),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    assert_eq!(
        vk.resolve_texture(cmp, &dummy_resolve),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );

    // Copy list fill_buffer.
    vk.barriers(
        cpy,
        &[
            Barrier::buffer(
                copy_fill_buf,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::buffer(read_16, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .unwrap();
    vk.fill_buffer(cpy, &BufferFill::whole(copy_fill_buf, 16, 0xCAFE_BABE))
        .unwrap();
    vk.barriers(
        cpy,
        &[Barrier::buffer(
            copy_fill_buf,
            ResourceState::CopyDest,
            ResourceState::CopySource,
        )],
    )
    .unwrap();
    vk.copy_buffer(
        cpy,
        &gantry_host_api::command::BufferCopy::new(
            gantry_host_api::command::BufferRange::new(copy_fill_buf, 0, 16),
            read_16,
            0,
        ),
    )
    .unwrap();

    // Graphics list: fill_buffer, clear_color_texture (float/uint/int), resolve_texture.
    vk.barriers(
        gfx,
        &[
            Barrier::buffer(fill_buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(read_64, ResourceState::Common, ResourceState::CopyDest),
            Barrier::texture(
                mip_tex,
                SubresourceRange::whole(TextureAspect::Color, 2, 2),
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                uint_tex,
                full_color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                sint_tex,
                full_color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                msaa_tex,
                full_color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                resolved_tex,
                full_color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::buffer(read_mip0, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(read_mip1, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(read_uint, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(read_sint, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(
                read_resolved,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
        ],
    )
    .unwrap();

    // Fill whole buffer with sentinel 0x1122_3344, then overwrite [16, 48) with 0xDEAD_BEEF.
    vk.fill_buffer(gfx, &BufferFill::whole(fill_buf, 64, 0x1122_3344))
        .unwrap();
    vk.barriers(
        gfx,
        &[Barrier::buffer(
            fill_buf,
            ResourceState::CopyDest,
            ResourceState::CopyDest,
        )],
    )
    .unwrap();
    vk.fill_buffer(gfx, &BufferFill::new(fill_buf, 16, 32, 0xDEAD_BEEF))
        .unwrap();

    // Clear mip_tex completely to [0,0,0,0], then clear only mip 1 / layer 1.
    vk.clear_color_texture(
        gfx,
        mip_tex,
        SubresourceRange::whole(TextureAspect::Color, 2, 2),
        ClearColor::Float([0.0, 0.0, 0.0, 0.0]),
    )
    .unwrap();
    vk.barriers(
        gfx,
        &[Barrier::texture(
            mip_tex,
            mip1_l1,
            ResourceState::CopyDest,
            ResourceState::CopyDest,
        )],
    )
    .unwrap();
    vk.clear_color_texture(
        gfx,
        mip_tex,
        mip1_l1,
        ClearColor::Float([1.0, 0.5, 0.25, 1.0]),
    )
    .unwrap();

    // Exact Uint & Int clears above 2^24.
    const EXACT_UINT: u32 = 0x0100_0001; // 16_777_217 (unrepresentable in f32)
    const EXACT_INT: i32 = -0x0100_0001;
    vk.clear_color_texture(
        gfx,
        uint_tex,
        full_color,
        ClearColor::Uint([EXACT_UINT, 0, 0, 0]),
    )
    .unwrap();
    vk.clear_color_texture(
        gfx,
        sint_tex,
        full_color,
        ClearColor::Int([EXACT_INT, 0, 0, 0]),
    )
    .unwrap();

    // Clear 4x MSAA texture to solid green and resolve to single-sampled.
    vk.clear_color_texture(
        gfx,
        msaa_tex,
        full_color,
        ClearColor::Float([0.0, 1.0, 0.0, 1.0]),
    )
    .unwrap();
    vk.barriers(
        gfx,
        &[
            Barrier::buffer(fill_buf, ResourceState::CopyDest, ResourceState::CopySource),
            Barrier::texture(
                mip_tex,
                SubresourceRange::whole(TextureAspect::Color, 2, 2),
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                uint_tex,
                full_color,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                sint_tex,
                full_color,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                msaa_tex,
                full_color,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ),
        ],
    )
    .unwrap();

    vk.resolve_texture(gfx, &dummy_resolve).unwrap();
    vk.barriers(
        gfx,
        &[Barrier::texture(
            resolved_tex,
            full_color,
            ResourceState::CopyDest,
            ResourceState::CopySource,
        )],
    )
    .unwrap();

    // Copy all results to readback buffers.
    vk.copy_buffer(
        gfx,
        &gantry_host_api::command::BufferCopy::new(
            gantry_host_api::command::BufferRange::new(fill_buf, 0, 64),
            read_64,
            0,
        ),
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        gfx,
        &BufferTextureCopy {
            buffer: read_mip0,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 64,
            texture: TextureSubresource {
                texture: mip_tex,
                subresource: mip0_l0,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        gfx,
        &BufferTextureCopy {
            buffer: read_mip1,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 16,
            texture: TextureSubresource {
                texture: mip_tex,
                subresource: mip1_l1,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        gfx,
        &BufferTextureCopy {
            buffer: read_uint,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 16,
            texture: TextureSubresource::whole(uint_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        gfx,
        &BufferTextureCopy {
            buffer: read_sint,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 16,
            texture: TextureSubresource::whole(sint_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(2, 2),
        },
    )
    .unwrap();
    vk.copy_texture_to_buffer(
        gfx,
        &BufferTextureCopy {
            buffer: read_resolved,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 64,
            texture: TextureSubresource::whole(resolved_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        },
    )
    .unwrap();

    // Verify TRANSFER_IN_PASS refusal.
    let rt_view = vk
        .create_texture_view(&TextureViewDesc::level_zero(
            resolved_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    vk.barriers(
        gfx,
        &[Barrier::texture(
            resolved_tex,
            full_color,
            ResourceState::CopySource,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();
    vk.begin_render_pass(
        gfx,
        &RenderPassDesc::color(&[ColorAttachment::load(rt_view)]),
    )
    .unwrap();
    assert_eq!(
        vk.fill_buffer(gfx, &BufferFill::whole(fill_buf, 64, 0)),
        Err(GpuError::InvalidArgument("transfer inside a render pass"))
    );
    assert_eq!(
        vk.clear_color_texture(gfx, resolved_tex, full_color, ClearColor::Float([0.0; 4])),
        Err(GpuError::InvalidArgument("transfer inside a render pass"))
    );
    assert_eq!(
        vk.resolve_texture(gfx, &dummy_resolve),
        Err(GpuError::InvalidArgument("transfer inside a render pass"))
    );
    vk.end_render_pass(gfx).unwrap();

    vk.end_command_list(gfx).unwrap();
    vk.end_command_list(cmp).unwrap();
    vk.end_command_list(cpy).unwrap();
    vk.submit(&SubmitDesc::new(&[cpy, gfx]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let read_all = |buf, len| {
        let mut out = vec![0u8; len];
        let mut map = vk.map_buffer(buf, 0, len as u64).unwrap();
        map.read(0, &mut out).unwrap();
        vk.unmap_buffer(map);
        out
    };

    // Check Copy-list fill_buffer.
    let copy_bytes = read_all(read_16, 16);
    for chunk in copy_bytes.chunks_exact(4) {
        assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), 0xCAFE_BABE);
    }

    // Check subrange fill_buffer [16, 48) with untouched sentinels outside.
    let fill_bytes = read_all(read_64, 64);
    for (idx, chunk) in fill_bytes.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes(chunk.try_into().unwrap());
        let expected = if (4..12).contains(&idx) {
            0xDEAD_BEEF
        } else {
            0x1122_3344
        };
        assert_eq!(word, expected, "dword {idx}");
    }

    // Check mip0/layer0 untouched (0) and mip1/layer1 cleared ([255, 128, 64, 255] ±1).
    let m0 = read_all(read_mip0, 64);
    assert!(m0.iter().all(|&b| b == 0), "mip0/layer0 should stay 0");
    let m1 = read_all(read_mip1, 16);
    for px in m1.chunks_exact(4) {
        assert_eq!(px[0], 255);
        assert!(px[1].abs_diff(128) <= 1, "g={}", px[1]);
        assert!(px[2].abs_diff(64) <= 1, "b={}", px[2]);
        assert_eq!(px[3], 255);
    }

    // Check exact R32Uint and R32Sint clears above 2^24.
    let ub = read_all(read_uint, 16);
    for chunk in ub.chunks_exact(4) {
        assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), EXACT_UINT);
    }
    let sb = read_all(read_sint, 16);
    for chunk in sb.chunks_exact(4) {
        assert_eq!(i32::from_le_bytes(chunk.try_into().unwrap()), EXACT_INT);
    }

    // Check MSAA resolve output.
    let res = read_all(read_resolved, 64);
    for px in res.chunks_exact(4) {
        assert_eq!(px, &[0, 255, 0, 255]);
    }

    // 5. Destroyed-resource liveness check at submit time.
    let temp_buf = vk.create_buffer(&BufferDesc::new(16, copy_rw)).unwrap();
    let live_list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    vk.begin_command_list(live_list).unwrap();
    vk.barriers(
        live_list,
        &[Barrier::buffer(
            temp_buf,
            ResourceState::Common,
            ResourceState::CopyDest,
        )],
    )
    .unwrap();
    vk.fill_buffer(live_list, &BufferFill::whole(temp_buf, 16, 1))
        .unwrap();
    vk.end_command_list(live_list).unwrap();
    vk.destroy_buffer(temp_buf);
    assert_eq!(
        vk.submit(&SubmitDesc::new(&[live_list])),
        Err(GpuError::InvalidHandle)
    );

    vk.destroy_command_list(live_list);
    vk.destroy_texture_view(rt_view);
    vk.destroy_fence(fence);
    vk.destroy_command_list(cpy);
    vk.destroy_command_list(cmp);
    vk.destroy_command_list(gfx);
    vk.destroy_buffer(read_resolved);
    vk.destroy_texture(resolved_tex);
    vk.destroy_texture(msaa_tex);
    vk.destroy_buffer(read_sint);
    vk.destroy_buffer(read_uint);
    vk.destroy_texture(sint_tex);
    vk.destroy_texture(uint_tex);
    vk.destroy_buffer(read_mip1);
    vk.destroy_buffer(read_mip0);
    vk.destroy_texture(mip_tex);
    vk.destroy_buffer(read_16);
    vk.destroy_buffer(read_64);
    vk.destroy_buffer(copy_fill_buf);
    vk.destroy_buffer(fill_buf);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn shader_modules_are_not_kept_after_pipeline_creation() {
    let Some(index) = device() else {
        return;
    };
    let _guard = lock();
    let before = validation_errors();

    use gantry_host_api::pipeline::{
        ComputePipelineDesc, CullMode, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
        RenderTargetState, ShaderCode, ShaderDesc,
    };
    use gantry_host_api::resource::Format;

    // Minimal valid SPIR-V 1.5 compute module with two entry points ("main_a"
    // and "main_b") sharing a 1-dword PushConstant block matching the root signature.
    let compute_two_entries = {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (fn_a, fn_b, push, block) = (w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]); // OpCapability Shader
        w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
        let mut ep_a = vec![5, fn_a];
        ep_a.extend(str_to_spirv("main_a"));
        ep_a.push(push);
        w.op(15, &ep_a);
        let mut ep_b = vec![5, fn_b];
        ep_b.extend(str_to_spirv("main_b"));
        ep_b.push(push);
        w.op(15, &ep_b);
        w.op(16, &[fn_a, 17, 1, 1, 1]); // LocalSize 1 1 1
        w.op(16, &[fn_b, 17, 1, 1, 1]); // LocalSize 1 1 1
        w.op(71, &[block, 2]); // Block
        w.op(72, &[block, 0, 35, 0]); // MemberDecorate 0 Offset 0
        let (void, fn_ty, uint, ptr_push_blk) = (w.id(), w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(30, &[block, uint]);
        w.op(32, &[ptr_push_blk, 9, block]); // PushConstant
        w.op(59, &[ptr_push_blk, push, 9]);
        let (lbl_a, lbl_b) = (w.id(), w.id());
        w.op(54, &[void, fn_a, 0, fn_ty]);
        w.op(248, &[lbl_a]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.op(54, &[void, fn_b, 0, fn_ty]);
        w.op(248, &[lbl_b]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    // Minimal valid SPIR-V 1.5 vertex module writing BuiltIn Position = (0, 0, 0, 1).
    let minimal_vs = {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (main, pos, push, block) = (w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]); // Logical GLSL450
        let mut ep = vec![0, main];
        ep.extend(str_to_spirv("main"));
        ep.extend_from_slice(&[pos, push]);
        w.op(15, &ep);
        w.op(71, &[pos, 11, 0]); // BuiltIn Position
        w.op(71, &[block, 2]); // Block
        w.op(72, &[block, 0, 35, 0]); // Offset 0
        let (void, fn_ty, uint, float, vec4) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (ptr_out_v4, ptr_push_blk) = (w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[vec4, float, 4]);
        w.op(30, &[block, uint]);
        w.op(32, &[ptr_out_v4, 3, vec4]);
        w.op(32, &[ptr_push_blk, 9, block]);
        let (f0, f1, v) = (w.id(), w.id(), w.id());
        w.op(43, &[float, f0, 0.0f32.to_bits()]);
        w.op(43, &[float, f1, 1.0f32.to_bits()]);
        w.op(44, &[vec4, v, f0, f0, f0, f1]);
        w.op(59, &[ptr_out_v4, pos, 3]);
        w.op(59, &[ptr_push_blk, push, 9]);
        let lbl = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[lbl]);
        w.op(62, &[pos, v]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    // Minimal valid SPIR-V 1.5 fragment module writing Location 0 = (0, 0, 0, 1).
    let minimal_fs = {
        let mut w = Words {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next: 1,
        };
        let (main, out_c, push, block) = (w.id(), w.id(), w.id(), w.id());
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]); // Logical GLSL450
        let mut ep = vec![4, main];
        ep.extend(str_to_spirv("main"));
        ep.extend_from_slice(&[out_c, push]);
        w.op(15, &ep);
        w.op(16, &[main, 7]); // OriginUpperLeft
        w.op(71, &[out_c, 30, 0]); // Location 0
        w.op(71, &[block, 2]); // Block
        w.op(72, &[block, 0, 35, 0]); // Offset 0
        let (void, fn_ty, uint, float, vec4) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (ptr_out_v4, ptr_push_blk) = (w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[vec4, float, 4]);
        w.op(30, &[block, uint]);
        w.op(32, &[ptr_out_v4, 3, vec4]);
        w.op(32, &[ptr_push_blk, 9, block]);
        let (f0, f1, v) = (w.id(), w.id(), w.id());
        w.op(43, &[float, f0, 0.0f32.to_bits()]);
        w.op(43, &[float, f1, 1.0f32.to_bits()]);
        w.op(44, &[vec4, v, f0, f0, f0, f1]);
        w.op(59, &[ptr_out_v4, out_c, 3]);
        w.op(59, &[ptr_push_blk, push, 9]);
        let lbl = w.id();
        w.op(54, &[void, main, 0, fn_ty]);
        w.op(248, &[lbl]);
        w.op(62, &[out_c, v]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.words[3] = w.next;
        w.words
    };

    let vk = vkhost(index);
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&params))
        .unwrap();

    // Every creation makes its own module and destroys it before returning.
    let kept = |vk: &VkHost| {
        let stats = vk.memory_stats().expect("VkHost reports memory");
        (
            stats.cached_shader_modules,
            stats.cached_shader_module_spirv_bytes,
        )
    };
    let compute = |entry| {
        vk.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&compute_two_entries),
                entry,
            ),
        ))
        .unwrap()
    };

    // The same words again, and then another entry point of them, after the
    // first pipeline's module is gone.
    let mut computes = Vec::new();
    for (entry, total) in [("main_a", 1), ("main_a", 2), ("main_b", 3)] {
        computes.push(compute(entry));
        let metrics = vk.pipeline_metrics();
        assert_eq!(metrics.shader_modules_total, total);
        assert_eq!(metrics.shader_modules_compute, total);
        assert_eq!(kept(&vk), (0, 0));
    }

    // Creations on several threads at once share no module.
    computes.extend(std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4).map(|_| scope.spawn(|| compute("main_a"))).collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    }));
    assert_eq!(vk.pipeline_metrics().shader_modules_total, 7);
    assert_eq!(kept(&vk), (0, 0));

    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let g1 = vk
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&minimal_vs), "main"),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&minimal_fs),
                "main",
            ),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let metrics = vk.pipeline_metrics();
    assert_eq!(metrics.shader_modules_total, 9);
    assert_eq!(metrics.shader_modules_vertex, 1);
    assert_eq!(metrics.shader_modules_fragment, 1);
    assert_eq!(kept(&vk), (0, 0));

    // The same VS and FS words under another raster state.
    let g2 = vk
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&minimal_vs), "main"),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&minimal_fs),
                "main",
            ),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::disabled(),
            raster: RasterState {
                cull: CullMode::Back,
                ..RasterState::default()
            },
            sample_count: 1,
        })
        .unwrap();
    let metrics = vk.pipeline_metrics();
    assert_eq!(metrics.shader_modules_total, 11);
    assert_eq!(metrics.shader_modules_vertex, 2);
    assert_eq!(metrics.shader_modules_fragment, 2);
    assert_eq!(kept(&vk), (0, 0));

    vk.destroy_graphics_pipeline(g2);
    vk.destroy_graphics_pipeline(g1);
    for pipeline in computes {
        vk.destroy_compute_pipeline(pipeline);
    }
    vk.destroy_root_signature(sig);
    drop(vk);
    assert_validation_clean(before);
}

/// A compute pipeline over a signature of `dwords` root constants, with a
/// module that declares exactly that push block.
fn constants_pipeline(
    vk: &VkHost,
    dwords: u32,
) -> (
    gantry_host_api::handle::RootSignatureId,
    gantry_host_api::handle::ComputePipelineId,
) {
    use gantry_host_api::pipeline::{ComputePipelineDesc, ShaderCode, ShaderDesc};

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: dwords,
    }];
    let desc = RootSignatureDesc::new(&params);
    let fields = root_fields(&desc).unwrap();
    let words = root_fields_module(ShaderStage::Compute, &fields).unwrap();
    let signature = vk.create_root_signature(&desc).unwrap();
    let pipeline = vk
        .create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), ENTRY_POINT),
        ))
        .unwrap();
    (signature, pipeline)
}

#[test]
fn pipeline_layouts_are_shared_and_outlive_their_pipelines() {
    use gantry_host_api::command::{CommandListKind, DispatchArgs, RootConstants, SubmitDesc};
    use gantry_host_api::pipeline::{
        GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState, ShaderCode,
        ShaderDesc,
    };
    use gantry_host_api::resource::Format;

    let Some(index) = device() else {
        return;
    };
    let _guard = lock();
    let before = validation_errors();
    let vk = vkhost(index);
    assert_eq!(vk.pipeline_layout_count(), 0);

    // The first pipeline of a push range misses and creates the layout.
    let (sig_a, compute_a) = constants_pipeline(&vk, 1);
    let created = vk.pipeline_metrics().pipeline_layout_create_ns;
    assert!(created > 0, "a miss records its creation time");
    assert_eq!(vk.pipeline_layout_count(), 1);

    // Another compute pipeline and a graphics pipeline over the same push
    // range hit it: no new layout and no creation time.
    let (sig_b, compute_b) = constants_pipeline(&vk, 1);
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let gfx_sig_desc = RootSignatureDesc::new(&params);
    let gfx_fields = root_fields(&gfx_sig_desc).unwrap();
    let vertex = root_fields_module(ShaderStage::Vertex, &gfx_fields).unwrap();
    let fragment = root_fields_module(ShaderStage::Fragment, &gfx_fields).unwrap();
    let gfx_sig = vk.create_root_signature(&gfx_sig_desc).unwrap();
    let graphics = vk
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: gfx_sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vertex), ENTRY_POINT),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fragment),
                ENTRY_POINT,
            ),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    assert_eq!(vk.pipeline_metrics().pipeline_layout_create_ns, created);
    assert_eq!(vk.pipeline_layout_count(), 1);

    // A different push size is a different layout, and a miss.
    let (sig_c, compute_c) = constants_pipeline(&vk, 2);
    assert!(vk.pipeline_metrics().pipeline_layout_create_ns > created);
    assert_eq!(vk.pipeline_layout_count(), 2);
    let created = vk.pipeline_metrics().pipeline_layout_create_ns;

    // Two lists run pipelines that share one layout handle.
    let consts = [7u32];
    let wide = [1u32, 2];
    let mut lists = Vec::new();
    for (pipeline, data) in [
        (compute_a, &consts[..]),
        (compute_b, &consts[..]),
        (compute_c, &wide[..]),
    ] {
        let list = vk.create_command_list(CommandListKind::Compute).unwrap();
        vk.begin_command_list(list).unwrap();
        vk.bind_compute_pipeline(list, pipeline).unwrap();
        vk.set_root_constants(list, RootConstants::new(0, data))
            .unwrap();
        vk.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
        vk.end_command_list(list).unwrap();
        lists.push(list);
    }
    vk.submit(&SubmitDesc::new(&lists)).unwrap();
    vk.wait_idle().unwrap();
    for list in lists {
        vk.destroy_command_list(list);
    }

    // The layout is not the pipeline's: destroying every pipeline of it
    // leaves it for the next one, which is a hit again.
    vk.destroy_compute_pipeline(compute_a);
    vk.destroy_compute_pipeline(compute_b);
    vk.destroy_graphics_pipeline(graphics);
    vk.wait_idle().unwrap();
    let (sig_d, compute_d) = constants_pipeline(&vk, 1);
    assert_eq!(vk.pipeline_metrics().pipeline_layout_create_ns, created);
    assert_eq!(vk.pipeline_layout_count(), 2);

    vk.destroy_compute_pipeline(compute_d);
    vk.destroy_compute_pipeline(compute_c);
    for signature in [sig_d, sig_c, gfx_sig, sig_b, sig_a] {
        vk.destroy_root_signature(signature);
    }
    // The host drop destroys each shared layout once; the validation layer
    // reports a leaked or doubly destroyed one.
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn initial_texture_transitions_are_batched_into_one_submission() {
    use gantry_host_api::command::{Barrier, CommandListKind, SubmitDesc};
    use gantry_host_api::resource::{
        Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc,
        TextureUsage,
    };
    use gantry_host_api::MemoryHeapDesc;

    let Some(index) = device() else {
        return;
    };
    let _guard = lock();
    let before = validation_errors();
    let vk = vkhost(index);
    let desc = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);

    // N textures queue their transitions and submit nothing.
    let base = vk.submission_count();
    let textures: Vec<_> = (0..8).map(|_| vk.create_texture(&desc).unwrap()).collect();
    assert_eq!(vk.submission_count(), base);
    assert_eq!(vk.pending_texture_transitions(), 8);
    // An idle wait covers them, in one submission for the eight.
    vk.wait_idle().unwrap();
    assert_eq!(vk.submission_count(), base + 1);
    assert_eq!(vk.pending_texture_transitions(), 0);
    // Nothing is left to flush.
    vk.wait_idle().unwrap();
    assert_eq!(vk.submission_count(), base + 1);

    // A texture that starts in `Undefined` has no transition to queue.
    let undefined = vk
        .create_texture(&desc.starting_in(ResourceState::Undefined))
        .unwrap();
    assert_eq!(vk.pending_texture_transitions(), 0);

    // `submit` prepends queued transitions as element 0 of its single batch.
    let queued: Vec<_> = (0..3).map(|_| vk.create_texture(&desc).unwrap()).collect();
    let list = vk.create_command_list(CommandListKind::Compute).unwrap();
    vk.begin_command_list(list).unwrap();
    // The barrier names the layout the prepended transition leaves each image in;
    // the validation layer checks it at submit.
    vk.barriers(
        list,
        &queued
            .iter()
            .map(|&texture| {
                Barrier::texture(
                    texture,
                    SubresourceRange::single(TextureAspect::Color),
                    ResourceState::Common,
                    ResourceState::ShaderResource,
                )
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    vk.end_command_list(list).unwrap();
    let base = vk.submission_count();
    vk.submit(&SubmitDesc::new(&[list])).unwrap();
    assert_eq!(vk.submission_count(), base + 1);
    assert_eq!(vk.pending_texture_transitions(), 0);
    vk.wait_idle().unwrap();
    assert_eq!(vk.submission_count(), base + 1);

    // A signal-only submit merges queued transitions into the same submit too.
    let fence = vk.create_fence(0).unwrap();
    let more: Vec<_> = (0..2).map(|_| vk.create_texture(&desc).unwrap()).collect();
    assert_eq!(vk.pending_texture_transitions(), 2);
    let base = vk.submission_count();
    vk.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    assert_eq!(vk.submission_count(), base + 1);
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    assert_eq!(vk.pending_texture_transitions(), 0);

    // The placed-texture path queues like the others, and shares the flush.
    let requirements = vk.texture_memory_requirements(&desc).unwrap();
    let heap = vk
        .create_heap(
            &MemoryHeapDesc::new(requirements.size.max(64 * 1024), MemoryClass::Device)
                .with_alignment(requirements.alignment),
        )
        .unwrap();
    let placed = vk.create_placed_texture(heap, 0, &desc).unwrap();
    let plain = vk.create_texture(&desc).unwrap();
    assert_eq!(vk.pending_texture_transitions(), 2);
    let base = vk.submission_count();
    vk.wait_idle().unwrap();
    assert_eq!(vk.submission_count(), base + 1);

    // `destroy_texture` flushes first, so the image is destroyed after its
    // barrier was submitted, and never named by one that is yet to come.
    let doomed: Vec<_> = (0..4).map(|_| vk.create_texture(&desc).unwrap()).collect();
    assert_eq!(vk.pending_texture_transitions(), 4);
    let base = vk.submission_count();
    vk.destroy_texture(doomed[0]);
    assert_eq!(vk.submission_count(), base + 1);
    assert_eq!(vk.pending_texture_transitions(), 0);
    // A texture already flushed adds no submission.
    vk.destroy_texture(doomed[1]);
    assert_eq!(vk.submission_count(), base + 1);
    // Destroying a queued texture and submitting the rest stays valid.
    let late = vk.create_texture(&desc).unwrap();
    let keep = vk.create_texture(&desc).unwrap();
    vk.destroy_texture(late);
    vk.wait_idle().unwrap();

    for texture in doomed[2..]
        .iter()
        .copied()
        .chain([keep, plain, placed, undefined])
        .chain(more)
        .chain(queued)
        .chain(textures)
    {
        vk.destroy_texture(texture);
    }
    vk.destroy_heap(heap);
    vk.destroy_command_list(list);
    vk.destroy_fence(fence);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn a_signal_only_submission_signals_after_earlier_work() {
    use gantry_host_api::command::SubmitDesc;
    use gantry_host_api::GpuError;

    let Some(index) = device() else {
        return;
    };
    let _guard = lock();
    let before = validation_errors();
    let vk = vkhost(index);
    let fence = vk.create_fence(0).unwrap();
    let waited = vk.create_fence(0).unwrap();

    // A submission that names nothing is still refused.
    assert_eq!(
        vk.submit(&SubmitDesc::new(&[])),
        Err(GpuError::InvalidArgument("empty submission"))
    );
    vk.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    assert_eq!(vk.fence_value(fence).unwrap(), 1);

    // A wait-only submission over a fence another one signals, and a
    // submission that does both.
    vk.submit(
        &SubmitDesc::new(&[])
            .waiting_on(fence, 1)
            .signalling(waited, 5),
    )
    .unwrap();
    vk.wait_fence(waited, 5, Some(10_000_000_000)).unwrap();
    assert_eq!(vk.fence_value(waited).unwrap(), 5);
    vk.submit(&SubmitDesc::new(&[]).waiting_on(waited, 5))
        .unwrap();
    // The fence's rules apply as they do with lists.
    assert!(vk
        .submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .is_err());
    assert!(vk
        .submit(&SubmitDesc::new(&[]).waiting_on(fence, 9))
        .is_err());
    vk.wait_idle().unwrap();

    vk.destroy_fence(waited);
    vk.destroy_fence(fence);
    drop(vk);
    assert_validation_clean(before);
}

/// Fullscreen triangle vertex shader matching `[RootParameter::Uav, RootParameter::Constants(1)]`.
fn build_fullscreen_vs() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        next: 1,
    };
    let (main, vidx, pos, push_var, push_blk) = (w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]); // Shader
    w.op(14, &[0, 1]); // Logical GLSL450
    let mut ep = vec![0, main];
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.extend_from_slice(&[vidx, pos, push_var]);
    w.op(15, &ep);
    w.op(71, &[vidx, 11, 42]); // BuiltIn VertexIndex
    w.op(71, &[pos, 11, 0]); // BuiltIn Position
    w.op(71, &[push_blk, 2]);
    w.op(72, &[push_blk, 0, 35, 0]);
    w.op(72, &[push_blk, 1, 35, 16]);
    let void = w.id();
    let fn_ty = w.id();
    let bool_ty = w.id();
    let uint = w.id();
    let uvec4 = w.id();
    let float = w.id();
    let vec4 = w.id();
    let ptr_in_u = w.id();
    let ptr_out_v4 = w.id();
    let ptr_push_blk = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(20, &[bool_ty]);
    w.op(21, &[uint, 32, 0]);
    w.op(23, &[uvec4, uint, 4]);
    w.op(22, &[float, 32]);
    w.op(23, &[vec4, float, 4]);
    w.op(30, &[push_blk, uvec4, uint]);
    w.op(32, &[ptr_in_u, 1, uint]);
    w.op(32, &[ptr_out_v4, 3, vec4]);
    w.op(32, &[ptr_push_blk, 9, push_blk]);
    let (c1, c2, fm1, f0, f1, f3) = (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(43, &[uint, c1, 1]);
    w.op(43, &[uint, c2, 2]);
    w.op(43, &[float, fm1, (-1.0f32).to_bits()]);
    w.op(43, &[float, f0, 0.0f32.to_bits()]);
    w.op(43, &[float, f1, 1.0f32.to_bits()]);
    w.op(43, &[float, f3, 3.0f32.to_bits()]);
    w.op(59, &[ptr_in_u, vidx, 1]);
    w.op(59, &[ptr_out_v4, pos, 3]);
    w.op(59, &[ptr_push_blk, push_var, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let idx = w.value(61, uint, &[vidx]);
    let is1 = w.value(170, bool_ty, &[idx, c1]);
    let is2 = w.value(170, bool_ty, &[idx, c2]);
    let x = w.value(169, float, &[is1, f3, fm1]);
    let y = w.value(169, float, &[is2, f3, fm1]);
    let out_v = w.value(80, vec4, &[x, y, f0, f1]);
    w.op(62, &[pos, out_v]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

/// Fragment shader with zero attachment outputs that writes push constant `tag`
/// to the 64-bit buffer device address in `out_desc.xy` (`RootParameter::Uav`).
fn build_uav_write_fs() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        next: 1,
    };
    let (main, push_var, push_blk, elem_blk) = (w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]); // Shader
    w.op(17, &[5347]); // PhysicalStorageBufferAddresses
    w.op(14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
    let mut ep = vec![4, main]; // Fragment
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.push(push_var);
    w.op(15, &ep);
    w.op(16, &[main, 7]); // OriginUpperLeft
    w.op(71, &[push_blk, 2]);
    w.op(72, &[push_blk, 0, 35, 0]); // uvec4 out_desc
    w.op(72, &[push_blk, 1, 35, 16]); // u32 tag
    w.op(71, &[elem_blk, 2]);
    w.op(72, &[elem_blk, 0, 35, 0]);
    let void = w.id();
    let fn_ty = w.id();
    let uint = w.id();
    let uvec2 = w.id();
    let uvec4 = w.id();
    let ptr_push_blk = w.id();
    let ptr_push_uv4 = w.id();
    let ptr_push_u32 = w.id();
    let ptr_psb_elem = w.id();
    let ptr_psb_u32 = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(23, &[uvec2, uint, 2]);
    w.op(23, &[uvec4, uint, 4]);
    w.op(30, &[push_blk, uvec4, uint]);
    w.op(30, &[elem_blk, uint]);
    w.op(32, &[ptr_push_blk, 9, push_blk]);
    w.op(32, &[ptr_push_uv4, 9, uvec4]);
    w.op(32, &[ptr_push_u32, 9, uint]);
    w.op(32, &[ptr_psb_elem, 5349, elem_blk]);
    w.op(32, &[ptr_psb_u32, 5349, uint]);
    let (c0, c1) = (w.id(), w.id());
    w.op(43, &[uint, c0, 0]);
    w.op(43, &[uint, c1, 1]);
    w.op(59, &[ptr_push_blk, push_var, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let pa = w.value(65, ptr_push_uv4, &[push_var, c0]);
    let desc = w.value(61, uvec4, &[pa]);
    let pt = w.value(65, ptr_push_u32, &[push_var, c1]);
    let tag = w.value(61, uint, &[pt]);
    let lo = w.value(81, uint, &[desc, 0]);
    let hi = w.value(81, uint, &[desc, 1]);
    let addr_uv2 = w.value(80, uvec2, &[lo, hi]);
    let p_elem = w.value(124, ptr_psb_elem, &[addr_uv2]);
    let p_u32 = w.value(65, ptr_psb_u32, &[p_elem, c0]);
    w.op(62, &[p_u32, tag, 2, 4]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

/// Fullscreen triangle `MeshEXT` shader (`LocalSize 1 1 1`, 3 vertices, 1 triangle)
/// matching `[RootParameter::Uav, RootParameter::Constants(1)]`.
fn build_fullscreen_mesh() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0600, 0, 0, 0],
        next: 1,
    };
    let (main, verts, indices, block, push_var, push_blk) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]); // Shader
    w.op(17, &[5283]); // MeshShadingEXT
    w.op(10, &str_to_spirv("SPV_EXT_mesh_shader"));
    w.op(14, &[0, 1]); // Logical GLSL450
    let mut ep = vec![5365, main]; // MeshEXT
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.extend_from_slice(&[verts, indices, push_var]);
    w.op(15, &ep);
    w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
    w.op(16, &[main, 26, 3]); // OutputVertices 3
    w.op(16, &[main, 5270, 1]); // OutputPrimitivesEXT 1
    w.op(16, &[main, 5298]); // OutputTrianglesEXT
    w.op(71, &[block, 2]); // Block
    w.op(72, &[block, 0, 11, 0]); // BuiltIn Position
    w.op(71, &[indices, 11, 5296]); // BuiltIn PrimitiveTriangleIndicesEXT
    w.op(71, &[push_blk, 2]);
    w.op(72, &[push_blk, 0, 35, 0]);
    w.op(72, &[push_blk, 1, 35, 16]);
    let void = w.id();
    let fn_ty = w.id();
    let uint = w.id();
    let uvec3 = w.id();
    let uvec4 = w.id();
    let float = w.id();
    let vec4 = w.id();
    let block_arr = w.id();
    let idx_arr = w.id();
    let ptr_out_verts = w.id();
    let ptr_out_indices = w.id();
    let ptr_out_vec4 = w.id();
    let ptr_out_uvec3 = w.id();
    let ptr_push_blk = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(22, &[float, 32]);
    w.op(23, &[uvec3, uint, 3]);
    w.op(23, &[uvec4, uint, 4]);
    w.op(23, &[vec4, float, 4]);
    let (c0, c1, c2, c3) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[uint, c0, 0]);
    w.op(43, &[uint, c1, 1]);
    w.op(43, &[uint, c2, 2]);
    w.op(43, &[uint, c3, 3]);
    let (fm1, f0, f1, f3) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[float, fm1, (-1.0f32).to_bits()]);
    w.op(43, &[float, f0, 0.0f32.to_bits()]);
    w.op(43, &[float, f1, 1.0f32.to_bits()]);
    w.op(43, &[float, f3, 3.0f32.to_bits()]);
    let (v0, v1, v2, tri0) = (w.id(), w.id(), w.id(), w.id());
    w.op(44, &[vec4, v0, fm1, fm1, f0, f1]);
    w.op(44, &[vec4, v1, f3, fm1, f0, f1]);
    w.op(44, &[vec4, v2, fm1, f3, f0, f1]);
    w.op(44, &[uvec3, tri0, c0, c1, c2]);
    w.op(30, &[block, vec4]);
    w.op(30, &[push_blk, uvec4, uint]);
    w.op(28, &[block_arr, block, c3]);
    w.op(28, &[idx_arr, uvec3, c1]);
    w.op(32, &[ptr_out_verts, 3, block_arr]);
    w.op(32, &[ptr_out_indices, 3, idx_arr]);
    w.op(32, &[ptr_out_vec4, 3, vec4]);
    w.op(32, &[ptr_out_uvec3, 3, uvec3]);
    w.op(32, &[ptr_push_blk, 9, push_blk]);
    w.op(59, &[ptr_out_verts, verts, 3]);
    w.op(59, &[ptr_out_indices, indices, 3]);
    w.op(59, &[ptr_push_blk, push_var, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    w.op(5295, &[c3, c1]); // OpSetMeshOutputsEXT(3, 1)
    let p0 = w.value(65, ptr_out_vec4, &[verts, c0, c0]);
    w.op(62, &[p0, v0]);
    let p1 = w.value(65, ptr_out_vec4, &[verts, c1, c0]);
    w.op(62, &[p1, v1]);
    let p2 = w.value(65, ptr_out_vec4, &[verts, c2, c0]);
    w.op(62, &[p2, v2]);
    let pi = w.value(65, ptr_out_uvec3, &[indices, c0]);
    w.op(62, &[pi, tri0]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

#[test]
fn attachmentless_graphics_and_mesh_pipelines_on_vkhost_and_mock() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, DrawArgs, Rect,
        RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc, Viewport,
    };
    use gantry_host_api::pipeline::{
        DepthState, GraphicsPipelineDesc, MeshPipelineDesc, PrimitiveTopology, RasterState,
        ShaderCode, ShaderDesc,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
    use gantry_host_api::GpuError;

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();

    // 1. Run the portable contract case on both MockHost and VkHost.
    for make in [(|| Box::new(MockHost::new()) as Box<dyn HostGpu>) as fn() -> Box<dyn HostGpu>] {
        conformance_case_with_fixtures(
            make,
            &Fixtures::new(&RootFields),
            "attachmentless_pipelines_and_passes_require_an_explicit_area",
        );
    }
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        "attachmentless_pipelines_and_passes_require_an_explicit_area",
    );

    // 2. End-to-end UAV write + readback inside an attachment-less render pass
    //    for both a graphics pipeline and (when supported) a mesh pipeline.
    let vk = vkhost(device);
    let params = [
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
    ];
    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&params))
        .unwrap();
    let vs_words = build_fullscreen_vs();
    let fs_words = build_uav_write_fs();
    let gfx_desc = GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_words),
            ENTRY_POINT,
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_words),
            ENTRY_POINT,
        ),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let gfx_pipe = vk.create_graphics_pipeline(&gfx_desc).unwrap();

    // 4-sample attachment-less pipeline: either accepted (and refused at draw
    // time against the 1-sample pass) or refused cleanly as unsupported sample
    // count, with zero validation errors either way.
    let gfx_pipe_4 = match vk.create_graphics_pipeline(&GraphicsPipelineDesc {
        sample_count: 4,
        ..gfx_desc
    }) {
        Ok(pipe) => Some(pipe),
        Err(GpuError::Unsupported("sample count")) => None,
        Err(other) => panic!("unexpected 4-sample attachmentless pipeline error: {other:?}"),
    };

    let mesh_words = build_fullscreen_mesh();
    let mesh_pipe = if vk.features().mesh_shaders {
        Some(
            vk.create_mesh_pipeline(&MeshPipelineDesc {
                root_signature: sig,
                task: None,
                mesh: ShaderDesc::new(
                    ShaderStage::Mesh,
                    ShaderCode::Spirv(&mesh_words),
                    ENTRY_POINT,
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&fs_words),
                    ENTRY_POINT,
                ),
                render_targets: &[],
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .unwrap(),
        )
    } else {
        None
    };

    let out_buf = vk
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let readback = vk
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();
    let out_addr = vk.buffer_address(out_buf).unwrap();
    let list = vk.create_command_list(CommandListKind::Graphics).unwrap();
    let fence = vk.create_fence(0).unwrap();

    let run_pass = |fence_val: u64,
                    tag: u32,
                    pipe: gantry_host_api::GraphicsPipelineId,
                    is_mesh: bool|
     -> u32 {
        vk.begin_command_list(list).unwrap();
        vk.barriers(
            list,
            &[Barrier::buffer(
                out_buf,
                if fence_val == 1 {
                    ResourceState::Common
                } else {
                    ResourceState::CopySource
                },
                ResourceState::UnorderedAccess,
            )],
        )
        .unwrap();
        vk.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 64, 64)),
        )
        .unwrap();
        vk.set_viewports(list, &[Viewport::new(0.0, 0.0, 64.0, 64.0)])
            .unwrap();
        vk.set_scissors(list, &[ScissorRect::new(0, 0, 64, 64)])
            .unwrap();
        if fence_val == 1 {
            if let Some(pipe4) = gfx_pipe_4 {
                vk.bind_graphics_pipeline(list, pipe4).unwrap();
                assert_eq!(
                    vk.draw(list, DrawArgs::new(3)),
                    Err(GpuError::InvalidArgument(
                        "draw sample count does not match the pass"
                    ))
                );
            }
        }
        vk.bind_graphics_pipeline(list, pipe).unwrap();
        vk.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 0,
                address: out_addr,
                size: 16,
            },
        )
        .unwrap();
        vk.set_root_constants(list, RootConstants::new(1, &[tag]))
            .unwrap();
        if is_mesh {
            vk.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))
                .unwrap();
        } else {
            vk.draw(list, DrawArgs::new(3)).unwrap();
        }
        vk.end_render_pass(list).unwrap();
        vk.barriers(
            list,
            &[
                Barrier::buffer(
                    out_buf,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(
                    readback,
                    if fence_val == 1 {
                        ResourceState::Common
                    } else {
                        ResourceState::CopyDest
                    },
                    ResourceState::CopyDest,
                ),
            ],
        )
        .unwrap();
        vk.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, 16), readback, 0),
        )
        .unwrap();
        vk.end_command_list(list).unwrap();
        vk.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))
            .unwrap();
        vk.wait_fence(fence, fence_val, Some(10_000_000_000))
            .unwrap();
        let mut out = [0u8; 4];
        let mut map = vk.map_buffer(readback, 0, 16).unwrap();
        map.read(0, &mut out).unwrap();
        vk.unmap_buffer(map);
        u32::from_le_bytes(out)
    };

    assert_eq!(run_pass(1, 0xCAFE_BABE, gfx_pipe, false), 0xCAFE_BABE);
    if let Some(mesh_pipe) = mesh_pipe {
        assert_eq!(run_pass(2, 0xDEAD_BEEF, mesh_pipe, true), 0xDEAD_BEEF);
        println!("attachmentless: graphics + mesh UAV readback passed (mesh_shaders=true)");
    } else {
        println!(
            "attachmentless: graphics UAV readback passed (mesh_shaders=false, mesh draw skipped)"
        );
    }

    vk.wait_idle().unwrap();
    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_buffer(readback);
    vk.destroy_buffer(out_buf);
    if let Some(mesh_pipe) = mesh_pipe {
        vk.destroy_graphics_pipeline(mesh_pipe);
    }
    if let Some(pipe4) = gfx_pipe_4 {
        vk.destroy_graphics_pipeline(pipe4);
    }
    vk.destroy_graphics_pipeline(gfx_pipe);
    vk.destroy_root_signature(sig);
    drop(vk);
    assert_validation_clean(before);
}

#[test]
fn vkhost_concurrent_compute_pipeline_create_in_flight_invariants() {
    let Some(index) = device() else {
        return;
    };
    let _guard = lock();
    let before = validation_errors();

    use gantry_host_api::pipeline::{ComputePipelineDesc, ShaderCode, ShaderDesc};

    const THREADS: usize = 4;
    let modules: Vec<Vec<u32>> = (1..=THREADS as u32)
        .map(|local_x| {
            let mut w = Words {
                words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
                next: 1,
            };
            let (entry, push, block) = (w.id(), w.id(), w.id());
            w.op(17, &[1]); // OpCapability Shader
            w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
            let mut ep = vec![5, entry];
            ep.extend(str_to_spirv("main"));
            ep.push(push);
            w.op(15, &ep);
            w.op(16, &[entry, 17, local_x, 1, 1]); // LocalSize local_x 1 1
            w.op(71, &[block, 2]); // Block
            w.op(72, &[block, 0, 35, 0]); // MemberDecorate 0 Offset 0
            let (void, fn_ty, uint, ptr_push_blk) = (w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[fn_ty, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(30, &[block, uint]);
            w.op(32, &[ptr_push_blk, 9, block]); // PushConstant
            w.op(59, &[ptr_push_blk, push, 9]);
            let lbl = w.id();
            w.op(54, &[void, entry, 0, fn_ty]);
            w.op(248, &[lbl]);
            w.op(253, &[]);
            w.op(56, &[]);
            w.words[3] = w.next;
            w.words
        })
        .collect();

    let vk = std::sync::Arc::new(vkhost(index));
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = vk
        .create_root_signature(&RootSignatureDesc::new(&params))
        .unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));

    let pipes: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = modules
            .iter()
            .map(|words| {
                let vk = std::sync::Arc::clone(&vk);
                let barrier = std::sync::Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    vk.create_compute_pipeline(&ComputePipelineDesc::new(
                        sig,
                        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), "main"),
                    ))
                    .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let s = vk.pipeline_metrics();
    println!(
        "concurrent compute metrics: physical_ok={} peak_compute={} peak_total={} overlap_compute={} overlap_total={} max_ns_compute={} hist={:?}",
        s.physical_compute_ok,
        s.vk_create_peak_in_flight_compute,
        s.vk_create_peak_in_flight_total,
        s.vk_create_overlapping_calls_compute,
        s.vk_create_overlapping_calls_total,
        s.vk_create_max_ns_compute,
        s.vk_create_duration_hist_compute,
    );
    // Strict scheduling-independent invariants only: the host guard sits outside
    // the driver call (so internal driver serialization would still allow
    // `peak >= 2`), but `peak >= 1` avoids flakiness from pre-guard thread skew
    // on single-core or heavily loaded hosts. Deterministic overlap (`peak >= 2`,
    // `overlapping_calls >= 1`) is enforced by the barrier unit tests.
    assert_eq!(s.physical_compute_ok, THREADS as u64);
    assert_eq!(s.physical_compute_err, 0);
    assert_eq!(s.vk_create_in_flight_compute, 0);
    assert_eq!(s.vk_create_in_flight_total, 0);
    assert!(s.vk_create_peak_in_flight_compute >= 1);
    assert!(s.vk_create_peak_in_flight_total >= 1);
    assert_eq!(
        s.vk_create_duration_hist_compute.iter().sum::<u64>(),
        THREADS as u64
    );

    for pipe in pipes {
        vk.destroy_compute_pipeline(pipe);
    }
    vk.destroy_root_signature(sig);
    drop(vk);
    assert_validation_clean(before);
}

/// `HostGpu::texture_view_slots` on the mock and, where written views really
/// take slots of the fixed set, on VkHost.
#[test]
fn texture_view_slots_follow_the_view_on_vkhost_and_mock() {
    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();
    let case = "texture_view_slots_follow_the_view";
    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        case,
    );
    assert_eq!(validation_errors() - before, 0);
}

/// Compute shader (`LocalSize 1 1 1`) matching `[RootParameter::Constants(1), RootParameter::Uav]`:
/// writes push constant `tag` (offset 0) to the 64-bit buffer device address in
/// `out_desc.xy` (offset 16).
fn build_uav_write_cs_tag_first() -> Vec<u32> {
    let mut w = Words {
        words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        next: 1,
    };
    let (main, push_var, push_blk, elem_blk) = (w.id(), w.id(), w.id(), w.id());
    w.op(17, &[1]); // Shader
    w.op(17, &[5347]); // PhysicalStorageBufferAddresses
    w.op(14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
    let mut ep = vec![5, main]; // GLCompute
    ep.extend(str_to_spirv(ENTRY_POINT));
    ep.push(push_var);
    w.op(15, &ep);
    w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
    w.op(71, &[push_blk, 2]);
    w.op(72, &[push_blk, 0, 35, 0]); // u32 tag
    w.op(72, &[push_blk, 1, 35, 16]); // uvec4 out_desc
    w.op(71, &[elem_blk, 2]);
    w.op(72, &[elem_blk, 0, 35, 0]);
    let void = w.id();
    let fn_ty = w.id();
    let uint = w.id();
    let uvec2 = w.id();
    let uvec4 = w.id();
    let ptr_push_blk = w.id();
    let ptr_push_u32 = w.id();
    let ptr_push_uv4 = w.id();
    let ptr_psb_elem = w.id();
    let ptr_psb_u32 = w.id();
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(23, &[uvec2, uint, 2]);
    w.op(23, &[uvec4, uint, 4]);
    w.op(30, &[push_blk, uint, uvec4]);
    w.op(30, &[elem_blk, uint]);
    w.op(32, &[ptr_push_blk, 9, push_blk]);
    w.op(32, &[ptr_push_u32, 9, uint]);
    w.op(32, &[ptr_push_uv4, 9, uvec4]);
    w.op(32, &[ptr_psb_elem, 5349, elem_blk]);
    w.op(32, &[ptr_psb_u32, 5349, uint]);
    let (c0, c1) = (w.id(), w.id());
    w.op(43, &[uint, c0, 0]);
    w.op(43, &[uint, c1, 1]);
    w.op(59, &[ptr_push_blk, push_var, 9]);
    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let pt = w.value(65, ptr_push_u32, &[push_var, c0]);
    let tag = w.value(61, uint, &[pt]);
    let pa = w.value(65, ptr_push_uv4, &[push_var, c1]);
    let desc = w.value(61, uvec4, &[pa]);
    let lo = w.value(81, uint, &[desc, 0]);
    let hi = w.value(81, uint, &[desc, 1]);
    let addr_uv2 = w.value(80, uvec2, &[lo, hi]);
    let p_elem = w.value(124, ptr_psb_elem, &[addr_uv2]);
    let p_u32 = w.value(65, ptr_psb_u32, &[p_elem, c0]);
    w.op(62, &[p_u32, tag, 2, 4]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next;
    w.words
}

#[test]
fn direct_command_list_on_vkhost_and_mock() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, DrawArgs, Rect,
        RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc, Viewport,
    };
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
        ShaderCode, ShaderDesc,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

    let Some(device) = device() else {
        return;
    };
    let _device = lock();
    let before = validation_errors();

    conformance_case_with_fixtures(
        || Box::new(MockHost::new()) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        "direct_command_list_interleaves_graphics_and_compute",
    );
    conformance_case_with_fixtures(
        || Box::new(vkhost(device)) as Box<dyn HostGpu>,
        &Fixtures::new(&RootFields),
        "direct_command_list_interleaves_graphics_and_compute",
    );

    // End-to-end interleaved draw -> dispatch -> draw -> dispatch on ONE Direct
    // command list with distinct root layouts ([Uav, Constants(1)] vs
    // [Constants(1), Uav]), without re-binding or re-setting root arguments.
    let vk = vkhost(device);
    let gfx_params = [
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
    ];
    let cmp_params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let gfx_sig = vk
        .create_root_signature(&RootSignatureDesc::new(&gfx_params))
        .unwrap();
    let cmp_sig = vk
        .create_root_signature(&RootSignatureDesc::new(&cmp_params))
        .unwrap();
    let vs_words = build_fullscreen_vs();
    let fs_words = build_uav_write_fs();
    let cs_words = build_uav_write_cs_tag_first();
    let gfx_pipe = vk
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: gfx_sig,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vs_words),
                ENTRY_POINT,
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fs_words),
                ENTRY_POINT,
            ),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let cmp_pipe = vk
        .create_compute_pipeline(&ComputePipelineDesc::new(
            cmp_sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&cs_words),
                ENTRY_POINT,
            ),
        ))
        .unwrap();

    let out_buf = vk
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let readback = vk
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();
    let out_addr = vk.buffer_address(out_buf).unwrap();
    let list = vk.create_command_list(CommandListKind::Direct).unwrap();
    let fence = vk.create_fence(0).unwrap();

    let gfx_tag = 0x1111_2222u32;
    let cmp_tag = 0x3333_4444u32;

    vk.begin_command_list(list).unwrap();
    vk.bind_graphics_pipeline(list, gfx_pipe).unwrap();
    vk.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: out_addr,
            size: 16,
        },
    )
    .unwrap();
    vk.set_root_constants(list, RootConstants::new(1, &[gfx_tag]))
        .unwrap();
    vk.bind_compute_pipeline(list, cmp_pipe).unwrap();
    vk.set_root_constants(list, RootConstants::new(0, &[cmp_tag]))
        .unwrap();
    vk.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: out_addr,
            size: 16,
        },
    )
    .unwrap();

    let record_copy = |dst_offset: u64| {
        vk.barriers(
            list,
            &[Barrier::buffer(
                out_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )],
        )
        .unwrap();
        vk.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, 4), readback, dst_offset),
        )
        .unwrap();
        vk.barriers(
            list,
            &[Barrier::buffer(
                out_buf,
                ResourceState::CopySource,
                ResourceState::UnorderedAccess,
            )],
        )
        .unwrap();
    };
    let record_draw = || {
        vk.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 16, 16)),
        )
        .unwrap();
        vk.set_viewports(list, &[Viewport::new(0.0, 0.0, 16.0, 16.0)])
            .unwrap();
        vk.set_scissors(list, &[ScissorRect::new(0, 0, 16, 16)])
            .unwrap();
        vk.draw(list, DrawArgs::new(3)).unwrap();
        vk.end_render_pass(list).unwrap();
    };

    vk.barriers(
        list,
        &[Barrier::buffer(
            out_buf,
            ResourceState::Common,
            ResourceState::UnorderedAccess,
        )],
    )
    .unwrap();
    record_draw();
    record_copy(0);
    vk.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    record_copy(4);
    record_draw();
    record_copy(8);
    vk.dispatch(list, DispatchArgs::new(1, 1, 1)).unwrap();
    record_copy(12);
    vk.end_command_list(list).unwrap();

    vk.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    vk.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    let mut out = [0u8; 16];
    let mut mapped = vk.map_buffer(readback, 0, 16).unwrap();
    mapped.read(0, &mut out).unwrap();
    vk.unmap_buffer(mapped);
    let got: [u32; 4] =
        std::array::from_fn(|i| u32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap()));
    assert_eq!(got, [gfx_tag, cmp_tag, gfx_tag, cmp_tag]);

    vk.destroy_fence(fence);
    vk.destroy_command_list(list);
    vk.destroy_buffer(readback);
    vk.destroy_buffer(out_buf);
    vk.destroy_compute_pipeline(cmp_pipe);
    vk.destroy_graphics_pipeline(gfx_pipe);
    vk.destroy_root_signature(cmp_sig);
    vk.destroy_root_signature(gfx_sig);
    assert_validation_clean(before);
}
