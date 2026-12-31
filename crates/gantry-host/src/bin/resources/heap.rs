//! RFC 0013 VH1, `resources --vkhost --heap`: descriptor-heap roots through
//! `HostGpu` on a real device.
//!
//! A heap root is a block field the host fills from `set_descriptor_heaps`;
//! translated code reads a record through it with `s_load_dword*` (G1's
//! guarded read), so an index past the heap's size reads the zero record.
//! The checks, each against values the demo writes itself:
//!
//! - `[ResourceHeap, Constants { 2 }, Uav]`: a heap of ten slots, eight
//!   written with raw buffer views, loads record `idx` and `buffer_load`s
//!   through the V#; the eight records, an unwritten slot and one past the
//!   heap (both zero, no refusal);
//! - (#326) a shader-visible heap of 1,245,184 slots, past D3D12's 1,000,000,
//!   read through the same program: records at the first slot, either side of
//!   the old cap and at the last two slots, and zeros between, one past the
//!   heap and far past it;
//! - a heap switch in one list: `set_descriptor_heaps(B)` then a re-bind of
//!   the same pipeline, and again with no re-bind (the heap change itself
//!   rewrites and pushes the field, RFC 0013 section 10.1);
//! - a dispatch with no heap set is `"descriptor heap is not set"`, and a
//!   bound heap destroyed while recording is `InvalidHandle`;
//! - `[ResourceHeap, Uav]` and a non-uniform index through a waterfall loop
//!   (`v_readfirstlane_b32`, `v_cmp_eq_u32`, `s_and_saveexec_b64`,
//!   `buffer_load_dword`, `s_cbranch_execnz`), each lane reading its own
//!   record (a device with a 32-lane subgroup, size control, BALLOT and
//!   SHUFFLE);
//! - slot 0 of RFC 0005's set with no descriptor written: a zero T# and a
//!   zero S# loaded from unwritten heap slots read the sentinel image
//!   (`image_load`, `image_sample`), and a hand-written module reads the
//!   storage sentinel with `OpImageRead`.
//!
//! `spirv/tests/heap.rs` in `gfx10-spv` runs the waterfall words too; change
//! both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context, SubgroupOps};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, CommandListKind, DispatchArgs, RootConstants, RootDescriptor, SubmitDesc,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, GpuError, GpuResult, HostGpu,
    RootSignatureId,
};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::spirv::{
    emit_compute_root, HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding,
};

const DEADLINE_NS: u64 = 10_000_000_000;
const POISON: u32 = 0xEEEE_EEEE;
/// One record's buffer: 32 lanes of one dword.
const RECORD_BYTES: u64 = 128;
const SLOTS: u32 = 10;
const WRITTEN: u32 = 8;
const NULL: u32 = gfx10_spv::gfx10::NULL as u32;

/// What the device offers a wave-state module, read before the host owns the
/// context (the same predicate `scripts/linux-validation.sh` uses).
struct Wave32 {
    ok: bool,
}

/// True for the software Vulkan driver: lavapipe reports itself as
/// `llvmpipe (LLVM ..., ... bits)`. On Mesa 25.2.8 / LLVM 20.1.2, llvmpipe
/// can speculatively dereference a zero V#'s `base + offset` (`0x4`) behind
/// `buffer_load_dword`'s bounds guard (Mesa issue 16515).
fn is_lavapipe(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.contains("llvmpipe") || name.contains("lavapipe")
}

pub fn run(context: Context) -> Result<()> {
    let f = &context.features;
    let wave32 = Wave32 {
        // RFC 0024's shared predicate: plain explicit size control, or the
        // exact default-width fallback.
        ok: f
            .subgroup_size_plan(
                32,
                ash::vk::ShaderStageFlags::COMPUTE,
                SubgroupOps {
                    ballot: true,
                    shuffle: true,
                    arithmetic: false,
                    vote: true,
                    broadcast_dynamic_id: false,
                },
                false,
                Some([32, 1, 1]),
            )
            .is_ok(),
    };
    let device = unsafe { context.instance.get_physical_device_properties(context.pd) }
        .device_name_as_c_str()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let lavapipe = is_lavapipe(&device);
    if lavapipe {
        println!(
            "lavapipe: reading zero V# slots directly with s_load_dwordx4 instead of buffer_load_dword (llvmpipe can dereference address 0x4 behind the guard; https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16515)"
        );
    }
    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let line = format!("device: {device} | {}", check(&*host, &wave32, lavapipe)?);
    drop(host);
    let errors = validation_errors();
    if errors > 0 {
        return Err(anyhow!("{errors} Vulkan validation error(s)"));
    }
    println!("{line}");
    Ok(())
}

fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
    match result {
        Err(error) if error == expected => Ok(()),
        Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
        Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
    }
}

fn fill(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
    let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.write(0, bytes)?;
    host.unmap_buffer(window);
    Ok(())
}

fn words(host: &dyn HostGpu, buffer: BufferId, count: usize) -> Result<Vec<u32>> {
    let mut bytes = vec![0u8; count * 4];
    let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.read(0, &mut bytes)?;
    host.unmap_buffer(window);
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A host-visible UAV buffer of `count` dwords, every dword `POISON`.
fn output(host: &dyn HostGpu, count: usize) -> Result<(BufferId, u64)> {
    let size = (count * 4) as u64;
    let buffer = host.create_buffer(
        &BufferDesc::new(
            size,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    fill(host, buffer, &bytes_of(&vec![POISON; count]))?;
    Ok((buffer, size))
}

/// Submit `list` and wait for it.
fn run_list(host: &dyn HostGpu, list: CommandListId) -> Result<()> {
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    host.destroy_fence(fence);
    Ok(())
}

/// A heap of `SLOTS` shader-visible slots, the first `WRITTEN` raw views of
/// 128 bytes of `source` (one record's buffer each).
fn view_heap(host: &dyn HostGpu, source: BufferId) -> Result<DescriptorHeapId> {
    let base = host.buffer_address(source)?;
    let heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        SLOTS,
    ))?;
    let views: Vec<Descriptor> = (0..u64::from(WRITTEN))
        .map(|i| Descriptor::Buffer(BufferView::raw(base + RECORD_BYTES * i, RECORD_BYTES)))
        .collect();
    host.write_descriptors(heap, 0, &views)?;
    host.descriptors_written(DescriptorRange::new(heap, 0, WRITTEN));
    Ok(heap)
}

/// 8 records of 32 dwords, record `i` lane `l` = `tag + 0x100 * i + l`.
fn source(host: &dyn HostGpu, tag: u32) -> Result<BufferId> {
    let buffer = host.create_buffer(
        &BufferDesc::new(
            RECORD_BYTES * u64::from(WRITTEN),
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let data: Vec<u32> = (0..WRITTEN)
        .flat_map(|i| (0..32).map(move |lane| tag + 0x100 * i + lane))
        .collect();
    fill(host, buffer, &bytes_of(&data))?;
    Ok(buffer)
}

fn mubuf(opcode: u32, data: u32, addr: u32, base: u32, offset: u16, offen: bool) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [w0, w1]
}

fn s_load(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | imm,
    ]
}

fn mimg(op: u32, dmask: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0xF000_0000 | ((op & 0x7F) << 18) | (op >> 7) | (dmask << 8) | (1 << 3),
        (vaddr & 0xFF) | ((vdata & 0xFF) << 8) | ((srsrc >> 2) << 16) | ((ssamp >> 2) << 21),
    ]
}

fn io_of(program: &gfx10_spv::ir::Program) -> Result<Io> {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value);
    Ok(Io {
        inputs: thread
            .map(|value| vec![(value, Input::ThreadIdInGroup(0))])
            .unwrap_or_default(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    })
}

fn pipeline(
    host: &dyn HostGpu,
    signature: RootSignatureId,
    words: &[u32],
    subgroup: Option<u32>,
) -> GpuResult<ComputePipelineId> {
    let desc = ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), "main"),
    );
    host.create_compute_pipeline(&match subgroup {
        Some(size) => desc.with_subgroup_size(size),
        None => desc,
    })
}

fn uav_param() -> RootParameter<'static> {
    RootParameter::Uav {
        shader_register: 0,
        register_space: 0,
    }
}

fn constants_param(count: u32) -> RootParameter<'static> {
    RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: count,
    }
}

fn check(host: &dyn HostGpu, wave32: &Wave32, lavapipe: bool) -> Result<String> {
    ensure!(
        host.features().descriptor_heap_roots,
        "Features::descriptor_heap_roots is false"
    );
    let indexed = indexed_reads(host, lavapipe)?;
    let waterfall = if wave32.ok {
        waterfall(host)?
    } else {
        "SKIPPED: waterfall: device has no 32-lane subgroup with size control, BALLOT and SHUFFLE"
            .to_string()
    };
    let large = large_heap(host, lavapipe)?;
    let sentinels = sentinels(host)?;
    host.wait_idle()?;
    Ok(format!(
        "VkHost heap roots | {indexed} | {large} | {waterfall} | {sentinels}"
    ))
}

/// `[ResourceHeap, Constants { 2 }, Uav]`: `out[slot] = *(record[idx] + 4)`.
///
/// ```text
///   s_mov_b32 s9, 0
///   s_lshl_b32 s7, s16, 5            ; 32-byte records
///   s_lshl_b32 s6, s17, 2            ; output slot, bytes
///   s_load_dwordx4 s[24:27], s[8:9], s7
///   v_mov_b32 v2, s6
///   buffer_load_dword v1, v0, s[24:27] offset:4
///   buffer_store_dword v1, v2, s[20:23] offen
///   s_endpgm
/// ```
///
/// Returns the `[ResourceHeap, Constants { 2 }, Uav]` signature and the
/// pipeline of that program.
fn indexed_pipeline(host: &dyn HostGpu) -> Result<(RootSignatureId, ComputePipelineId)> {
    let mut code = vec![
        0xBE89_0380u32, // s_mov_b32 s9, 0
        0x8F07_8510,    // s_lshl_b32 s7, s16, 5
        0x8F06_8211,    // s_lshl_b32 s6, s17, 2
    ];
    code.extend(s_load(2, 24, 8, 7, 0));
    code.push(0x7E04_0206); // v_mov_b32 v2, s6
    code.extend(mubuf(0x0C, 1, 0, 24, 4, false));
    code.extend(mubuf(0x1C, 1, 2, 20, 0, true));
    code.push(0xBF81_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let block = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(2),
            RootShape::Descriptor,
        ],
        false,
    )?;
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 1 }),
        (20, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (21, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (22, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (23, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let module = emit_compute_root(&program, &io_of(&program)?, &block, &bindings, [1, 1, 1], 0)?;
    let parameters = [RootParameter::ResourceHeap, constants_param(2), uav_param()];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let compute = pipeline(host, signature, &module.words, None)?;
    Ok((signature, compute))
}

/// SPIR-V words for `[ResourceHeap, Constants { 2 }, Uav]` that ORs all four
/// dwords returned by `s_load_dwordx4`: `out[slot] = r0 | r1 | r2 | r3`.
///
/// Used on `llvmpipe`/`lavapipe` for unwritten and out-of-bounds slots so the
/// demo still proves the heap bounds guard returns `[0, 0, 0, 0]` without
/// feeding a zero V# (`base = 0, size = 0`) into `buffer_load_dword`, whose
/// guarded load Mesa 25.2.8 / LLVM 20.1.2 can speculatively dereference at
/// address `0x4` (Mesa issue 16515).
///
/// ```text
///   s_mov_b32 s9, 0
///   s_lshl_b32 s7, s16, 5            ; 32-byte records
///   s_lshl_b32 s6, s17, 2            ; output slot, bytes
///   s_load_dwordx4 s[24:27], s[8:9], s7
///   v_mov_b32 v2, s6
///   s_or_b32 s24, s24, s25
///   s_or_b32 s26, s26, s27
///   s_or_b32 s24, s24, s26
///   v_mov_b32 v1, s24
///   buffer_store_dword v1, v2, s[20:23] offen
///   s_endpgm
/// ```
fn direct_read_words() -> Result<Vec<u32>> {
    let mut code = vec![
        0xBE89_0380u32, // s_mov_b32 s9, 0
        0x8F07_8510,    // s_lshl_b32 s7, s16, 5
        0x8F06_8211,    // s_lshl_b32 s6, s17, 2
    ];
    code.extend(s_load(2, 24, 8, 7, 0));
    code.push(0x7E04_0206); // v_mov_b32 v2, s6
    code.extend([
        0x8818_1918, // s_or_b32 s24, s24, s25
        0x881A_1B1A, // s_or_b32 s26, s26, s27
        0x8818_1A18, // s_or_b32 s24, s24, s26
        0x7E02_0218, // v_mov_b32 v1, s24
    ]);
    code.extend(mubuf(0x1C, 1, 2, 20, 0, true));
    code.push(0xBF81_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let block = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(2),
            RootShape::Descriptor,
        ],
        false,
    )?;
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 1 }),
        (20, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (21, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (22, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (23, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    Ok(emit_compute_root(&program, &io_of(&program)?, &block, &bindings, [1, 1, 1], 0)?.words)
}

fn direct_read_pipeline(
    host: &dyn HostGpu,
    signature: RootSignatureId,
) -> Result<ComputePipelineId> {
    let words = direct_read_words()?;
    Ok(pipeline(host, signature, &words, None)?)
}

/// The eight records, the unwritten slot, the slot past the heap and the heap
/// switches, through [`indexed_pipeline`].
fn indexed_reads(host: &dyn HostGpu, lavapipe: bool) -> Result<String> {
    use ResourceState::{Common, UnorderedAccess};
    let (signature, compute) = indexed_pipeline(host)?;
    let direct = if lavapipe {
        Some(direct_read_pipeline(host, signature)?)
    } else {
        None
    };

    let (src_a, src_b) = (source(host, 0xA000)?, source(host, 0xB000)?);
    let (heap_a, heap_b) = (view_heap(host, src_a)?, view_heap(host, src_b)?);
    const OUT: usize = 14;
    let (out, out_bytes) = output(host, OUT)?;
    let out_address = host.buffer_address(out)?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    // Before any heap is set the dispatch is refused, not the bind.
    host.bind_compute_pipeline(list, compute)?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 2,
            address: out_address,
            size: out_bytes,
        },
    )?;
    host.barriers(list, &[Barrier::buffer(out, Common, UnorderedAccess)])?;
    let unset = GpuError::InvalidArgument("descriptor heap is not set");
    refused(
        "dispatch before any heap is set",
        host.dispatch(list, DispatchArgs::new(1, 1, 1)),
        unset.clone(),
    )?;
    host.set_descriptor_heaps(list, &[heap_a])?;
    let dispatch = |idx: u32, slot: u32| -> GpuResult<()> {
        host.set_root_constants(list, RootConstants::new(1, &[idx, slot]))?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))
    };
    for idx in 0..WRITTEN {
        dispatch(idx, idx)?;
    }
    if let Some(direct) = direct {
        host.bind_compute_pipeline(list, direct)?;
        dispatch(8, 8)?; // an unwritten slot
        dispatch(SLOTS, 9)?; // one past the heap
        host.bind_compute_pipeline(list, compute)?;
    } else {
        dispatch(8, 8)?; // an unwritten slot
        dispatch(SLOTS, 9)?; // one past the heap
    }
    dispatch(3, 10)?; // A
    host.set_descriptor_heaps(list, &[heap_b])?;
    host.bind_compute_pipeline(list, compute)?; // the same signature again
    dispatch(3, 11)?; // B
    host.set_descriptor_heaps(list, &[heap_a])?;
    dispatch(3, 12)?; // A, with no re-bind
    host.set_descriptor_heaps(list, &[heap_b])?;
    dispatch(3, 13)?; // B, with no re-bind
    host.set_descriptor_heaps(list, &[])?;
    refused(
        "dispatch after the heaps were unset",
        host.dispatch(list, DispatchArgs::new(1, 1, 1)),
        unset,
    )?;
    host.end_command_list(list)?;
    run_list(host, list)?;

    let got = words(host, out, OUT)?;
    let a = |i: u32| 0xA000 + 0x100 * i + 1;
    let b = |i: u32| 0xB000 + 0x100 * i + 1;
    let mut want: Vec<u32> = (0..WRITTEN).map(a).collect();
    want.extend([0, 0, a(3), b(3), a(3), b(3)]);
    ensure!(
        got == want,
        "heap root reads gave {got:x?}, expected {want:x?}"
    );

    // A heap destroyed while the list that set it is recording.
    let doomed = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        2,
    ))?;
    let list2 = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list2)?;
    host.bind_compute_pipeline(list2, compute)?;
    host.set_descriptor_heaps(list2, &[doomed])?;
    host.destroy_descriptor_heap(doomed);
    refused(
        "dispatch against a destroyed heap",
        host.dispatch(list2, DispatchArgs::new(1, 1, 1)),
        GpuError::InvalidHandle,
    )?;
    refused(
        "end of a list whose heap was destroyed",
        host.end_command_list(list2),
        GpuError::InvalidHandle,
    )?;
    host.wait_idle()?;
    host.destroy_command_list(list2);
    host.destroy_command_list(list);
    if let Some(direct) = direct {
        host.destroy_compute_pipeline(direct);
    }
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(signature);
    for heap in [heap_a, heap_b] {
        host.destroy_descriptor_heap(heap);
    }
    for buffer in [out, src_a, src_b] {
        host.destroy_buffer(buffer);
    }
    Ok(format!(
        "{WRITTEN} records + unwritten slot + one past read, heap switch with and without a re-bind {{A,B,A,B}}, unset and destroyed heaps refused: {got:x?}"
    ))
}

/// The heap size a console-class caller needs (RFC 0013 section 17.1), 245,184
/// slots more than D3D12's 1,000,000.
const LARGE_SLOTS: u32 = 1_245_184;

/// RFC 0013 section 17.1 (#326): a shader-visible heap of `LARGE_SLOTS`
/// 32-byte records (39,845,888 bytes) through the same program as
/// [`indexed_reads`]. Records sit at the first slot, either side of the old
/// 1,000,000 cap and at the last two slots; the slots between, the one past
/// the heap and one far past it read the zero record. A device whose buffer
/// limit holds fewer slots is a named `SKIPPED`.
fn large_heap(host: &dyn HostGpu, lavapipe: bool) -> Result<String> {
    use ResourceState::{Common, UnorderedAccess};
    let limit = host.features().max_descriptor_heap_size;
    if limit < LARGE_SLOTS {
        return Ok(format!(
            "SKIPPED: large heap: the device's heap limit is {limit} slots, below {LARGE_SLOTS}"
        ));
    }
    let last = LARGE_SLOTS - 1;
    // (slot, source record): a written slot reads `0xA001 + 0x100 * record`.
    let written = [
        (0, 0),
        (999_999, 1),
        (1_000_000, 2),
        (last - 1, 3),
        (last, 4),
    ];
    // Unwritten slots, one past the heap and far past it read zero.
    let zero = [1, 1_000_001, last - 2, LARGE_SLOTS, LARGE_SLOTS + 1_000_000];
    let probes: Vec<u32> = written
        .iter()
        .map(|&(slot, _)| slot)
        .chain(zero.iter().copied())
        .collect();

    let (signature, compute) = indexed_pipeline(host)?;
    let direct = if lavapipe {
        Some(direct_read_pipeline(host, signature)?)
    } else {
        None
    };
    let src = source(host, 0xA000)?;
    let base = host.buffer_address(src)?;
    let heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        LARGE_SLOTS,
    ))?;
    for &(slot, record) in &written {
        let view = BufferView::raw(base + RECORD_BYTES * u64::from(record), RECORD_BYTES);
        host.write_descriptors(heap, slot, &[Descriptor::Buffer(view)])?;
        host.descriptors_written(DescriptorRange::new(heap, slot, 1));
    }
    let (out, out_bytes) = output(host, probes.len())?;
    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.bind_compute_pipeline(list, compute)?;
    host.set_descriptor_heaps(list, &[heap])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 2,
            address: host.buffer_address(out)?,
            size: out_bytes,
        },
    )?;
    host.barriers(list, &[Barrier::buffer(out, Common, UnorderedAccess)])?;
    for (position, &(slot, _)) in written.iter().enumerate() {
        host.set_root_constants(list, RootConstants::new(1, &[slot, position as u32]))?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    }
    if let Some(direct) = direct {
        host.bind_compute_pipeline(list, direct)?;
    }
    for (offset, &slot) in zero.iter().enumerate() {
        let position = written.len() + offset;
        host.set_root_constants(list, RootConstants::new(1, &[slot, position as u32]))?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    }
    host.end_command_list(list)?;
    run_list(host, list)?;

    let got = words(host, out, probes.len())?;
    let mut want: Vec<u32> = written
        .iter()
        .map(|&(_, record)| 0xA000 + 0x100 * record + 1)
        .collect();
    want.extend(zero.iter().map(|_| 0));
    ensure!(
        got == want,
        "large heap reads at slots {probes:?} gave {got:x?}, expected {want:x?}"
    );

    // One slot past the device's limit is still refused, whatever the size.
    refused(
        "a heap one slot past the limit",
        host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            limit + 1,
        ))
        .map(drop),
        GpuError::OutOfMemory,
    )?;
    host.wait_idle()?;
    host.destroy_command_list(list);
    if let Some(direct) = direct {
        host.destroy_compute_pipeline(direct);
    }
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(heap);
    for buffer in [out, src] {
        host.destroy_buffer(buffer);
    }
    Ok(format!(
        "large heap: {LARGE_SLOTS} slots ({} bytes, limit {limit}), records at slots {:?} read through a heap root: {got:x?}, a slot past the limit refused",
        u64::from(LARGE_SLOTS) * 32,
        written.map(|(slot, _)| slot),
    ))
}

/// `[ResourceHeap, Uav]` and a non-uniform index: `out[lane] =
/// record[lane & 7][lane]`.
fn waterfall(host: &dyn HostGpu) -> Result<String> {
    use ResourceState::{Common, UnorderedAccess};
    let mut code = vec![
        0xBE89_0380u32, // s_mov_b32 s9, 0
        0x3602_0087,    // v_and_b32 v1, 7, v0
        0x7E06_0280,    // v_mov_b32 v3, 0
        0x3408_0082,    // v_lshlrev_b32 v4, 2, v0
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec
        0x7E0C_0501,    // 5: v_readfirstlane_b32 s6, v1
        0x7D84_0206,    // v_cmp_eq_u32 vcc, s6, v1
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0x8F07_8506,    // s_lshl_b32 s7, s6, 5
    ];
    code.extend(s_load(2, 24, 8, 7, 0));
    code.extend(mubuf(0x0C, 3, 4, 24, 0, true));
    code.extend([
        0x89FE_0C7E, // s_xor_b64 exec, exec, s[12:13]
        0xBF89_FFF6, // s_cbranch_execnz -> 5
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ]);
    code.extend(mubuf(0x1C, 3, 4, 20, 0, true));
    code.push(0xBF81_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let block = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Descriptor],
        false,
    )?;
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (20, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (21, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (22, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (23, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let module = emit_compute_root(
        &program,
        &io_of(&program)?,
        &block,
        &bindings,
        [32, 1, 1],
        0,
    )?;
    ensure!(
        module.required_subgroup_size == Some(32),
        "the waterfall module reports {:?}, not a 32-lane wave",
        module.required_subgroup_size
    );
    let parameters = [RootParameter::ResourceHeap, uav_param()];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    // The device's own refusal of the exact wave width (a missing
    // `subgroupBroadcastDynamicId`, say) is a skip, as for the wave-state
    // demos; anything else is a failure.
    let compute = match pipeline(host, signature, &module.words, Some(32)) {
        Ok(compute) => compute,
        Err(GpuError::Unsupported(what)) => {
            host.destroy_root_signature(signature);
            return Ok(format!(
                "SKIPPED: waterfall: the host refuses the module: {what}"
            ));
        }
        Err(error) => return Err(error.into()),
    };
    let src = source(host, 0xA000)?;
    let heap = view_heap(host, src)?;
    let (out, out_bytes) = output(host, 32)?;
    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.bind_compute_pipeline(list, compute)?;
    host.set_descriptor_heaps(list, &[heap])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: host.buffer_address(out)?,
            size: out_bytes,
        },
    )?;
    host.barriers(list, &[Barrier::buffer(out, Common, UnorderedAccess)])?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.end_command_list(list)?;
    run_list(host, list)?;
    let got = words(host, out, 32)?;
    let want: Vec<u32> = (0..32u32)
        .map(|lane| 0xA000 + 0x100 * (lane & 7) + lane)
        .collect();
    ensure!(got == want, "waterfall gave {got:x?}, expected {want:x?}");
    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(heap);
    for buffer in [out, src] {
        host.destroy_buffer(buffer);
    }
    Ok("waterfall: 32 lanes of 8 records each read their own".to_string())
}

/// Slot 0 of RFC 0005's set with no descriptor written for it.
fn sentinels(host: &dyn HostGpu) -> Result<String> {
    use ResourceState::{Common, UnorderedAccess};
    // `[ResourceHeap, SamplerHeap, Uav]`: a T# from an unwritten resource
    // slot and an S# from an unwritten sampler slot are all zero.
    let mut code = vec![
        0xBE89_0380u32, // s_mov_b32 s9, 0
        0xBE8B_0380,    // s_mov_b32 s11, 0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E06_0280,    // v_mov_b32 v3, 0
    ];
    code.extend(s_load(3, 24, 8, NULL, 9 * 32)); // s_load_dwordx8: the T#
    code.extend(s_load(2, 32, 10, NULL, 16)); // s_load_dwordx4: the S#
    code.extend(mimg(0, 0xF, 4, 2, 24, 0)); // image_load v[4:7], v[2:3], s[24:31]
    code.extend(mimg(0x20, 0xF, 8, 2, 24, 32)); // image_sample v[8:11], v[2:3], s[24:31], s[32:35]
    for (i, v) in (4..12).enumerate() {
        code.extend(mubuf(0x1C, v, 0, 40, 4 * i as u16, false));
    }
    code.push(0xBF81_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 48)?;
    let block = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Descriptor,
        ],
        false,
    )?;
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
        (40, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let module = emit_compute_root(&program, &io_of(&program)?, &block, &bindings, [1, 1, 1], 0)?;
    let parameters = [
        RootParameter::ResourceHeap,
        RootParameter::SamplerHeap,
        uav_param(),
    ];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let compute = match pipeline(host, signature, &module.words, None) {
        Ok(compute) => compute,
        Err(GpuError::Unsupported("texture binding features")) => {
            host.destroy_root_signature(signature);
            return Ok(
                "SKIPPED: slot 0 sentinels: device lacks RFC 0005's texture binding features"
                    .to_string(),
            );
        }
        Err(error) => return Err(error.into()),
    };
    let resources = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        SLOTS,
    ))?;
    let samplers =
        host.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))?;
    let (out, out_bytes) = output(host, 8)?;
    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.bind_compute_pipeline(list, compute)?;
    host.set_descriptor_heaps(list, &[resources, samplers])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 2,
            address: host.buffer_address(out)?,
            size: out_bytes,
        },
    )?;
    host.barriers(list, &[Barrier::buffer(out, Common, UnorderedAccess)])?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.end_command_list(list)?;
    run_list(host, list)?;
    let got = words(host, out, 8)?;
    ensure!(
        got == [0; 8],
        "the sampled sentinel read {got:x?}, expected the black texel from image_load and image_sample"
    );
    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(samplers);
    host.destroy_descriptor_heap(resources);
    host.destroy_buffer(out);

    let storage = storage_sentinel(host)?;
    Ok(format!(
        "slot 0: image_load and image_sample of a zero T#/S# read (0, 0, 0, 0), {storage}"
    ))
}

/// `OpImageRead` of slot 0 of binding 2, written to the address in two root
/// constants.
fn storage_sentinel(host: &dyn HostGpu) -> Result<String> {
    use ResourceState::{Common, UnorderedAccess};
    let module = storage_module();
    let parameters = [constants_param(2)];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let compute = pipeline(host, signature, &module, None)?;
    let (out, _) = output(host, 4)?;
    let address = host.buffer_address(out)?;
    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.bind_compute_pipeline(list, compute)?;
    host.set_root_constants(
        list,
        RootConstants::new(0, &[address as u32, (address >> 32) as u32]),
    )?;
    host.barriers(list, &[Barrier::buffer(out, Common, UnorderedAccess)])?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.end_command_list(list)?;
    run_list(host, list)?;
    let got = words(host, out, 4)?;
    ensure!(
        got == [0; 4],
        "the storage sentinel read {got:x?}, expected (0, 0, 0, 0)"
    );
    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(signature);
    host.destroy_buffer(out);
    Ok("OpImageRead of the storage sentinel reads (0, 0, 0, 0)".to_string())
}

struct Writer {
    words: Vec<u32>,
    next_id: u32,
}

impl Writer {
    fn id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.words
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        self.words.extend_from_slice(operands);
    }
}

fn string_words(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A compute module that reads texel (0, 0) of slot 0 of the storage-image
/// array (set 0, binding 2, `Rgba8`) and stores its four components as bits
/// to the 64-bit address in push-constant words 0 and 1.
fn storage_module() -> Vec<u32> {
    let mut w = Writer {
        words: vec![0x0723_0203, 0x0001_0600, 0, 0, 0],
        next_id: 1,
    };
    for capability in [1, 11, 5302, 5347] {
        // Shader, Int64, RuntimeDescriptorArray, PhysicalStorageBufferAddresses
        w.op(17, &[capability]);
    }
    w.op(10, &string_words("SPV_KHR_physical_storage_buffer"));
    w.op(14, &[5348, 1]);
    let (main, push, images) = (w.id(), w.id(), w.id());
    let mut entry = vec![5, main];
    entry.extend(string_words("main"));
    entry.extend([push, images]);
    w.op(15, &entry);
    w.op(16, &[main, 17, 1, 1, 1]);
    let block = w.id();
    w.op(71, &[block, 2]);
    w.op(72, &[block, 0, 35, 0]);
    w.op(72, &[block, 1, 35, 4]);
    w.op(71, &[images, 34, 0]);
    w.op(71, &[images, 33, 2]);
    let (void, function, uint, ulong, float) = (w.id(), w.id(), w.id(), w.id(), w.id());
    let (uvec2, vec4) = (w.id(), w.id());
    w.op(19, &[void]);
    w.op(33, &[function, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(21, &[ulong, 64, 0]);
    w.op(22, &[float, 32]);
    w.op(23, &[uvec2, uint, 2]);
    w.op(23, &[vec4, float, 4]);
    w.op(30, &[block, uint, uint]);
    let (push_pointer, u32_push) = (w.id(), w.id());
    w.op(32, &[push_pointer, 9, block]);
    w.op(59, &[push_pointer, push, 9]);
    w.op(32, &[u32_push, 9, uint]);
    let (image, array, array_pointer, element_pointer, psb) =
        (w.id(), w.id(), w.id(), w.id(), w.id());
    // OpTypeImage float 2D, not depth, not arrayed, single-sampled, storage, Rgba8.
    w.op(25, &[image, float, 1, 0, 0, 0, 2, 4]);
    w.op(29, &[array, image]);
    w.op(32, &[array_pointer, 0, array]);
    w.op(59, &[array_pointer, images, 0]);
    w.op(32, &[element_pointer, 0, image]);
    w.op(32, &[psb, 5349, uint]);
    let (c0, c1) = (w.id(), w.id());
    w.op(43, &[uint, c0, 0]);
    w.op(43, &[uint, c1, 1]);
    let coord = w.id();
    w.op(44, &[uvec2, coord, c0, c0]);
    let offsets: Vec<u32> = (1..4).map(|_| w.id()).collect();
    for (k, id) in offsets.iter().enumerate() {
        w.op(43, &[ulong, *id, 4 * (k as u32 + 1), 0]);
    }
    w.op(54, &[void, main, 0, function]);
    let label = w.id();
    w.op(248, &[label]);
    let (lo_pointer, hi_pointer, lo, hi, pair, address) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(65, &[u32_push, lo_pointer, push, c0]);
    w.op(65, &[u32_push, hi_pointer, push, c1]);
    w.op(61, &[uint, lo, lo_pointer]);
    w.op(61, &[uint, hi, hi_pointer]);
    w.op(80, &[uvec2, pair, lo, hi]);
    w.op(124, &[ulong, address, pair]);
    let (element, texture, texel) = (w.id(), w.id(), w.id());
    w.op(65, &[element_pointer, element, images, c0]);
    w.op(61, &[image, texture, element]);
    w.op(98, &[vec4, texel, texture, coord]);
    for k in 0..4u32 {
        let (component, bits, at, pointer) = (w.id(), w.id(), w.id(), w.id());
        w.op(81, &[float, component, texel, k]);
        w.op(124, &[uint, bits, component]);
        let target = if k == 0 {
            address
        } else {
            w.op(128, &[ulong, at, address, offsets[k as usize - 1]]);
            at
        };
        w.op(120, &[psb, pointer, target]);
        w.op(62, &[pointer, bits, 2, 4]);
    }
    w.op(253, &[]);
    w.op(56, &[]);
    w.words[3] = w.next_id;
    w.words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_lavapipe_names() {
        assert!(is_lavapipe("llvmpipe (LLVM 20.1.2, 256 bits)"));
        assert!(is_lavapipe("Lavapipe Software Rasterizer"));
        assert!(!is_lavapipe("NVIDIA GeForce RTX 4090"));
        assert!(!is_lavapipe("AMD Radeon RX 7900 XTX"));
    }

    #[test]
    fn direct_read_module_emits_spirv() {
        let words = direct_read_words().expect("direct_read_words builds and emits SPIR-V");
        assert!(words.len() > 5);
        assert_eq!(words[0], 0x0723_0203);
    }
}
