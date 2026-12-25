//! RFC 0013 G1, `smem --heap`: `s_load_dword{,x2,x4,x8,x16}` through a
//! descriptor-heap root, bounds-checked per dword against the heap's size.
//!
//! The heap is a plain 256-byte buffer of eight 32-byte records where record
//! `i` dword `j` is `0xA000 + 16 * i + j`; the root block's heap field is a
//! V#-shaped `uvec4` the host fills by hand (address, size in bytes). The
//! console program loads through the heap pointer with an index it takes from a
//! root constant:
//!
//! ```text
//!   s_mov_b32 s9, 0                                  ; one-SGPR form only
//!   s_load_dwordx4 s[32:35], s[8:9], s48             ; record 3: soffset 96
//!   s_load_dwordx8 s[32:39], s[8:9], s49             ; the last record
//!   s_load_dwordx16 s[32:47], s[8:9], s50            ; straddles the end
//!   s_load_dwordx4 s[32:35], s[8:9], s51 offset:-4   ; a negative immediate
//!   ...
//!   v_mov_b32 v0, 4*i ; v_mov_b32 v1, s(32+j) ; global_store_dword v0, v1, s[20:21]
//!   s_endpgm
//! ```
//!
//! Every read is run in both forms of RFC 0013 section 6.3 (one SGPR, and two)
//! against five heap fields: the whole heap (256 bytes), size 0, 100 bytes
//! (not a multiple of four), `{base=0, size=0}`, and `{base=0, size=256}`. The
//! readback is compared with a CPU model of the rule written here independently
//! of the emitter: dword `i` of a read at `offset` is the heap's word when the
//! base is non-zero and its four bytes end inside the size, and zero otherwise
//! (also for every dword of a negative immediate). The cases include the byte
//! offset `0xFFFF_FFE0` (index `0x07FF_FFFF`), about 4 GiB past the base, and
//! zero bases, which no module may dereference: a wave-uniform outer branch
//! skips the load when `base == 0 || size < 4`, and the per-dword bounds/wrap
//! guard inside stays branchless via a safe-address select back to the heap
//! base.

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gfx10_spv::spirv::{
    emit_compute_root, HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding,
};

const HEAP_BYTES: u32 = 256;
const FILL: u32 = 0xDEAD_BEEF;
/// First SGPR of the load destination; `s48..` hold the root constants.
const DEST: u32 = 32;
const CONSTANTS: u32 = 48;
const NULL: u32 = gfx10_spv::gfx10::NULL as u32;

/// One load: AMD's `s_load_dword*` opcode, its dword count, the signed
/// immediate and the register offset (a root constant), if any.
struct Case {
    what: &'static str,
    op: u32,
    dwords: usize,
    imm: i32,
    soffset: Option<u32>,
}

const fn case(what: &'static str, dwords: usize, imm: i32, soffset: Option<u32>) -> Case {
    let op = match dwords {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 4,
    };
    Case {
        what,
        op,
        dwords,
        imm,
        soffset,
    }
}

fn cases() -> Vec<Case> {
    vec![
        case("index 3 x4", 4, 0, Some(3 * 32)),
        case("index 7 x8 (the last record)", 8, 0, Some(7 * 32)),
        case("index 7 x16 (straddles the end)", 16, 0, Some(7 * 32)),
        case("index 8", 4, 0, Some(8 * 32)),
        case("index 1000", 4, 0, Some(1000 * 32)),
        case("index 0x07FF_FFFF", 4, 0, Some(0x07FF_FFFF * 32)),
        case("-4 + soffset 0", 4, -4, Some(0)),
        case("-4 + soffset 4", 4, -4, Some(4)),
        case("-4 + soffset 8", 4, -4, Some(8)),
        case("-4 + soffset 256", 4, -4, Some(256)),
        case("-2^20 + soffset 0", 4, -(1 << 20), Some(0)),
        case("soffset 0x42 (low bits ignored)", 4, 0, Some(0x42)),
        case("immediate 32", 4, 32, None),
        case("immediate 28 + soffset 4", 4, 28, Some(4)),
        case("x1 at the last dword", 1, 252, None),
        case("x2 straddling the last dword", 2, 252, None),
        case(
            "immediate 0xFFFFC + soffset 0xFFFFFFFC",
            4,
            0xF_FFFC,
            Some(0xFFFF_FFFC),
        ),
    ]
}

fn heap_word(dword: u32) -> u32 {
    0xA000 + 16 * (dword / 8) + dword % 8
}

/// The rule of RFC 0013 section 7.2, stated per dword against the size.
fn model(case: &Case, size: u32) -> Vec<u32> {
    (0..case.dwords as u64)
        .map(|i| {
            if case.imm < 0 {
                return 0;
            }
            let offset =
                u64::from((case.imm as u32) & !3) + u64::from(case.soffset.unwrap_or(0) & !3);
            let at = offset + 4 * i;
            if at + 4 <= u64::from(size) {
                heap_word((at / 4) as u32)
            } else {
                0
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Ptr32,
    LoHi,
}

fn program(form: Form, cases: &[Case]) -> Vec<u32> {
    let mut words = Vec::new();
    if form == Form::Ptr32 {
        words.push(0xBE80_0380 | (9 << 16)); // s_mov_b32 s9, 0
    }
    let mut constant = 0;
    let mut out = 0u32;
    for case in cases {
        let register = match case.soffset {
            Some(_) => {
                constant += 1;
                CONSTANTS + constant - 1
            }
            None => NULL,
        };
        // s_load_dword* s[32:..], s[8:9], <soffset> offset:imm
        words.push(0xF400_0000 | (case.op << 18) | (DEST << 6) | (8 >> 1));
        words.push((register << 25) | ((case.imm as u32) & 0x001F_FFFF));
        for j in 0..case.dwords as u32 {
            words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * out)
            words.push(4 * out);
            words.push(0x7E02_0200 | (DEST + j)); // v_mov_b32 v1, s(32 + j)
            words.push(0xDC70_8000); // global_store_dword v0, v1, s[20:21]
            words.push((20 << 16) | (1 << 8));
            out += 1;
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    words
}

pub fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    let mem = unsafe {
        context
            .instance
            .get_physical_device_memory_properties(context.pd)
    };
    let allocator = Allocator::new(
        context.device.clone(),
        mem,
        context.limits.buffer_image_granularity as u64,
    );
    let mut frames = Frames::new(device, context.family, 2)?;

    let cases = cases();
    let out_words: usize = cases.iter().map(|case| case.dwords).sum();
    let constants: Vec<u32> = cases.iter().filter_map(|case| case.soffset).collect();

    let heap = allocator.create_buffer(
        u64::from(HEAP_BYTES),
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    let heap_bytes: Vec<u8> = (0..HEAP_BYTES / 4)
        .flat_map(|dword| heap_word(dword).to_ne_bytes())
        .collect();
    unsafe { heap.allocation.write(&heap_bytes) }
        .ok_or_else(|| anyhow!("heap buffer is not mapped"))?;
    let output = allocator.create_buffer(
        out_words as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        out_words as u64 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    // [heap field: 4 dwords][constants][out table: 2 dwords, even].
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(constants.len() as u32),
            RootShape::Table(1),
        ],
        false,
    )?;
    let table_at = match root.fields[2] {
        gfx10_spv::spirv::RootField::Table { at, .. } => at as usize,
        _ => return Err(anyhow!("unexpected root layout")),
    };
    let push_words = root.dwords as usize;

    let mut checked = 0usize;
    let mut summary = Vec::new();
    for form in [Form::Ptr32, Form::LoHi] {
        let mut bindings: Vec<(u8, SgprBinding)> = (0..constants.len() as u32)
            .map(|k| {
                (
                    (CONSTANTS + k) as u8,
                    SgprBinding::Constant { field: 1, dword: k },
                )
            })
            .collect();
        bindings.push((20, SgprBinding::TableLo { field: 2, range: 0 }));
        bindings.push((21, SgprBinding::TableHi { field: 2, range: 0 }));
        match form {
            Form::Ptr32 => bindings.push((8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))),
            Form::LoHi => {
                bindings.push((8, SgprBinding::Heap(HeapBinding::Lo { field: 0 })));
                bindings.push((9, SgprBinding::Heap(HeapBinding::Hi { field: 0 })));
            }
        }
        let words = program(form, &cases);
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let ir = gfx10_spv::ir::build(&code, false, 2)?;
        let io = gfx10_spv::io::Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let spirv = emit_compute_root(&ir, &io, &root, &bindings, [1, 1, 1], 0)?;
        let pipeline = ComputePipeline::new(
            context,
            None,
            &spirv.words,
            4 * push_words as u32,
            context.limits.max_push_constants_size,
            spirv.required_subgroup_size,
            spirv.lds_array_bytes,
            false,
        )?;

        let fields = [
            ("size 256", heap.address, HEAP_BYTES),
            ("size 0", heap.address, 0),
            ("size 100", heap.address, 100),
            ("base 0, size 0", 0u64, 0),
            ("base 0, size 256", 0u64, HEAP_BYTES),
        ];
        for (field_label, base, size) in fields {
            let mut push = vec![0u32; push_words];
            push[0] = base as u32;
            push[1] = (base >> 32) as u32;
            push[2] = size;
            for (k, value) in constants.iter().enumerate() {
                push[4 + k] = *value;
            }
            push[table_at] = output.address as u32;
            push[table_at + 1] = (output.address >> 32) as u32;
            let push_bytes: Vec<u8> = push.iter().flat_map(|word| word.to_ne_bytes()).collect();

            let frame = frames.begin(device)?;
            let cmd = frame.cmd;
            unsafe {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&[barrier(
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    )]),
                );
                device.cmd_fill_buffer(cmd, output.buffer, 0, vk::WHOLE_SIZE, FILL);
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&[barrier(
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                    )]),
                );
            }
            pipeline.bind_only(device, cmd, &push_bytes)?;
            unsafe {
                device.cmd_dispatch(cmd, 1, 1, 1);
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&[
                        barrier(
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_WRITE,
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_READ,
                        ),
                        barrier(
                            vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                            vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_WRITE,
                        ),
                    ]),
                );
                device.cmd_copy_buffer(
                    cmd,
                    output.buffer,
                    readback.buffer,
                    &[vk::BufferCopy::default().size(out_words as u64 * 4)],
                );
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&[barrier(
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::HOST,
                        vk::AccessFlags2::HOST_READ,
                    )]),
                );
            }
            let value = frames.submit(device, context.queue, &[], &[])?;
            frames.timeline().wait(device, value)?;

            let bytes = unsafe { readback.allocation.read(out_words * 4) }
                .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
            let got: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            let mut at = 0;
            for case in &cases {
                let expected = if base == 0 {
                    vec![0; case.dwords]
                } else {
                    model(case, size)
                };
                let slice = &got[at..at + case.dwords];
                if slice != expected.as_slice() {
                    return Err(anyhow!(
                        "{form:?}, field {field_label}, {}: read {slice:x?}, expected {expected:x?}",
                        case.what
                    ));
                }
                at += case.dwords;
                checked += 1;
            }
            if base != 0 && size == HEAP_BYTES && form == Form::Ptr32 {
                summary = got.clone();
            }
        }
        pipeline.destroy(device);
    }

    // The first loads, as the demo prints them: record 3, the last record and
    // the straddle (eight dwords, then eight zeros).
    println!(
        "device: {} | smem --heap: {checked} reads (2 forms x 5 fields x {} cases) match the model; \
         index 3 x4 {:x?}, index 7 x8 {:x?}, index 7 x16 {:x?}, index 8 {:x?}, index 0x07FF_FFFF {:x?}",
        context.name,
        cases.len(),
        &summary[0..4],
        &summary[4..12],
        &summary[12..28],
        &summary[28..32],
        &summary[32..36],
    );

    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(heap);
    frames.destroy(device);
    Ok(())
}
