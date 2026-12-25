//! Unit and interpreter tests for explicit opt-in
//! `BvhMode::{Refuse, StubMiss, Software}` lowering of
//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.

use super::*;
use crate::io::{Input, Io};
use crate::ir::Reg;
use std::collections::{BTreeMap, HashMap};

const SENTINELS: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
const BVH_OP: u32 = 0xE6;
const BVH64_OP: u32 = 0xE7;
const GLOBAL_BASE: u64 = 0x0000_0001_0000_1000;
const TSHARP_ADDR: u64 = 0x0000_0002_0000_2000;

/// Word-for-word mirror of `BVH_STUB_WORDS` in
/// `crates/gantry-host/src/bin/texload/bvh_stub.rs`; change both.
const BVH_STUB_WORDS: [u32; 35] = [
    0xF428_0202,
    0xFA00_0000, // s_buffer_load_dwordx4 s[8:11], s[4:7], null
    0x7E02_0300, // v_mov_b32 v1, v0
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E06_0280, // v_mov_b32 v3, 0
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_0280, // v_mov_b32 v5, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_0280, // v_mov_b32 v7, 0
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_0280, // v_mov_b32 v9, 0
    0x7E14_0280, // v_mov_b32 v10, 0
    0x7E16_0280, // v_mov_b32 v11, 0
    0xF198_9F01,
    0x0002_0C01, // image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128
    0x7E20_02FF,
    SENTINELS[0], // v_mov_b32 v16, 0x1111_1111
    0x7E22_02FF,
    SENTINELS[1], // v_mov_b32 v17, 0x2222_2222
    0x7E24_02FF,
    SENTINELS[2], // v_mov_b32 v18, 0x3333_3333
    0x7E26_02FF,
    SENTINELS[3], // v_mov_b32 v19, 0x4444_4444
    0xBE8C_047E,  // s_mov_b64 s[12:13], exec
    0x3628_0081,  // v_and_b32 v20, 1, v0
    0x7DA4_2880,  // v_cmpx_eq_u32 0, v20
    0xF19C_9F01,
    0x4002_1001, // image_bvh64_intersect_ray v[16:19], v[1:9], s[8:11] dmask:0xf unorm r128 a16
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x342A_0085, // v_lshlrev_b32 v21, 5, v0
    0xE078_1000,
    0x7D00_0C15, // buffer_store_dwordx4 v[12:15], v21, s[0:3], null offen
    0xE078_1010,
    0x7D00_1015, // buffer_store_dwordx4 v[16:19], v21, s[0:3], null offen offset:16
    0xBF81_0000, // s_endpgm
];

fn build(words: &[u32]) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ir::build(&code, false, 32).expect("decode")
}

fn no_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn tid_io(program: &Program) -> Io {
    let tid = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, val)| *val)
        .expect("v0 input");
    Io {
        inputs: vec![(tid, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn mimg_bvh_raw(
    op: u32,
    nsize: u32,
    dim: u32,
    dmask: u32,
    unorm: bool,
    r128: bool,
    tfe: bool,
    lwe: bool,
    a16: bool,
    d16: bool,
    vdata: u32,
    vaddr0: u32,
    srsrc: u32,
    extra: &[u32],
) -> Vec<u32> {
    let w0 = 0xF000_0000
        | ((op & 0x7F) << 18)
        | (u32::from(lwe) << 17)
        | (u32::from(tfe) << 16)
        | (u32::from(r128) << 15)
        | (u32::from(unorm) << 12)
        | ((dmask & 0xF) << 8)
        | ((dim & 7) << 3)
        | ((nsize & 3) << 1)
        | ((op >> 7) & 1);
    let w1 = (u32::from(d16) << 31)
        | (u32::from(a16) << 30)
        | ((srsrc >> 2) << 16)
        | (vdata << 8)
        | vaddr0;
    let mut out = vec![w0, w1];
    out.extend_from_slice(extra);
    out
}

fn mimg_bvh(op: u32, vdata: u32, vaddr: u32, srsrc: u32, a16: bool) -> Vec<u32> {
    mimg_bvh_raw(
        op,
        0,
        0,
        0xF,
        true,
        true,
        false,
        false,
        a16,
        false,
        vdata,
        vaddr,
        srsrc,
        &[],
    )
}

fn init_tsharp_s4_to_7(words: &mut Vec<u32>, tsharp: [u32; 4]) {
    for (i, word) in tsharp.into_iter().enumerate() {
        let s = 4 + i as u32;
        words.push(0xBE80_03FF | (s << 16)); // s_mov_b32 s, lit
        words.push(word);
    }
}

fn init_vgprs_zero(words: &mut Vec<u32>, start: u32, count: u32) {
    for reg in start..start + count {
        words.push(0x7E00_0280 | (reg << 17));
    }
}

fn global_store_x4(words: &mut Vec<u32>, vaddr: u32, vdata: u32) {
    for i in 0..4u32 {
        words.push(0xDC70_8000 | (4 * i));
        words.push(((vdata + i) << 8) | vaddr);
    }
}

fn stub_options() -> EmitOptions {
    EmitOptions::default().with_bvh_mode(BvhMode::StubMiss)
}

fn software_options(spec: BvhSpec) -> EmitOptions {
    EmitOptions::default().with_bvh_mode(BvhMode::Software(spec))
}

fn check_refusal(words: &[u32], options: EmitOptions, expected: &'static str) {
    let prog = build(words);
    match emit_compute_with_options(&prog, &no_io(), 0, [1, 1, 1], 0, options) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected),
        other => panic!("expected Unsupported({expected:?}), got {other:?}"),
    }
}

/// Synthetic non-empty placeholder `BvhSpec` for testing completeness and
/// BV1's fail-closed guarantee (contains no hardware node-layout constants).
fn nominal_complete_bvh_spec() -> BvhSpec {
    BvhSpec {
        granule_bytes: Some(1),
        pointer_base_relative: Some(true),
        type_mask: Some(1),
        type_shift: Some(0),
        box_node_type: Some(0),
        tri_node_type: Some(1),
        addr_shift: Some(0),
        index_shift: Some(0),
        empty_child: Some(u32::MAX),
        box_size: Some(1),
        box_child_offsets: Some([0, 4, 8, 12]),
        box_bounds_offsets: Some([16, 40, 64, 88]),
        box_bounds_bits: Some(32),
        tri_size: Some(1),
        tri_vertex_offsets: Some([0, 12, 24]),
        tri_id_offset: Some(36),
        miss_pointer: Some(u32::MAX),
        tie_rule: Some(0),
        unsorted_order: Some(0),
        grow_allowance_steps: Some(0),
        tri_formula: Some(0),
        invalid: Some([u32::MAX; 4]),
    }
}

fn dump(name: &str, words: &[u32]) {
    enum Seen {
        Fresh,
        Same,
        Different,
    }
    let seen = {
        static SEEN: std::sync::Mutex<BTreeMap<String, Vec<u32>>> =
            std::sync::Mutex::new(BTreeMap::new());
        let mut seen = SEEN.lock().expect("dump seen");
        match seen.get(name) {
            Some(previous) if previous.as_slice() == words => Seen::Same,
            Some(_) => Seen::Different,
            None => {
                seen.insert(name.to_string(), words.to_vec());
                Seen::Fresh
            }
        }
    };
    match seen {
        Seen::Same => return,
        Seen::Different => panic!(
            "SPIR-V dump name `bvh_{name}.spv` written twice with different modules in one process"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("bvh_{name}.spv"));
    std::fs::write(&path, bytes).expect("dump module");
    let output = match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("{name}: cannot run spirv-val: {error}"),
    };
    assert!(
        output.status.success(),
        "{name}: spirv-val rejected the module:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[derive(Clone, Debug)]
enum Val {
    Bool(bool),
    Bits(u64, u32),
    Comp(Vec<Val>),
    Ptr(Ptr),
}

impl Val {
    fn u32(&self) -> u32 {
        match self {
            Val::Bits(v, 32) => *v as u32,
            other => panic!("expected u32, got {other:?}"),
        }
    }

    fn u64(&self) -> u64 {
        match self {
            Val::Bits(v, _) => *v,
            other => panic!("expected u64, got {other:?}"),
        }
    }

    fn bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            other => panic!("expected bool, got {other:?}"),
        }
    }
}

#[derive(Clone, Debug)]
enum Ptr {
    Push(Vec<u32>),
    Input(u32),
    Phys(u64),
}

#[derive(Clone, Debug)]
enum Type {
    Void,
    Bool,
    Int(u32),
    Float,
    Vector(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32, u32),
    Other,
}

struct Env {
    push: Vec<u32>,
    tid: [u32; 3],
    memory: BTreeMap<u64, u32>,
}

fn default_val(ty: &Type, types: &HashMap<u32, Type>) -> Val {
    match ty {
        Type::Bool => Val::Bool(false),
        Type::Int(w) => Val::Bits(0, *w),
        Type::Float => Val::Bits(0, 32),
        Type::Vector(elem, n) => Val::Comp(vec![default_val(&types[elem], types); *n as usize]),
        _ => Val::Bits(0, 32),
    }
}

fn run_spirv(words: &[u32], env: &mut Env) {
    assert_eq!(words[0], 0x0723_0203);
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        insts.push((words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
        at += count;
    }
    let mut types = HashMap::new();
    let mut globals = HashMap::new();
    let mut builtins = HashMap::new();
    let mut member_offsets = HashMap::new();
    let mut functions = HashMap::new();
    let mut push_struct = None;
    let mut entry = 0u32;
    for (idx, (op, a)) in insts.iter().enumerate() {
        match *op {
            15 => entry = a[1],
            19 => _ = types.insert(a[0], Type::Void),
            20 => _ = types.insert(a[0], Type::Bool),
            21 => _ = types.insert(a[0], Type::Int(a[1])),
            22 => _ = types.insert(a[0], Type::Float),
            23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
            30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
            32 => _ = types.insert(a[0], Type::Pointer(a[1], a[2])),
            33 | 28 | 29 => _ = types.insert(a[0], Type::Other),
            1 => _ = globals.insert(a[1], default_val(&types[&a[0]], &types)),
            41 => _ = globals.insert(a[1], Val::Bool(true)),
            42 => _ = globals.insert(a[1], Val::Bool(false)),
            43 => {
                let v = match types[&a[0]] {
                    Type::Int(64) => Val::Bits(u64::from(a[2]) | (u64::from(a[3]) << 32), 64),
                    _ => Val::Bits(u64::from(a[2]), 32),
                };
                globals.insert(a[1], v);
            }
            44 => {
                let elems = a[2..].iter().map(|id| globals[id].clone()).collect();
                globals.insert(a[1], Val::Comp(elems));
            }
            71 => {
                if a[1] == 11 {
                    builtins.insert(a[0], a[2]);
                }
            }
            72 => {
                if a[2] == 35 {
                    member_offsets.insert((a[0], a[1]), a[3]);
                }
            }
            59 => {
                let val = match a[2] {
                    9 => {
                        let Type::Pointer(9, st) = types[&a[0]] else {
                            panic!("push pointer");
                        };
                        push_struct = Some(st);
                        Val::Ptr(Ptr::Push(Vec::new()))
                    }
                    1 => Val::Ptr(Ptr::Input(a[1])),
                    _ => panic!("unsupported storage class {}", a[2]),
                };
                globals.insert(a[1], val);
            }
            54 => _ = functions.insert(a[1], idx),
            _ => {}
        }
    }
    exec_fn(
        entry,
        &[],
        &insts,
        &types,
        &globals,
        &builtins,
        &member_offsets,
        push_struct.unwrap_or(0),
        &functions,
        env,
    );
}

#[allow(clippy::too_many_arguments)]
fn exec_fn(
    fn_id: u32,
    args: &[Val],
    insts: &[(u32, Vec<u32>)],
    types: &HashMap<u32, Type>,
    globals: &HashMap<u32, Val>,
    builtins: &HashMap<u32, u32>,
    member_offsets: &HashMap<(u32, u32), u32>,
    push_struct: u32,
    functions: &HashMap<u32, usize>,
    env: &mut Env,
) -> Option<Val> {
    let start = functions[&fn_id];
    let mut regs = globals.clone();
    let mut pc = start + 1;
    let mut arg_idx = 0;
    while insts[pc].0 == 55 {
        regs.insert(insts[pc].1[1], args[arg_idx].clone());
        arg_idx += 1;
        pc += 1;
    }
    let mut blocks = HashMap::new();
    let mut scan = pc;
    while insts[scan].0 != 56 {
        if insts[scan].0 == 248 {
            blocks.insert(insts[scan].1[0], scan);
        }
        scan += 1;
    }
    let mut prev_block = 0u32;
    let _ = prev_block;
    let mut cur_block = insts[pc].1[0];
    pc += 1;

    loop {
        let (op, a) = &insts[pc];
        match *op {
            1 => _ = regs.insert(a[1], default_val(&types[&a[0]], types)),
            12 => match a[3] {
                38 => {
                    let v = regs[&a[4]].u32().min(regs[&a[5]].u32());
                    regs.insert(a[1], Val::Bits(u64::from(v), 32));
                }
                41 => {
                    let v = regs[&a[4]].u32().max(regs[&a[5]].u32());
                    regs.insert(a[1], Val::Bits(u64::from(v), 32));
                }
                other => panic!("unsupported GLSL ext inst {other}"),
            },
            57 => {
                let call_args: Vec<Val> = a[3..].iter().map(|id| regs[id].clone()).collect();
                if let Some(ret) = exec_fn(
                    a[2],
                    &call_args,
                    insts,
                    types,
                    globals,
                    builtins,
                    member_offsets,
                    push_struct,
                    functions,
                    env,
                ) {
                    regs.insert(a[1], ret);
                }
            }
            61 => {
                let Val::Ptr(ptr) = &regs[&a[2]] else {
                    panic!("load non-ptr");
                };
                let v = match ptr {
                    Ptr::Input(var) => {
                        assert_eq!(builtins.get(var), Some(&27));
                        Val::Comp(
                            env.tid
                                .iter()
                                .map(|&c| Val::Bits(u64::from(c), 32))
                                .collect(),
                        )
                    }
                    Ptr::Push(path) => {
                        let base = member_offsets[&(push_struct, path[0])] / 4;
                        let dword = base + path.get(1).copied().unwrap_or(0);
                        match types[&a[0]] {
                            Type::Vector(_, n) => Val::Comp(
                                (0..n)
                                    .map(|i| {
                                        Val::Bits(u64::from(env.push[(dword + i) as usize]), 32)
                                    })
                                    .collect(),
                            ),
                            _ => Val::Bits(u64::from(env.push[dword as usize]), 32),
                        }
                    }
                    Ptr::Phys(addr) => {
                        let word = env.memory.get(addr).copied().unwrap_or(0);
                        Val::Bits(u64::from(word), 32)
                    }
                };
                regs.insert(a[1], v);
            }
            62 => {
                let Val::Ptr(Ptr::Phys(addr)) = regs[&a[0]] else {
                    panic!("store non-phys");
                };
                env.memory.insert(addr, regs[&a[1]].u32());
            }
            65 => {
                let Val::Ptr(Ptr::Push(mut path)) = regs[&a[2]].clone() else {
                    panic!("access chain non-push");
                };
                for idx_id in &a[3..] {
                    path.push(regs[idx_id].u32());
                }
                regs.insert(a[1], Val::Ptr(Ptr::Push(path)));
            }
            80 => {
                let elems = a[2..].iter().map(|id| regs[id].clone()).collect();
                regs.insert(a[1], Val::Comp(elems));
            }
            81 => {
                let Val::Comp(elems) = &regs[&a[2]] else {
                    panic!("extract non-comp");
                };
                regs.insert(a[1], elems[a[3] as usize].clone());
            }
            83 | 124 => _ = regs.insert(a[1], regs[&a[2]].clone()),
            113 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                regs.insert(a[1], Val::Bits(regs[&a[2]].u64() & mask, w));
            }
            114 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let v = regs[&a[2]].u32() as i32 as i64 as u64;
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                regs.insert(a[1], Val::Bits(v & mask, w));
            }
            120 => _ = regs.insert(a[1], Val::Ptr(Ptr::Phys(regs[&a[2]].u64()))),
            128 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let v = regs[&a[2]].u64().wrapping_add(regs[&a[3]].u64()) & mask;
                regs.insert(a[1], Val::Bits(v, w));
            }
            130 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let v = regs[&a[2]].u64().wrapping_sub(regs[&a[3]].u64()) & mask;
                regs.insert(a[1], Val::Bits(v, w));
            }
            132 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let v = regs[&a[2]].u64().wrapping_mul(regs[&a[3]].u64()) & mask;
                regs.insert(a[1], Val::Bits(v, w));
            }
            165 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() != regs[&a[3]].bool())),
            166 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() || regs[&a[3]].bool())),
            167 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() && regs[&a[3]].bool())),
            168 => _ = regs.insert(a[1], Val::Bool(!regs[&a[2]].bool())),
            169 => {
                let v = if regs[&a[2]].bool() {
                    regs[&a[3]].clone()
                } else {
                    regs[&a[4]].clone()
                };
                regs.insert(a[1], v);
            }
            170 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() == regs[&a[3]].u64())),
            171 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() != regs[&a[3]].u64())),
            172 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() > regs[&a[3]].u64())),
            174 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() >= regs[&a[3]].u64())),
            176 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() < regs[&a[3]].u64())),
            178 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u64() <= regs[&a[3]].u64())),
            194 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let s = regs[&a[3]].u32();
                let v = if s >= w {
                    0
                } else {
                    (regs[&a[2]].u64() >> s) & mask
                };
                regs.insert(a[1], Val::Bits(v, w));
            }
            195 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let s = regs[&a[3]].u32().min(w - 1);
                let v = if w == 64 {
                    ((regs[&a[2]].u64() as i64) >> s) as u64
                } else {
                    ((regs[&a[2]].u32() as i32) >> s) as u32 as u64
                };
                regs.insert(a[1], Val::Bits(v, w));
            }
            196 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let s = regs[&a[3]].u32();
                let v = if s >= w {
                    0
                } else {
                    (regs[&a[2]].u64() << s) & mask
                };
                regs.insert(a[1], Val::Bits(v, w));
            }
            197 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let v = regs[&a[2]].u64() | regs[&a[3]].u64();
                regs.insert(a[1], Val::Bits(v, w));
            }
            198 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let v = regs[&a[2]].u64() ^ regs[&a[3]].u64();
                regs.insert(a[1], Val::Bits(v, w));
            }
            199 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let v = regs[&a[2]].u64() & regs[&a[3]].u64();
                regs.insert(a[1], Val::Bits(v, w));
            }
            200 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                regs.insert(a[1], Val::Bits((!regs[&a[2]].u64()) & mask, w));
            }
            246 | 247 => {}
            339 => {
                // OpGroupNonUniformBallot %uvec4 %id %scope %pred
                let bit = u32::from(regs[&a[3]].bool());
                regs.insert(
                    a[1],
                    Val::Comp(vec![
                        Val::Bits(u64::from(bit), 32),
                        Val::Bits(0, 32),
                        Val::Bits(0, 32),
                        Val::Bits(0, 32),
                    ]),
                );
            }
            249 => {
                prev_block = cur_block;
                cur_block = a[0];
                pc = blocks[&cur_block] + 1;
                let mut phi_updates = Vec::new();
                while insts[pc].0 == 245 {
                    let (_, pa) = &insts[pc];
                    let val = pa[2..]
                        .chunks_exact(2)
                        .find(|c| c[1] == prev_block)
                        .map(|c| regs[&c[0]].clone())
                        .expect("phi predecessor");
                    phi_updates.push((pa[1], val));
                    pc += 1;
                }
                for (id, val) in phi_updates {
                    regs.insert(id, val);
                }
                continue;
            }
            250 => {
                let target = if regs[&a[0]].bool() { a[1] } else { a[2] };
                prev_block = cur_block;
                cur_block = target;
                pc = blocks[&cur_block] + 1;
                let mut phi_updates = Vec::new();
                while insts[pc].0 == 245 {
                    let (_, pa) = &insts[pc];
                    let val = pa[2..]
                        .chunks_exact(2)
                        .find(|c| c[1] == prev_block)
                        .map(|c| regs[&c[0]].clone())
                        .expect("phi predecessor");
                    phi_updates.push((pa[1], val));
                    pc += 1;
                }
                for (id, val) in phi_updates {
                    regs.insert(id, val);
                }
                continue;
            }
            253 => return None,
            254 => return Some(regs[&a[0]].clone()),
            other => panic!("unsupported SPIR-V opcode {other} in bvh test interpreter"),
        }
        pc += 1;
    }
}

fn run_compute(name: &str, words: &[u32], push: &[u32], lane: u32) -> BTreeMap<u64, u32> {
    let program = build(words);
    let module = emit_compute_with_options(
        &program,
        &tid_io(&program),
        push.len() as u32,
        [32, 1, 1],
        0,
        stub_options(),
    )
    .unwrap_or_else(|e| panic!("{name}: emit failed: {e:?}"));
    dump(name, &module.words);
    assert!(module.texture.is_none());
    let mut env = Env {
        push: push.to_vec(),
        tid: [lane, 0, 0],
        memory: BTreeMap::new(),
    };
    run_spirv(&module.words, &mut env);
    env.memory
}

#[test]
fn default_refuse_preserves_exact_opcode_names_across_stages_and_bad_flags() {
    for (op, expected_name) in [
        (BVH_OP, "image_bvh_intersect_ray"),
        (BVH64_OP, "image_bvh64_intersect_ray"),
    ] {
        // Both well-formed and malformed flags refuse by exact opcode name under Refuse.
        let mut good_words = Vec::new();
        init_tsharp_s4_to_7(&mut good_words, [0, 0, 0, 0x8000_0000]);
        init_vgprs_zero(&mut good_words, 1, 12);
        good_words.extend(mimg_bvh(op, 13, 1, 4, false));
        good_words.push(0xBF81_0000);
        let good = build(&good_words);

        let mut bad_words = Vec::new();
        init_tsharp_s4_to_7(&mut bad_words, [0, 0, 0, 0x4000_0000]);
        init_vgprs_zero(&mut bad_words, 1, 12);
        bad_words.extend(mimg_bvh_raw(
            op,
            0,
            2,
            0x7,
            false,
            false,
            true,
            true,
            false,
            true,
            13,
            1,
            4,
            &[],
        ));
        bad_words.push(0xBF81_0000);
        let bad = build(&bad_words);

        for prog in [&good, &bad] {
            assert_eq!(
                emit_compute(prog, &no_io(), 0, [1, 1, 1]).unwrap_err(),
                ShaderError::Unsupported {
                    offset: 80,
                    what: expected_name
                }
            );
            assert_eq!(
                emit_compute_with_lds(prog, &no_io(), 0, [1, 1, 1], 0).unwrap_err(),
                ShaderError::Unsupported {
                    offset: 80,
                    what: expected_name
                }
            );
            assert_eq!(
                emit_compute_with_options(prog, &no_io(), 0, [1, 1, 1], 0, EmitOptions::default())
                    .unwrap_err(),
                ShaderError::Unsupported {
                    offset: 80,
                    what: expected_name
                }
            );
        }

        let root = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
        let bindings: Vec<(u8, SgprBinding)> = (0..4)
            .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
            .collect();
        assert_eq!(
            emit_compute_root(&good, &no_io(), &root, &bindings, [1, 1, 1], 0).unwrap_err(),
            ShaderError::Unsupported {
                offset: 80,
                what: expected_name
            }
        );
        assert_eq!(
            emit_compute_root_with(
                &good,
                &no_io(),
                &root,
                &bindings,
                [1, 1, 1],
                0,
                EmitOptions::default(),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 80,
                what: expected_name
            }
        );

        let mut vs_words = good_words[..good_words.len() - 1].to_vec();
        vs_words.extend([0xF800_08CF, 0x0D0D_0D0D, 0xBF81_0000]); // exp pos0, done
        let vs_prog = build(&vs_words);
        assert_eq!(
            emit_vertex_root(
                &vs_prog,
                &no_io(),
                &root,
                &bindings,
                VertexOptions::default()
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 80,
                what: expected_name
            }
        );

        let mut fs_words = good_words[..good_words.len() - 1].to_vec();
        fs_words.extend([0xF800_080F, 0x0D0D_0D0D, 0xBF81_0000]); // exp mrt0, done
        let fs_prog = build(&fs_words);
        assert_eq!(
            emit_fragment_root(&fs_prog, &no_io(), &root, &bindings).unwrap_err(),
            ShaderError::Unsupported {
                offset: 80,
                what: expected_name
            }
        );

        let mesh_shape = MeshShape {
            group_size: 32,
            max_vertices: 3,
            max_primitives: 1,
            topology: MeshTopology::Triangles,
            lds_bytes: 0,
        };
        let mut mesh_words = vec![0xBE80_0380 | (124 << 16), 0xBF90_0009]; // m0 = 0; s_sendmsg 9
        mesh_words.extend_from_slice(&good_words[..good_words.len() - 1]);
        mesh_words.push(0xBF81_0000);
        let mesh_prog = build(&mesh_words);
        assert_eq!(
            emit_mesh_root(
                &mesh_prog,
                &no_io(),
                &root,
                &bindings,
                mesh_shape,
                MeshOptions::default(),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 88,
                what: expected_name
            }
        );
    }
}

#[test]
fn default_options_emit_identical_words_to_baseline_for_non_bvh_shaders() {
    let prog = super::constant_shader();
    let baseline = emit_compute(&prog, &no_io(), 0, [1, 1, 1]).expect("baseline");
    let with_opts =
        emit_compute_with_options(&prog, &no_io(), 0, [1, 1, 1], 0, EmitOptions::default())
            .expect("default options");
    assert_eq!(baseline, with_opts);
}

#[test]
fn stub_miss_emits_zero_rt_capabilities_extensions_or_texture_reflection() {
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, [0, 0, 0, 0x8000_0000]);
    init_vgprs_zero(&mut words, 1, 11);
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0xBF81_0000);
    let program = build(&words);
    let module = emit_compute_with_options(&program, &no_io(), 0, [1, 1, 1], 0, stub_options())
        .expect("stub");
    dump("bvh_stub_no_rt_caps", &module.words);

    assert!(module.texture.is_none());
    assert!(module.required_subgroup_size.is_none());

    let mut capabilities = Vec::new();
    let mut extensions = Vec::new();
    let mut at = 5;
    while at < module.words.len() {
        let count = (module.words[at] >> 16) as usize;
        let op = module.words[at] & 0xFFFF;
        match op {
            10 => {
                let bytes: Vec<u8> = module.words[at + 1..at + count]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .collect();
                extensions.push(String::from_utf8(bytes).expect("utf8 extension"));
            }
            17 => capabilities.push(module.words[at + 1]),
            _ => {}
        }
        at += count;
    }
    for ext in &extensions {
        assert!(
            !ext.contains("ray_tracing") && !ext.contains("ray_query"),
            "forbidden RT extension emitted: {extensions:?}"
        );
    }
    // ImageQuery (50), RayQueryKHR (4472), RayTracingKHR (4479),
    // ShaderNonUniform (5301), RuntimeDescriptorArray (5302).
    for forbidden in [50, 4472, 4479, 5301, 5302] {
        assert!(
            !capabilities.contains(&forbidden),
            "forbidden capability {forbidden} emitted: {capabilities:?}"
        );
    }
}

#[test]
fn stub_miss_all_four_sequential_and_nsa_forms_and_overlap_write_miss_sentinel() {
    let cases = [
        ("bvh_seq_32_a32", BVH_OP, false, false, 11u32, 16u32),
        ("bvh_seq_32_a16", BVH_OP, true, false, 8, 16),
        ("bvh_seq_64_a32", BVH64_OP, false, false, 12, 16),
        ("bvh_seq_64_a16", BVH64_OP, true, false, 9, 16),
        ("bvh_overlap_32_a32", BVH_OP, false, false, 11, 1),
    ];
    for (name, op, a16, _nsa, addr_dwords, vdst) in cases {
        let mut words = Vec::new();
        init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
        init_vgprs_zero(&mut words, 1, addr_dwords);
        words.extend(mimg_bvh(op, vdst, 1, 4, a16));
        words.push(0x7E00_0280); // v0 = 0
        global_store_x4(&mut words, 0, vdst);
        words.push(0xBF81_0000);

        let mem = run_compute(
            name,
            &words,
            &[GLOBAL_BASE as u32, (GLOBAL_BASE >> 32) as u32],
            0,
        );
        for i in 0..4u64 {
            assert_eq!(
                mem.get(&(GLOBAL_BASE + 4 * i)).copied(),
                Some(u32::MAX),
                "{name} dword {i}"
            );
        }
    }

    // NSA encodings for all 4 forms (explicit scattered VGPR slots).
    let nsa_cases = [
        ("bvh_nsa_32_a32", BVH_OP, false, 11usize),
        ("bvh_nsa_32_a16", BVH_OP, true, 8usize),
        ("bvh_nsa_64_a32", BVH64_OP, false, 12usize),
        ("bvh_nsa_64_a16", BVH64_OP, true, 9usize),
    ];
    for (name, op, a16, addr_dwords) in nsa_cases {
        // Map each address slot i to VGPR (2 + 2*i) for first slots, packing
        // into nsize extra dwords.
        let nsize = (addr_dwords - 1).div_ceil(4).min(3);
        let mut extra = vec![0u32; nsize];
        let vaddr0 = 2u32;
        let regs: Vec<u32> = (0..addr_dwords).map(|i| 2 + 2 * i as u32).collect();
        for (idx, &reg) in regs.iter().skip(1).enumerate() {
            let w_idx = idx / 4;
            let shift = 8 * (idx % 4);
            if w_idx < nsize {
                extra[w_idx] |= reg << shift;
            }
        }
        let max_reg = *regs.last().unwrap() + 1;
        let mut words = Vec::new();
        init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
        init_vgprs_zero(&mut words, 1, max_reg);
        words.extend(mimg_bvh_raw(
            op,
            nsize as u32,
            0,
            0xF,
            true,
            true,
            false,
            false,
            a16,
            false,
            26,
            vaddr0,
            4,
            &extra,
        ));
        words.push(0x7E00_0280); // v0 = 0
        global_store_x4(&mut words, 0, 26);
        words.push(0xBF81_0000);

        let mem = run_compute(
            name,
            &words,
            &[GLOBAL_BASE as u32, (GLOBAL_BASE >> 32) as u32],
            0,
        );
        for i in 0..4u64 {
            assert_eq!(
                mem.get(&(GLOBAL_BASE + 4 * i)).copied(),
                Some(u32::MAX),
                "{name} dword {i}"
            );
        }
    }
}

#[test]
fn stub_miss_exec_masking_preserves_inactive_lanes() {
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut words, 1, 11);
    for (i, s) in SENTINELS.into_iter().enumerate() {
        words.push(0x7E00_02FF | ((12 + i as u32) << 17));
        words.push(s);
    }
    words.push(0xBE8C_047E); // s_mov_b64 s[12:13], exec
    words.push(0x3628_0081); // v_and_b32 v20, 1, v0
    words.push(0x7DA4_2880); // v_cmpx_eq_u32 0, v20 (active when even)
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(0x7E00_0280); // v0 = 0
    global_store_x4(&mut words, 0, 12);
    words.push(0xBF81_0000);

    for lane in 0..4u32 {
        let mem = run_compute(
            "bvh_exec_masking",
            &words,
            &[GLOBAL_BASE as u32, (GLOBAL_BASE >> 32) as u32],
            lane,
        );
        let want = if lane % 2 == 0 {
            [u32::MAX; 4]
        } else {
            SENTINELS
        };
        let got: [u32; 4] = std::array::from_fn(|i| mem[&(GLOBAL_BASE + 4 * i as u64)]);
        assert_eq!(got, want, "lane {lane}");
    }
}

#[test]
fn stub_miss_synthetic_traversal_loop_terminates_in_one_iteration() {
    // Loop:
    //   s12 = 0 (iteration counter)
    // loop:
    //   s12 += 1
    //   image_bvh_intersect_ray v[12:15], v[1:11], s[4:7] ...
    //   v_and_b32 v16, v12, v13
    //   v_and_b32 v16, v16, v14
    //   v_and_b32 v16, v16, v15
    //   v_cmp_ne_u32 vcc_lo, -1, v16  (continue if any dword != 0xFFFF_FFFF)
    //   s_cbranch_vccnz loop
    //   v_mov_b32 v16, s12
    //   global_store v[12:15] + v16
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut words, 1, 11);
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let loop_top = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0x3620_1B0C); // v_and_b32 v16, v12, v13
    words.push(0x3620_1D10); // v_and_b32 v16, v16, v14
    words.push(0x3620_1F10); // v_and_b32 v16, v16, v15
    words.push(0x7D8A_20C1); // v_cmp_ne_u32 vcc, -1, v16
    let rel = (loop_top as i32 - (words.len() as i32 + 1)) as u16 as u32;
    words.push(0xBF87_0000 | rel); // s_cbranch_vccnz loop_top
    words.push(0x7E20_020C); // v_mov_b32 v16, s12
    words.push(0x7E00_0280); // v0 = 0
    global_store_x4(&mut words, 0, 12);
    words.push(0xDC70_8010);
    words.push(0x0000_1000); // global_store_dword v0, v16, s[0:1] offset:16
    words.push(0xBF81_0000);

    let mem = run_compute(
        "bvh_traversal_loop",
        &words,
        &[GLOBAL_BASE as u32, (GLOBAL_BASE >> 32) as u32],
        0,
    );
    for i in 0..4u64 {
        assert_eq!(mem[&(GLOBAL_BASE + 4 * i)], u32::MAX);
    }
    assert_eq!(mem[&(GLOBAL_BASE + 16)], 1, "must exit loop in 1 iteration");
}

#[test]
fn stub_miss_refuses_all_static_and_operand_restrictions_by_name() {
    let base_prefix = |words: &mut Vec<u32>| {
        init_tsharp_s4_to_7(words, [0x1000, 0, 3, 0x8000_0000]);
        init_vgprs_zero(words, 1, 11);
    };

    let check_refusal = |words: &[u32], expected: &'static str| {
        check_refusal(words, stub_options(), expected);
    };

    // 1. bvh dmask
    let mut w = Vec::new();
    base_prefix(&mut w);
    w.extend(mimg_bvh_raw(
        BVH_OP,
        0,
        0,
        0x7,
        true,
        true,
        false,
        false,
        false,
        false,
        12,
        1,
        4,
        &[],
    ));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh dmask");

    // 2. bvh d16
    let mut w = Vec::new();
    base_prefix(&mut w);
    w.extend(mimg_bvh_raw(
        BVH_OP,
        0,
        0,
        0xF,
        true,
        true,
        false,
        false,
        false,
        true,
        12,
        1,
        4,
        &[],
    ));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh d16");

    // 3. bvh r128
    let mut w = Vec::new();
    init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
    for s in 8..12u32 {
        w.push(0xBE80_0380 | (s << 16));
    }
    init_vgprs_zero(&mut w, 1, 11);
    w.extend(mimg_bvh_raw(
        BVH_OP,
        0,
        0,
        0xF,
        true,
        false,
        false,
        false,
        false,
        false,
        12,
        1,
        4,
        &[],
    ));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh r128");

    // 4. bvh unorm
    let mut w = Vec::new();
    base_prefix(&mut w);
    w.extend(mimg_bvh_raw(
        BVH_OP,
        0,
        0,
        0xF,
        false,
        true,
        false,
        false,
        false,
        false,
        12,
        1,
        4,
        &[],
    ));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh unorm");

    // 5. bvh dim
    let mut w = Vec::new();
    base_prefix(&mut w);
    w.extend(mimg_bvh_raw(
        BVH_OP,
        0,
        1,
        0xF,
        true,
        true,
        false,
        false,
        false,
        false,
        12,
        1,
        4,
        &[],
    ));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh dim");

    // 6. bvh tfe lwe (tfe=true, and lwe=true)
    for (tfe, lwe) in [(true, false), (false, true)] {
        let mut w = Vec::new();
        base_prefix(&mut w);
        w.extend(mimg_bvh_raw(
            BVH_OP,
            0,
            0,
            0xF,
            true,
            true,
            tfe,
            lwe,
            false,
            false,
            12,
            1,
            4,
            &[],
        ));
        w.push(0xBF81_0000);
        check_refusal(&w, "bvh tfe lwe");
    }

    // 7. bvh masked descriptor (lane-varying T# under narrowed EXEC)
    let mut w = Vec::new();
    init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut w, 1, 11);
    w.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0
    w.push(0xBE84_036A); // s_mov_b32 s4, vcc_lo (lane-varying)
    w.push(0x7DA4_0080); // v_cmpx_eq_u32 0, v0 (narrowed EXEC)
    w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh masked descriptor");

    // 8. bvh descriptor type (const T# with TYPE != 8 refused; TYPE == 8 accepted)
    let mut w = Vec::new();
    init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x4000_0000]); // TYPE = 4
    init_vgprs_zero(&mut w, 1, 11);
    w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh descriptor type");

    // 9. bvh descriptor is not defined (s[4:7] never defined)
    let mut w = Vec::new();
    init_vgprs_zero(&mut w, 1, 11);
    w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    w.push(0xBF81_0000);
    check_refusal(&w, "bvh descriptor is not defined");

    // 10. raw mask read (T# overlaps vcc_lo/vcc_hi at s[104:107])
    let mut w = Vec::new();
    w.push(0xBE80_0380 | (104 << 16)); // s104 = 0
    w.push(0xBE80_0380 | (105 << 16)); // s105 = 0
    init_vgprs_zero(&mut w, 1, 11);
    w.push(0x7D84_0280); // v_cmp_eq_u32 vcc, 0, v1 -> s106/s107 defined as Ty::Bool
    w.extend(mimg_bvh(BVH_OP, 12, 1, 104, false));
    w.push(0xBF81_0000);
    check_refusal(&w, "raw mask read");

    // 11. image address is not defined (v[1:11] never defined)
    let mut w = Vec::new();
    init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
    w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    w.push(0xBF81_0000);
    check_refusal(&w, "image address is not defined");
}

#[test]
fn stub_miss_emits_valid_spirv_across_all_four_stages() {
    let root = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
        .collect();

    let mut base = Vec::new();
    init_tsharp_s4_to_7(&mut base, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut base, 1, 11);
    base.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));

    let mut comp_words = base.clone();
    comp_words.push(0xBF81_0000);
    let comp_prog = build(&comp_words);
    let m_comp = emit_compute_root_with(
        &comp_prog,
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
        stub_options(),
    )
    .expect("compute root stub");
    dump("bvh_stub_stage_compute_root", &m_comp.words);

    let mut vs_words = base.clone();
    vs_words.extend([0xF800_08CF, 0x0F0E_0D0C, 0xBF81_0000]);
    let vs_prog = build(&vs_words);
    let m_vs = emit_vertex_root_with_options(
        &vs_prog,
        &no_io(),
        &root,
        &bindings,
        VertexOptions::default(),
        &ParamWidths::default(),
        stub_options(),
    )
    .expect("vertex root stub");
    dump("bvh_stub_stage_vertex_root", &m_vs.words);

    let mut fs_words = base.clone();
    fs_words.extend([0xF800_080F, 0x0F0E_0D0C, 0xBF81_0000]);
    let fs_prog = build(&fs_words);
    let m_fs = emit_fragment_root_with_options(
        &fs_prog,
        &no_io(),
        &root,
        &bindings,
        &ParamWidths::default(),
        stub_options(),
    )
    .expect("fragment root stub");
    dump("bvh_stub_stage_fragment_root", &m_fs.words);

    let mut mesh_words = vec![0xBE80_0380 | (124 << 16), 0xBF90_0009]; // m0 = 0; s_sendmsg 9
    mesh_words.extend_from_slice(&base);
    mesh_words.push(0xBF81_0000);
    let mesh_prog = build(&mesh_words);
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let m_mesh = emit_mesh_root_with_options(
        &mesh_prog,
        &no_io(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default(),
        stub_options(),
    )
    .expect("mesh root stub");
    dump("bvh_stub_stage_mesh_root", &m_mesh.words);
}

#[test]
fn bvh_stub_demo_shader_matches_interpreter_for_active_and_inactive_lanes() {
    let program = build(&BVH_STUB_WORDS);
    let io = tid_io(&program);
    let root =
        RootBlock::layout(&[RootShape::Descriptor, RootShape::Descriptor], false).expect("root");
    let mut bindings = Vec::new();
    bindings.extend((0..4).map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d })));
    bindings.extend((0..4).map(|d| (4 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })));

    assert_eq!(
        emit_compute_root(&program, &io, &root, &bindings, [64, 1, 1], 0).unwrap_err(),
        ShaderError::Unsupported {
            offset: 52,
            what: "image_bvh_intersect_ray"
        }
    );

    let module = emit_compute_root_with(
        &program,
        &io,
        &root,
        &bindings,
        [64, 1, 1],
        0,
        stub_options(),
    )
    .expect("stub demo shader");
    dump("bvh_stub_demo_shader", &module.words);
    assert!(module.texture.is_none());
    assert!(module.required_subgroup_size.is_none());

    let push = [
        GLOBAL_BASE as u32,
        (GLOBAL_BASE >> 32) as u32,
        2048,
        0,
        TSHARP_ADDR as u32,
        (TSHARP_ADDR >> 32) as u32,
        16,
        0,
    ];
    let tsharp = [0x0000_1000u32, 0x0000_0000, 0x0000_0003, 0x8000_0000];
    for lane in 0..4u32 {
        let mut env = Env {
            push: push.to_vec(),
            tid: [lane, 0, 0],
            memory: BTreeMap::new(),
        };
        for (i, &w) in tsharp.iter().enumerate() {
            env.memory.insert(TSHARP_ADDR + 4 * i as u64, w);
        }
        run_spirv(&module.words, &mut env);
        let base = GLOBAL_BASE + u64::from(lane) * 32;
        for i in 0..4u64 {
            assert_eq!(
                env.memory.get(&(base + 4 * i)).copied(),
                Some(u32::MAX),
                "lane {lane} bvh32 dword {i}"
            );
        }
        let want_bvh64 = if lane % 2 == 0 {
            [u32::MAX; 4]
        } else {
            SENTINELS
        };
        let got_bvh64: [u32; 4] = std::array::from_fn(|i| {
            env.memory
                .get(&(base + 16 + 4 * i as u64))
                .copied()
                .unwrap()
        });
        assert_eq!(got_bvh64, want_bvh64, "lane {lane} bvh64");
    }
}

#[test]
fn bvh_spec_empty_and_completeness_contract() {
    assert_eq!(BvhSpec::new(), BvhSpec::EMPTY);
    assert_eq!(BvhSpec::default(), BvhSpec::EMPTY);
    assert!(!BvhSpec::EMPTY.is_complete());
    assert_eq!(BvhMode::default(), BvhMode::Refuse);
    assert_eq!(EmitOptions::default().bvh_mode(), BvhMode::Refuse);
    assert_eq!(
        software_options(BvhSpec::EMPTY).bvh_mode(),
        BvhMode::Software(BvhSpec::EMPTY)
    );

    let full = nominal_complete_bvh_spec();
    assert!(full.is_complete());

    // Clearing any single RFC 0017 §5.1 cell makes the spec incomplete.
    let clear_one: [fn(&mut BvhSpec); 22] = [
        |s| s.granule_bytes = None,
        |s| s.pointer_base_relative = None,
        |s| s.type_mask = None,
        |s| s.type_shift = None,
        |s| s.box_node_type = None,
        |s| s.tri_node_type = None,
        |s| s.addr_shift = None,
        |s| s.index_shift = None,
        |s| s.empty_child = None,
        |s| s.box_size = None,
        |s| s.box_child_offsets = None,
        |s| s.box_bounds_offsets = None,
        |s| s.box_bounds_bits = None,
        |s| s.tri_size = None,
        |s| s.tri_vertex_offsets = None,
        |s| s.tri_id_offset = None,
        |s| s.miss_pointer = None,
        |s| s.tie_rule = None,
        |s| s.unsorted_order = None,
        |s| s.grow_allowance_steps = None,
        |s| s.tri_formula = None,
        |s| s.invalid = None,
    ];
    for (idx, clear) in clear_one.into_iter().enumerate() {
        let mut partial = full;
        clear(&mut partial);
        assert!(
            !partial.is_complete(),
            "clearing field {idx} must make is_complete() return false"
        );
    }

    // Non-BVH shaders remain word-identical under BvhMode::Software.
    let prog = super::constant_shader();
    let baseline = emit_compute(&prog, &no_io(), 0, [1, 1, 1]).expect("baseline");
    let under_sw = emit_compute_with_options(
        &prog,
        &no_io(),
        0,
        [1, 1, 1],
        0,
        software_options(BvhSpec::EMPTY),
    )
    .expect("software non-bvh");
    assert_eq!(baseline, under_sw);
}

#[test]
fn software_mode_valid_sequential_and_nsa_forms_fail_closed_with_bvh_node_spec() {
    let specs = [
        ("empty", BvhSpec::EMPTY),
        ("nominal_complete", nominal_complete_bvh_spec()),
    ];

    for (spec_name, spec) in specs {
        // Sequential encodings for both 0x0e6 and 0x0e7, A32 and A16.
        let seq_cases = [
            (BVH_OP, false, 11u32),
            (BVH_OP, true, 8),
            (BVH64_OP, false, 12),
            (BVH64_OP, true, 9),
        ];
        for (op, a16, addr_dwords) in seq_cases {
            let mut words = Vec::new();
            init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
            init_vgprs_zero(&mut words, 1, addr_dwords);
            words.extend(mimg_bvh(op, 16, 1, 4, a16));
            words.push(0xBF81_0000);
            check_refusal(&words, software_options(spec), "bvh node spec");
        }

        // NSA encodings for both 0x0e6 and 0x0e7, A32 and A16.
        let nsa_cases = [
            (BVH_OP, false, 11usize),
            (BVH_OP, true, 8usize),
            (BVH64_OP, false, 12usize),
            (BVH64_OP, true, 9usize),
        ];
        for (op, a16, addr_dwords) in nsa_cases {
            let nsize = (addr_dwords - 1).div_ceil(4).min(3);
            let mut extra = vec![0u32; nsize];
            let vaddr0 = 2u32;
            let regs: Vec<u32> = (0..addr_dwords).map(|i| 2 + 2 * i as u32).collect();
            for (idx, &reg) in regs.iter().skip(1).enumerate() {
                let w_idx = idx / 4;
                let shift = 8 * (idx % 4);
                if w_idx < nsize {
                    extra[w_idx] |= reg << shift;
                }
            }
            let max_reg = *regs.last().unwrap() + 1;
            let mut words = Vec::new();
            init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
            init_vgprs_zero(&mut words, 1, max_reg);
            words.extend(mimg_bvh_raw(
                op,
                nsize as u32,
                0,
                0xF,
                true,
                true,
                false,
                false,
                a16,
                false,
                26,
                vaddr0,
                4,
                &extra,
            ));
            words.push(0xBF81_0000);
            check_refusal(&words, software_options(spec), "bvh node spec");
        }

        // Across all four stage entry points (compute, vertex, fragment, mesh).
        let root = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
        let bindings: Vec<(u8, SgprBinding)> = (0..4)
            .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
            .collect();
        let mut base = Vec::new();
        init_tsharp_s4_to_7(&mut base, [0x1000, 0, 3, 0x8000_0000]);
        init_vgprs_zero(&mut base, 1, 11);
        base.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));

        let mut comp_words = base.clone();
        comp_words.push(0xBF81_0000);
        assert_eq!(
            emit_compute_root_with(
                &build(&comp_words),
                &no_io(),
                &root,
                &bindings,
                [1, 1, 1],
                0,
                software_options(spec),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 76,
                what: "bvh node spec"
            },
            "{spec_name} compute_root"
        );

        let mut vs_words = base.clone();
        vs_words.extend([0xF800_08CF, 0x0F0E_0D0C, 0xBF81_0000]);
        assert_eq!(
            emit_vertex_root_with_options(
                &build(&vs_words),
                &no_io(),
                &root,
                &bindings,
                VertexOptions::default(),
                &ParamWidths::default(),
                software_options(spec),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 76,
                what: "bvh node spec"
            },
            "{spec_name} vertex_root"
        );

        let mut fs_words = base.clone();
        fs_words.extend([0xF800_080F, 0x0F0E_0D0C, 0xBF81_0000]);
        assert_eq!(
            emit_fragment_root_with_options(
                &build(&fs_words),
                &no_io(),
                &root,
                &bindings,
                &ParamWidths::default(),
                software_options(spec),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 76,
                what: "bvh node spec"
            },
            "{spec_name} fragment_root"
        );

        let mut mesh_words = vec![0xBE80_0380 | (124 << 16), 0xBF90_0009];
        mesh_words.extend_from_slice(&base);
        mesh_words.push(0xBF81_0000);
        let shape = MeshShape {
            group_size: 32,
            max_vertices: 3,
            max_primitives: 1,
            topology: MeshTopology::Triangles,
            lds_bytes: 0,
        };
        assert_eq!(
            emit_mesh_root_with_options(
                &build(&mesh_words),
                &no_io(),
                &root,
                &bindings,
                shape,
                MeshOptions::default(),
                &ParamWidths::default(),
                software_options(spec),
            )
            .unwrap_err(),
            ShaderError::Unsupported {
                offset: 84,
                what: "bvh node spec"
            },
            "{spec_name} mesh_root"
        );
    }
}

#[test]
fn software_mode_refuses_d5_static_and_operand_violations_by_specific_name() {
    for spec in [BvhSpec::EMPTY, nominal_complete_bvh_spec()] {
        let base_prefix = |words: &mut Vec<u32>, count: u32| {
            init_tsharp_s4_to_7(words, [0x1000, 0, 3, 0x8000_0000]);
            init_vgprs_zero(words, 1, count);
        };

        // 1. bvh dmask (both 0x0e6 and 0x0e7)
        for (op, count) in [(BVH_OP, 11), (BVH64_OP, 12)] {
            let mut w = Vec::new();
            base_prefix(&mut w, count);
            w.extend(mimg_bvh_raw(
                op,
                0,
                0,
                0x7,
                true,
                true,
                false,
                false,
                false,
                false,
                16,
                1,
                4,
                &[],
            ));
            w.push(0xBF81_0000);
            check_refusal(&w, software_options(spec), "bvh dmask");
        }

        // 2. bvh d16
        let mut w = Vec::new();
        base_prefix(&mut w, 11);
        w.extend(mimg_bvh_raw(
            BVH_OP,
            0,
            0,
            0xF,
            true,
            true,
            false,
            false,
            false,
            true,
            12,
            1,
            4,
            &[],
        ));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh d16");

        // 3. bvh r128
        let mut w = Vec::new();
        init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
        for s in 8..12u32 {
            w.push(0xBE80_0380 | (s << 16));
        }
        init_vgprs_zero(&mut w, 1, 11);
        w.extend(mimg_bvh_raw(
            BVH_OP,
            0,
            0,
            0xF,
            true,
            false,
            false,
            false,
            false,
            false,
            12,
            1,
            4,
            &[],
        ));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh r128");

        // 4. bvh unorm
        let mut w = Vec::new();
        base_prefix(&mut w, 11);
        w.extend(mimg_bvh_raw(
            BVH_OP,
            0,
            0,
            0xF,
            false,
            true,
            false,
            false,
            false,
            false,
            12,
            1,
            4,
            &[],
        ));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh unorm");

        // 5. bvh dim
        let mut w = Vec::new();
        base_prefix(&mut w, 11);
        w.extend(mimg_bvh_raw(
            BVH_OP,
            0,
            1,
            0xF,
            true,
            true,
            false,
            false,
            false,
            false,
            12,
            1,
            4,
            &[],
        ));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh dim");

        // 6. bvh tfe lwe
        for (tfe, lwe) in [(true, false), (false, true)] {
            let mut w = Vec::new();
            base_prefix(&mut w, 11);
            w.extend(mimg_bvh_raw(
                BVH_OP,
                0,
                0,
                0xF,
                true,
                true,
                tfe,
                lwe,
                false,
                false,
                12,
                1,
                4,
                &[],
            ));
            w.push(0xBF81_0000);
            check_refusal(&w, software_options(spec), "bvh tfe lwe");
        }

        // 7. bvh masked descriptor
        let mut w = Vec::new();
        init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
        init_vgprs_zero(&mut w, 1, 11);
        w.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0
        w.push(0xBE84_036A); // s_mov_b32 s4, vcc_lo (lane-varying)
        w.push(0x7DA4_0080); // v_cmpx_eq_u32 0, v0 (narrowed EXEC)
        w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh masked descriptor");

        // 8. bvh descriptor type (constant T# with TYPE != 8)
        let mut w = Vec::new();
        init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x4000_0000]);
        init_vgprs_zero(&mut w, 1, 11);
        w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh descriptor type");

        // 9. bvh descriptor is not defined
        let mut w = Vec::new();
        init_vgprs_zero(&mut w, 1, 11);
        w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "bvh descriptor is not defined");

        // 10. raw mask read
        let mut w = Vec::new();
        w.push(0xBE80_0380 | (104 << 16));
        w.push(0xBE80_0380 | (105 << 16));
        init_vgprs_zero(&mut w, 1, 11);
        w.push(0x7D84_0280);
        w.extend(mimg_bvh(BVH_OP, 12, 1, 104, false));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "raw mask read");

        // 11. image address is not defined
        let mut w = Vec::new();
        init_tsharp_s4_to_7(&mut w, [0x1000, 0, 3, 0x8000_0000]);
        w.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
        w.push(0xBF81_0000);
        check_refusal(&w, software_options(spec), "image address is not defined");
    }
}
