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
/// invalid-layout fail-closed behavior (contains no hardware node-layout
/// constants).
fn nominal_complete_bvh_spec() -> BvhSpec {
    BvhSpec {
        granule_bytes: Some(1),
        pointer_base_relative: Some(true),
        type_mask: Some(1),
        type_shift: Some(0),
        box16_node_type: Some(2),
        box_node_type: Some(0),
        tri_node_type: Some(1),
        addr_shift: Some(0),
        index_shift: Some(0),
        empty_child: Some(u32::MAX),
        box16_size: Some(1),
        box16_child_offsets: Some([0, 4, 8, 12]),
        box16_bounds_offsets: Some([16, 28, 40, 52]),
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
    Scratch(Option<u32>),
    Private(u32),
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
    scratch: HashMap<u32, u32>,
    private: HashMap<u32, u32>,
    phys_loads: Vec<u64>,
    atomic_loads: Vec<u64>,
    /// Words another agent stores just before the first atomic add to the
    /// address.
    store_before_add: Option<(u64, Vec<(u64, u32)>)>,
    fn_calls: Vec<u32>,
    float_ops_checked: usize,
    signed_zero_inf_nan_preserve_f32: bool,
}

impl Env {
    fn new(push: Vec<u32>, tid: [u32; 3], memory: BTreeMap<u64, u32>) -> Self {
        Self {
            push,
            tid,
            memory,
            scratch: HashMap::new(),
            private: HashMap::new(),
            phys_loads: Vec::new(),
            atomic_loads: Vec::new(),
            store_before_add: None,
            fn_calls: Vec::new(),
            float_ops_checked: 0,
            signed_zero_inf_nan_preserve_f32: false,
        }
    }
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
            16 => {
                if a.len() >= 3 && a[1] == 4461 && a[2] == 32 {
                    env.signed_zero_inf_nan_preserve_f32 = true;
                }
            }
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
                if a[2] == 7 {
                    continue;
                }
                if a[2] == 6 {
                    env.private.insert(a[1], globals[&a[3]].u32());
                    globals.insert(a[1], Val::Ptr(Ptr::Private(a[1])));
                    continue;
                }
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
                37 => {
                    let x = f32::from_bits(regs[&a[4]].u32());
                    let y = f32::from_bits(regs[&a[5]].u32());
                    assert!(
                        !x.is_nan() && !y.is_nan(),
                        "GLSL FMin received NaN: x={x:?} (0x{:08X}) y={y:?} (0x{:08X})",
                        regs[&a[4]].u32(),
                        regs[&a[5]].u32()
                    );
                    let v = if y < x { y } else { x };
                    regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                }
                38 => {
                    let v = regs[&a[4]].u32().min(regs[&a[5]].u32());
                    regs.insert(a[1], Val::Bits(u64::from(v), 32));
                }
                40 => {
                    let x = f32::from_bits(regs[&a[4]].u32());
                    let y = f32::from_bits(regs[&a[5]].u32());
                    assert!(
                        !x.is_nan() && !y.is_nan(),
                        "GLSL FMax received NaN: x={x:?} (0x{:08X}) y={y:?} (0x{:08X})",
                        regs[&a[4]].u32(),
                        regs[&a[5]].u32()
                    );
                    let v = if x < y { y } else { x };
                    regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                }
                41 => {
                    let v = regs[&a[4]].u32().max(regs[&a[5]].u32());
                    regs.insert(a[1], Val::Bits(u64::from(v), 32));
                }
                62 => {
                    // GLSL.std.450 UnpackHalf2x16: exact on finite normals, f16
                    // subnormals, +/-0.0, and +/-Inf; preserves shifted f16 NaN
                    // payload bits (m << 13) so tests catch any NaN payload leak.
                    let f16_bits = |h: u32| -> u32 {
                        let (s, e, m) = ((h & 0x8000) << 16, (h >> 10) & 0x1F, h & 0x3FF);
                        if e == 0 {
                            if m == 0 {
                                s
                            } else {
                                let sh = m.leading_zeros() - 21;
                                s | ((113 - sh) << 23) | ((m << (sh + 13)) & 0x7F_FFFF)
                            }
                        } else if e == 31 {
                            s | 0x7F80_0000 | (m << 13)
                        } else {
                            s | ((e + 112) << 23) | (m << 13)
                        }
                    };
                    let bits = regs[&a[4]].u32();
                    regs.insert(
                        a[1],
                        Val::Comp(vec![
                            Val::Bits(u64::from(f16_bits(bits & 0xFFFF)), 32),
                            Val::Bits(u64::from(f16_bits(bits >> 16)), 32),
                        ]),
                    );
                }
                other => panic!("unsupported GLSL ext inst {other}"),
            },
            57 => {
                env.fn_calls.push(a[2]);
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
            59 => {
                // Function-scope OpVariable (scratch array).
                assert_eq!(a[2], 7, "unsupported function OpVariable storage class");
                regs.insert(a[1], Val::Ptr(Ptr::Scratch(None)));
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
                        if a.len() >= 5 && (a[3] & MEMORY_ACCESS_ALIGNED) != 0 {
                            let align = u64::from(a[4]);
                            assert!(
                                align.is_power_of_two() && addr % align == 0,
                                "misaligned physical load: addr=0x{addr:016X} align={align}"
                            );
                        }
                        match types[&a[0]] {
                            Type::Vector(_, n) => Val::Comp(
                                (0..n)
                                    .map(|i| {
                                        let a_i = addr + 4 * u64::from(i);
                                        env.phys_loads.push(a_i);
                                        let word = env.memory.get(&a_i).copied().unwrap_or(0);
                                        Val::Bits(u64::from(word), 32)
                                    })
                                    .collect(),
                            ),
                            _ => {
                                env.phys_loads.push(*addr);
                                let word = env.memory.get(addr).copied().unwrap_or(0);
                                Val::Bits(u64::from(word), 32)
                            }
                        }
                    }
                    Ptr::Scratch(Some(idx)) => {
                        let word = env.scratch.get(idx).copied().unwrap_or(0);
                        Val::Bits(u64::from(word), 32)
                    }
                    Ptr::Scratch(None) => panic!("load whole scratch array"),
                    Ptr::Private(var) => Val::Bits(u64::from(env.private[var]), 32),
                };
                regs.insert(a[1], v);
            }
            62 => match regs[&a[0]] {
                Val::Ptr(Ptr::Phys(addr)) => {
                    env.memory.insert(addr, regs[&a[1]].u32());
                }
                Val::Ptr(Ptr::Scratch(Some(idx))) => {
                    env.scratch.insert(idx, regs[&a[1]].u32());
                }
                Val::Ptr(Ptr::Private(var)) => {
                    env.private.insert(var, regs[&a[1]].u32());
                }
                _ => panic!("store non-phys/scratch"),
            },
            65 => match regs[&a[2]].clone() {
                Val::Ptr(Ptr::Push(mut path)) => {
                    for idx_id in &a[3..] {
                        path.push(regs[idx_id].u32());
                    }
                    regs.insert(a[1], Val::Ptr(Ptr::Push(path)));
                }
                Val::Ptr(Ptr::Scratch(None)) => {
                    let idx = regs[&a[3]].u32();
                    regs.insert(a[1], Val::Ptr(Ptr::Scratch(Some(idx))));
                }
                _ => panic!("access chain non-push/scratch"),
            },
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
            112 => {
                // OpConvertUToF %float %id %u32
                let f = regs[&a[2]].u32() as f32;
                assert!(f.is_finite(), "OpConvertUToF produced non-finite {f}");
                regs.insert(a[1], Val::Bits(u64::from(f.to_bits()), 32));
            }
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
            137 => {
                let divisor = regs[&a[3]].u32();
                assert_ne!(divisor, 0, "OpUMod by zero is undefined");
                let v = regs[&a[2]].u32() % divisor;
                regs.insert(a[1], Val::Bits(u64::from(v), 32));
            }
            128 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let v = regs[&a[2]].u64().wrapping_add(regs[&a[3]].u64()) & mask;
                regs.insert(a[1], Val::Bits(v, w));
            }
            129 => {
                // OpFAdd %float %id %a %b — RFC 0017 D7 / §8.2 finite-only assertion
                // when SignedZeroInfNanPreserve(32) is not declared.
                let lhs = f32::from_bits(regs[&a[2]].u32());
                let rhs = f32::from_bits(regs[&a[3]].u32());
                let out = lhs + rhs;
                if !env.signed_zero_inf_nan_preserve_f32 {
                    assert!(
                        lhs.is_finite() && rhs.is_finite(),
                        "OpFAdd received non-finite operand: lhs={lhs:?} (0x{:08X}) rhs={rhs:?} (0x{:08X})",
                        regs[&a[2]].u32(),
                        regs[&a[3]].u32()
                    );
                    assert!(
                        out.is_finite(),
                        "OpFAdd produced non-finite result: {lhs} + {rhs} = {out:?}"
                    );
                }
                env.float_ops_checked += 1;
                regs.insert(a[1], Val::Bits(u64::from(out.to_bits()), 32));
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
            131 => {
                // OpFSub %float %id %a %b — RFC 0017 D7 / §8.2 finite-only assertion
                // when SignedZeroInfNanPreserve(32) is not declared.
                let lhs = f32::from_bits(regs[&a[2]].u32());
                let rhs = f32::from_bits(regs[&a[3]].u32());
                let out = lhs - rhs;
                if !env.signed_zero_inf_nan_preserve_f32 {
                    assert!(
                        lhs.is_finite() && rhs.is_finite(),
                        "OpFSub received non-finite operand: lhs={lhs:?} rhs={rhs:?}"
                    );
                    assert!(
                        out.is_finite(),
                        "OpFSub produced non-finite result: {lhs} - {rhs} = {out:?}"
                    );
                }
                env.float_ops_checked += 1;
                regs.insert(a[1], Val::Bits(u64::from(out.to_bits()), 32));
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
            133 => {
                // OpFMul %float %id %a %b — RFC 0017 D7 / §8.2 finite-only assertion
                // when SignedZeroInfNanPreserve(32) is not declared.
                let lhs = f32::from_bits(regs[&a[2]].u32());
                let rhs = f32::from_bits(regs[&a[3]].u32());
                let out = lhs * rhs;
                if !env.signed_zero_inf_nan_preserve_f32 {
                    assert!(
                        lhs.is_finite() && rhs.is_finite(),
                        "OpFMul received non-finite operand: lhs={lhs:?} (0x{:08X}) rhs={rhs:?} (0x{:08X})",
                        regs[&a[2]].u32(),
                        regs[&a[3]].u32()
                    );
                    assert!(
                        out.is_finite(),
                        "OpFMul produced non-finite result: {lhs} * {rhs} = {out:?}"
                    );
                }
                env.float_ops_checked += 1;
                regs.insert(a[1], Val::Bits(u64::from(out.to_bits()), 32));
            }
            156 => {
                let x = f32::from_bits(regs[&a[2]].u32());
                regs.insert(a[1], Val::Bool(x.is_nan()));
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
            180..=191 => {
                let lhs = f32::from_bits(regs[&a[2]].u32());
                let rhs = f32::from_bits(regs[&a[3]].u32());
                let unord = lhs.is_nan() || rhs.is_nan();
                let res = match *op {
                    180 => !unord && lhs == rhs,
                    181 => unord || lhs == rhs,
                    182 => !unord && lhs != rhs,
                    183 => unord || lhs != rhs,
                    184 => !unord && lhs < rhs,
                    185 => unord || lhs < rhs,
                    186 => !unord && lhs > rhs,
                    187 => unord || lhs > rhs,
                    188 => !unord && lhs <= rhs,
                    189 => unord || lhs <= rhs,
                    190 => !unord && lhs >= rhs,
                    191 => unord || lhs >= rhs,
                    _ => unreachable!(),
                };
                regs.insert(a[1], Val::Bool(res));
            }
            194 => {
                let w = match types[&a[0]] {
                    Type::Int(w) => w,
                    _ => 32,
                };
                let mask = if w == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let s = regs[&a[3]].u64();
                let v = if s >= u64::from(w) {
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
                let s = (regs[&a[3]].u64().min(u64::from(w - 1))) as u32;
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
                let s = regs[&a[3]].u64();
                let v = if s >= u64::from(w) {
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
            227 => {
                // OpAtomicLoad %u32 %res %ptr %scope %semantics
                let Val::Ptr(Ptr::Phys(addr)) = regs[&a[2]] else {
                    panic!("OpAtomicLoad non-phys ptr");
                };
                env.atomic_loads.push(addr);
                let word = env.memory.get(&addr).copied().unwrap_or(0);
                regs.insert(a[1], Val::Bits(u64::from(word), 32));
            }
            234 => {
                // OpAtomicIAdd %u32 %res %ptr %scope %semantics %value
                let Val::Ptr(Ptr::Phys(addr)) = regs[&a[2]] else {
                    panic!("OpAtomicIAdd non-phys ptr");
                };
                if env.store_before_add.as_ref().is_some_and(|s| s.0 == addr)
                    && let Some((_, stores)) = env.store_before_add.take()
                {
                    env.memory.extend(stores);
                }
                let old = env.memory.get(&addr).copied().unwrap_or(0);
                let add = regs[&a[5]].u32();
                env.memory.insert(addr, old.wrapping_add(add));
                regs.insert(a[1], Val::Bits(u64::from(old), 32));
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
            335 => {
                // Single-lane interpreter: OpGroupNonUniformAny(scope, pred) == pred.
                regs.insert(a[1], regs[&a[3]].clone());
            }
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
    let mut env = Env::new(push.to_vec(), [lane, 0, 0], BTreeMap::new());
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
        let mut env = Env::new(push.to_vec(), [lane, 0, 0], BTreeMap::new());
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

    let full = BvhSpec::rdna2_public_spec();
    assert!(full.is_complete());
    assert!(nominal_complete_bvh_spec().is_complete());

    // Clearing any single RFC 0017 §5.1 cell makes the spec incomplete.
    let clear_one: [fn(&mut BvhSpec); 26] = [
        |s| s.granule_bytes = None,
        |s| s.pointer_base_relative = None,
        |s| s.type_mask = None,
        |s| s.type_shift = None,
        |s| s.box16_node_type = None,
        |s| s.box_node_type = None,
        |s| s.tri_node_type = None,
        |s| s.addr_shift = None,
        |s| s.index_shift = None,
        |s| s.empty_child = None,
        |s| s.box16_size = None,
        |s| s.box16_child_offsets = None,
        |s| s.box16_bounds_offsets = None,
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

    // Non-BVH shaders remain byte-identical under BvhMode::Software (both EMPTY
    // and rdna2_public_spec).
    let prog = super::constant_shader();
    let baseline = emit_compute(&prog, &no_io(), 0, [1, 1, 1]).expect("baseline");
    for spec in [BvhSpec::EMPTY, BvhSpec::rdna2_public_spec()] {
        let under_sw =
            emit_compute_with_options(&prog, &no_io(), 0, [1, 1, 1], 0, software_options(spec))
                .expect("software non-bvh");
        assert_eq!(baseline, under_sw);
    }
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
    for spec in [
        BvhSpec::EMPTY,
        nominal_complete_bvh_spec(),
        BvhSpec::rdna2_public_spec(),
    ] {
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

// ============================================================================
// RFC 0017 BV2: Pure-Rust reference oracle, independent naive cross-check,
// structural checks, spirv-val validation, and full differential test suite.
// ============================================================================

const BVH_ZERO_BITS: u32 = 0x0000_0000;
const BVH_NAN_BITS: u32 = 0x7FC0_0000;
const BVH_POS_INF: u32 = 0x7F80_0000;
const BVH_KEY_POS_ZERO: u32 = 0x8000_0000;
const BVH_KEY_POS_INF: u32 = 0xFF80_0000;

fn ref_is_nan(x: u32) -> bool {
    (x & 0x7FFF_FFFF) > BVH_POS_INF
}

fn ref_is_inf(x: u32) -> bool {
    (x & 0x7FFF_FFFF) == BVH_POS_INF
}

fn ref_is_zero(x: u32) -> bool {
    (x & 0x7F80_0000) == 0
}

fn ref_canon(x: u32) -> u32 {
    if ref_is_zero(x) { BVH_ZERO_BITS } else { x }
}

fn ref_key(c: u32) -> u32 {
    if (c & 0x8000_0000) != 0 {
        !c
    } else {
        c | 0x8000_0000
    }
}

/// Pure-Rust RFC 0017 §5.6 checked `add(a, b)`.
fn ref_checked_add(a: u32, b: u32) -> u32 {
    let a_nan = ref_is_nan(a);
    let b_nan = ref_is_nan(b);
    if a_nan || b_nan {
        return BVH_NAN_BITS;
    }
    let a_inf = ref_is_inf(a);
    let b_inf = ref_is_inf(b);
    let a_sign = a & 0x8000_0000;
    let b_sign = b & 0x8000_0000;
    if a_inf && b_inf {
        return if a_sign == b_sign { a } else { BVH_NAN_BITS };
    }
    if a_inf {
        return a;
    }
    if b_inf {
        return b;
    }
    let a_zero = ref_is_zero(a);
    let b_zero = ref_is_zero(b);
    if a_zero && b_zero {
        return BVH_ZERO_BITS;
    }
    if a_zero {
        return b;
    }
    if b_zero {
        return a;
    }
    let a_exp = (a >> 23) & 0xFF;
    let b_exp = (b >> 23) & 0xFF;
    if a_exp >= 253 || b_exp >= 253 {
        let sign = if b_exp > a_exp { b_sign } else { a_sign };
        return sign | BVH_POS_INF;
    }
    let sum = f32::from_bits(a) + f32::from_bits(b);
    assert!(sum.is_finite());
    ref_canon(sum.to_bits())
}

fn ref_checked_sub(a: u32, b: u32) -> u32 {
    ref_checked_add(a, b ^ 0x8000_0000)
}

/// Pure-Rust RFC 0017 §5.6 checked `mul(a, b)`.
fn ref_checked_mul(a: u32, b: u32) -> u32 {
    let a_nan = ref_is_nan(a);
    let b_nan = ref_is_nan(b);
    if a_nan || b_nan {
        return BVH_NAN_BITS;
    }
    let a_inf = ref_is_inf(a);
    let b_inf = ref_is_inf(b);
    let a_zero = ref_is_zero(a);
    let b_zero = ref_is_zero(b);
    if (a_zero && b_inf) || (a_inf && b_zero) {
        return BVH_NAN_BITS;
    }
    let sign = (a ^ b) & 0x8000_0000;
    if a_inf || b_inf {
        return sign | BVH_POS_INF;
    }
    if a_zero || b_zero {
        return BVH_ZERO_BITS;
    }
    let a_exp = (a >> 23) & 0xFF;
    let b_exp = (b >> 23) & 0xFF;
    let exp_sum = a_exp + b_exp;
    if exp_sum >= 381 {
        return sign | BVH_POS_INF;
    }
    if exp_sum <= 127 {
        return BVH_ZERO_BITS;
    }
    let prod = f32::from_bits(a) * f32::from_bits(b);
    assert!(prod.is_finite());
    prod.to_bits()
}

/// Exact integer binary16 -> binary32 widening (matches `half_to_f32`).
fn ref_f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;
    if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000
        }
    } else if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let v = f32::from(mant) * f32::from_bits(0x3380_0000);
            sign | v.to_bits()
        }
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13)
    }
}

/// Exact round-to-nearest-even binary32 -> binary16 encoder for test builders.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

#[derive(Clone, Copy, Debug)]
struct TestRay {
    extent: u32,
    orig: [u32; 3],
    dir: [u32; 3],
    inv: [u32; 3],
}

impl TestRay {
    fn from_f32(extent: f32, orig: [f32; 3], dir: [f32; 3]) -> Self {
        Self::from_f32_with_inv(
            extent,
            orig,
            dir,
            [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]],
        )
    }

    fn from_f32_with_inv(extent: f32, orig: [f32; 3], dir: [f32; 3], inv: [f32; 3]) -> Self {
        Self {
            extent: extent.to_bits(),
            orig: orig.map(f32::to_bits),
            dir: dir.map(f32::to_bits),
            inv: inv.map(f32::to_bits),
        }
    }
}

fn make_bvh_tsharp(base_addr: u64, size_42: u64, grow: u8, sort: bool, ty: u8) -> [u32; 4] {
    assert_eq!(base_addr & 0xFF, 0, "T# base must be 256-byte aligned");
    let base_40 = base_addr >> 8;
    let w0 = base_40 as u32;
    let w1 = (((base_40 >> 32) as u32) & 0xFF) | (u32::from(grow) << 23) | (u32::from(sort) << 31);
    let w2 = size_42 as u32;
    let w3 = (((size_42 >> 32) as u32) & 0x3FF) | (u32::from(ty & 0xF) << 28);
    [w0, w1, w2, w3]
}

fn write_box32(
    mem: &mut BTreeMap<u64, u32>,
    base_addr: u64,
    granule_idx: u64,
    children: [u32; 4],
    bounds: [([u32; 3], [u32; 3]); 4],
) -> u64 {
    let addr = base_addr + granule_idx * 64;
    for (i, &c) in children.iter().enumerate() {
        mem.insert(addr + (i * 4) as u64, c);
    }
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        let off = 16 + i * 24;
        for a in 0..3 {
            mem.insert(addr + (off + a * 4) as u64, lo[a]);
            mem.insert(addr + (off + 12 + a * 4) as u64, hi[a]);
        }
    }
    for pad in 0..4 {
        mem.insert(addr + (112 + pad * 4) as u64, 0);
    }
    (granule_idx << 3) | 5
}

fn write_box16(
    mem: &mut BTreeMap<u64, u32>,
    base_addr: u64,
    granule_idx: u64,
    children: [u32; 4],
    bounds_f16: [([u16; 3], [u16; 3]); 4],
) -> u64 {
    let addr = base_addr + granule_idx * 64;
    for (i, &c) in children.iter().enumerate() {
        mem.insert(addr + (i * 4) as u64, c);
    }
    for (i, &(lo, hi)) in bounds_f16.iter().enumerate() {
        let off = 16 + i * 12;
        let w0 = u32::from(lo[0]) | (u32::from(lo[1]) << 16);
        let w1 = u32::from(lo[2]) | (u32::from(hi[0]) << 16);
        let w2 = u32::from(hi[1]) | (u32::from(hi[2]) << 16);
        mem.insert(addr + off as u64, w0);
        mem.insert(addr + (off + 4) as u64, w1);
        mem.insert(addr + (off + 8) as u64, w2);
    }
    (granule_idx << 3) | 4
}

fn f32_aabb(lo: [f32; 3], hi: [f32; 3]) -> ([u32; 3], [u32; 3]) {
    (lo.map(f32::to_bits), hi.map(f32::to_bits))
}

fn f16_aabb(lo: [f32; 3], hi: [f32; 3]) -> ([u16; 3], [u16; 3]) {
    (lo.map(f32_to_f16), hi.map(f32_to_f16))
}

/// Pure-Rust RFC 0017 §5 reference oracle for `box16` / `box32`.
fn ref_box_intersect(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_40 = u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32);
    let base_addr = base_40 << 8;
    let grow = (tsharp[1] >> 23) & 0xFF;
    let sort_enable = (tsharp[1] >> 31) != 0;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let is_box16 = ty == spec.box16_node_type.unwrap();
    let is_box32 = ty == spec.box_node_type.unwrap();
    if !is_box16 && !is_box32 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(if is_box32 {
        spec.box_size.unwrap()
    } else {
        spec.box16_size.unwrap()
    });
    let granules = node_size / granule;
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(granules - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let byte_off = gran_idx * granule;
    let Some(node_addr) = (if spec.pointer_base_relative.unwrap() {
        base_addr.checked_add(byte_off)
    } else {
        Some(byte_off)
    }) else {
        return invalid;
    };
    let Some(end_addr) = node_addr.checked_add(node_size) else {
        return invalid;
    };
    if end_addr > (1u64 << 48) {
        return invalid;
    }

    let ray_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&o| ref_is_nan(o) || ref_is_inf(o))
        || ray.inv.iter().any(|&iv| ref_is_nan(iv));
    let ext_key = ref_key(ref_canon(ray.extent));
    let steps = grow + spec.grow_allowance_steps.unwrap();
    let empty = spec.empty_child.unwrap();
    let miss_ptr = spec.miss_pointer.unwrap();

    let mut out_ptrs = [miss_ptr; 4];
    let mut out_keys = [u32::MAX; 4];
    for c in 0..4 {
        let c_off = if is_box32 {
            spec.box_child_offsets.unwrap()[c]
        } else {
            spec.box16_child_offsets.unwrap()[c]
        };
        let child_ptr = mem
            .get(&(node_addr + u64::from(c_off)))
            .copied()
            .unwrap_or(0);
        if child_ptr == empty {
            continue;
        }
        let bounds: [u32; 6] = if is_box32 {
            let bo = spec.box_bounds_offsets.unwrap()[c];
            std::array::from_fn(|k| {
                mem.get(&(node_addr + u64::from(bo + 4 * k as u32)))
                    .copied()
                    .unwrap_or(0)
            })
        } else {
            let bo = spec.box16_bounds_offsets.unwrap()[c];
            let w0 = mem.get(&(node_addr + u64::from(bo))).copied().unwrap_or(0);
            let w1 = mem
                .get(&(node_addr + u64::from(bo + 4)))
                .copied()
                .unwrap_or(0);
            let w2 = mem
                .get(&(node_addr + u64::from(bo + 8)))
                .copied()
                .unwrap_or(0);
            [
                ref_f16_to_f32_bits((w0 & 0xFFFF) as u16),
                ref_f16_to_f32_bits((w0 >> 16) as u16),
                ref_f16_to_f32_bits((w1 & 0xFFFF) as u16),
                ref_f16_to_f32_bits((w1 >> 16) as u16),
                ref_f16_to_f32_bits((w2 & 0xFFFF) as u16),
                ref_f16_to_f32_bits((w2 >> 16) as u16),
            ]
        };
        let bounds_inverted = (0..3)
            .any(|a| ref_key(ref_canon(bounds[a])) > ref_key(ref_canon(bounds[a + 3])));
        if ray_bad || bounds.iter().any(|&b| ref_is_nan(b)) || bounds_inverted {
            continue;
        }
        let mut tnear = BVH_KEY_POS_ZERO;
        let mut tfar = BVH_KEY_POS_INF;
        for a in 0..3 {
            let t0 = ref_checked_mul(ref_checked_sub(bounds[a], ray.orig[a]), ray.inv[a]);
            let t1 = ref_checked_mul(ref_checked_sub(bounds[a + 3], ray.orig[a]), ray.inv[a]);
            if ref_is_nan(t0) || ref_is_nan(t1) {
                continue;
            }
            let k0 = ref_key(t0);
            let k1 = ref_key(t1);
            tnear = tnear.max(k0.min(k1));
            tfar = tfar.min(k0.max(k1));
        }
        let tnear_g = if tnear - BVH_KEY_POS_ZERO <= steps {
            BVH_KEY_POS_ZERO
        } else {
            tnear - steps
        };
        let tfar_g = if BVH_KEY_POS_INF - tfar <= steps {
            BVH_KEY_POS_INF
        } else {
            tfar + steps
        };
        if tnear_g <= tfar_g.min(ext_key) {
            out_ptrs[c] = child_ptr;
            out_keys[c] = tnear;
        }
    }
    if !sort_enable {
        return out_ptrs;
    }
    let mut pairs: [(u64, u32); 4] =
        std::array::from_fn(|i| ((u64::from(out_keys[i]) << 2) | (i as u64), out_ptrs[i]));
    for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
        if pairs[a].0 > pairs[b].0 {
            pairs.swap(a, b);
        }
    }
    pairs.map(|(_, p)| p)
}

/// Independent naive implementation per RFC 0017 §8.3: reversed axis loop
/// order and 4-way insertion sort instead of a comparator network.
fn naive_box_intersect(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let grow = (tsharp[1] >> 23) & 0xFF;
    let sort_enable = (tsharp[1] >> 31) != 0;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);
    let ty = (ptr & 7) as u32;
    let is_box16 = ty == 4;
    let is_box32 = ty == 5;
    if !is_box16 && !is_box32 {
        return invalid;
    }
    let gran_idx = ptr >> 3;
    let node_size: u64 = if is_box32 { 128 } else { 64 };
    if gran_idx
        .checked_add(node_size / 64 - 1)
        .is_none_or(|l| l > size_42)
    {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * 64) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let steps = grow + spec.grow_allowance_steps.unwrap();
    let ext_key = ref_key(ref_canon(ray.extent));
    let mut entries: Vec<(bool, u32, usize, u32)> = Vec::with_capacity(4);
    for c in 0..4 {
        let child_ptr = mem.get(&(node_addr + (c * 4) as u64)).copied().unwrap_or(0);
        if child_ptr == u32::MAX {
            entries.push((false, u32::MAX, c, u32::MAX));
            continue;
        }
        let bounds: [u32; 6] = if is_box32 {
            let off = 16 + c * 24;
            std::array::from_fn(|k| {
                mem.get(&(node_addr + (off + k * 4) as u64))
                    .copied()
                    .unwrap_or(0)
            })
        } else {
            let off = 16 + c * 12;
            let w: [u32; 3] = std::array::from_fn(|k| {
                mem.get(&(node_addr + (off + k * 4) as u64))
                    .copied()
                    .unwrap_or(0)
            });
            [
                ref_f16_to_f32_bits(w[0] as u16),
                ref_f16_to_f32_bits((w[0] >> 16) as u16),
                ref_f16_to_f32_bits(w[1] as u16),
                ref_f16_to_f32_bits((w[1] >> 16) as u16),
                ref_f16_to_f32_bits(w[2] as u16),
                ref_f16_to_f32_bits((w[2] >> 16) as u16),
            ]
        };
        let bad = ref_is_nan(ray.extent)
            || ray.orig.iter().any(|&v| ref_is_nan(v) || ref_is_inf(v))
            || ray.inv.iter().any(|&v| ref_is_nan(v))
            || bounds.iter().any(|&v| ref_is_nan(v))
            || (0..3).any(|a| ref_key(ref_canon(bounds[a])) > ref_key(ref_canon(bounds[a + 3])));
        if bad {
            entries.push((false, u32::MAX, c, u32::MAX));
            continue;
        }
        let mut nears = Vec::new();
        let mut fars = Vec::new();
        for a in (0..3).rev() {
            let t0 = ref_checked_mul(ref_checked_sub(bounds[a], ray.orig[a]), ray.inv[a]);
            let t1 = ref_checked_mul(ref_checked_sub(bounds[a + 3], ray.orig[a]), ray.inv[a]);
            if !ref_is_nan(t0) && !ref_is_nan(t1) {
                let k0 = ref_key(t0);
                let k1 = ref_key(t1);
                nears.push(k0.min(k1));
                fars.push(k0.max(k1));
            }
        }
        let tnear = nears.into_iter().fold(BVH_KEY_POS_ZERO, u32::max);
        let tfar = fars.into_iter().fold(BVH_KEY_POS_INF, u32::min);
        let tnear_g = tnear.saturating_sub(steps).max(BVH_KEY_POS_ZERO);
        let tfar_g = tfar.saturating_add(steps).min(BVH_KEY_POS_INF);
        if tnear_g <= tfar_g.min(ext_key) {
            entries.push((true, tnear, c, child_ptr));
        } else {
            entries.push((false, u32::MAX, c, u32::MAX));
        }
    }
    if sort_enable {
        // Plain insertion sort on (!hit, tnear, child_idx).
        for i in 1..entries.len() {
            let mut j = i;
            while j > 0 {
                let a = (!entries[j - 1].0, entries[j - 1].1, entries[j - 1].2);
                let b = (!entries[j].0, entries[j].1, entries[j].2);
                if a > b {
                    entries.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
    }
    [entries[0].3, entries[1].3, entries[2].3, entries[3].3]
}

/// Build a single-lane compute shader that loads T# from push `s[4:7]`
/// (4-SGPR aligned as required by MIMG `srsrc`), ray+ptr from push `s[8..]`
/// into VGPRs, issues one BVH op, and stores the 4 result dwords to `s[0:1]`.
fn build_single_bvh_shader(wide: bool, a16: bool, nsa: bool, wave64: bool) -> Program {
    let addr_dwords: u32 = match (wide, a16) {
        (false, false) => 11,
        (false, true) => 8,
        (true, false) => 12,
        (true, true) => 9,
    };
    let mut words = Vec::new();
    // Load addr operands from push SGPRs s[8 .. 8 + addr_dwords] into VGPRs.
    let v_regs: Vec<u32> = if nsa {
        (0..addr_dwords).map(|i| 2 + 2 * i).collect()
    } else {
        (0..addr_dwords).map(|i| 1 + i).collect()
    };
    for (i, &vr) in v_regs.iter().enumerate() {
        let sgpr = 8 + i as u32;
        // v_mov_b32 v[vr], s[sgpr]
        words.push(0x7E00_0200 | (vr << 17) | sgpr);
    }
    let op = if wide { BVH64_OP } else { BVH_OP };
    let vdst = 32u32;
    if nsa {
        let nsize = (addr_dwords as usize - 1).div_ceil(4).min(3);
        let mut extra = vec![0u32; nsize];
        for (idx, &reg) in v_regs.iter().skip(1).enumerate() {
            let w_idx = idx / 4;
            let shift = 8 * (idx % 4);
            if w_idx < nsize {
                extra[w_idx] |= reg << shift;
            }
        }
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
            vdst,
            v_regs[0],
            4,
            &extra,
        ));
    } else {
        words.extend(mimg_bvh(op, vdst, v_regs[0], 4, a16));
    }
    // v_mov_b32 v36, 0 (byte offset 0 into s[0:1] output)
    words.push(0x7E00_0280 | (36 << 17));
    for i in 0..4u32 {
        // global_store_dword v36, v[vdst+i], s[0:1] offset:(4*i)
        words.push(0xDC70_8000 | (4 * i));
        words.push(((vdst + i) << 8) | 36);
    }
    words.push(0xBF81_0000);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ir::build(&code, wave64, 40).expect("decode single bvh")
}

fn pack_bvh_push(
    out_addr: u64,
    tsharp: [u32; 4],
    ptr: u64,
    ray: TestRay,
    wide: bool,
    a16: bool,
) -> Vec<u32> {
    // s[0:1] = out_addr, s[2:3] = 0 padding, s[4:7] = T#, s[8..] = ptr+ray.
    let mut push = vec![out_addr as u32, (out_addr >> 32) as u32, 0, 0];
    push.extend_from_slice(&tsharp);
    push.push(ptr as u32);
    if wide {
        push.push((ptr >> 32) as u32);
    }
    push.push(ray.extent);
    push.extend_from_slice(&ray.orig);
    if a16 {
        let d = ray.dir.map(|b| f32_to_f16(f32::from_bits(b)));
        let iv = ray.inv.map(|b| f32_to_f16(f32::from_bits(b)));
        push.push(u32::from(d[0]) | (u32::from(d[1]) << 16));
        push.push(u32::from(d[2]) | (u32::from(iv[0]) << 16));
        push.push(u32::from(iv[1]) | (u32::from(iv[2]) << 16));
    } else {
        push.extend_from_slice(&ray.dir);
        push.extend_from_slice(&ray.inv);
    }
    push
}

fn eval_software_module(
    words: &[u32],
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
    wide: bool,
    a16: bool,
) -> ([u32; 4], Vec<u64>, usize) {
    let out_addr = 0x0000_0003_0000_0000u64;
    let push = pack_bvh_push(out_addr, tsharp, ptr, ray, wide, a16);
    let mut env = Env::new(push, [0, 0, 0], mem.clone());
    run_spirv(words, &mut env);
    let res: [u32; 4] = std::array::from_fn(|i| {
        env.memory
            .get(&(out_addr + 4 * i as u64))
            .copied()
            .expect("bvh store")
    });
    (res, env.phys_loads, env.float_ops_checked)
}

#[test]
fn software_bvh_structural_single_dontinline_helper_and_clean_capabilities() {
    // Emit a module with 4 BVH call sites mixing 32-bit, 64-bit, A16, and A32.
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, [0x1000, 0, 15, 0x8000_0000]);
    init_vgprs_zero(&mut words, 1, 12);
    words.extend(mimg_bvh(BVH_OP, 16, 1, 4, false));
    words.extend(mimg_bvh(BVH_OP, 20, 1, 4, true));
    words.extend(mimg_bvh(BVH64_OP, 24, 1, 4, false));
    words.extend(mimg_bvh(BVH64_OP, 28, 1, 4, true));
    words.push(0xBF81_0000);
    let prog = build(&words);
    let spec = BvhSpec::rdna2_public_spec();
    let module =
        emit_compute_with_options(&prog, &no_io(), 0, [32, 1, 1], 0, software_options(spec))
            .expect("emit 4-site software bvh");
    validate_vulkan_spirv("bvh_sw_4sites", &module.words);
    assert!(module.texture.is_none());
    assert!(module.required_subgroup_size.is_none());

    let mut fn_controls = Vec::new();
    let mut caps = Vec::new();
    let mut exec_modes = Vec::new();
    let mut call_targets = Vec::new();
    let mut at = 5;
    while at < module.words.len() {
        let count = (module.words[at] >> 16) as usize;
        let op = module.words[at] & 0xFFFF;
        let args = &module.words[at + 1..at + count];
        match op {
            17 => caps.push(args[0]),         // OpCapability
            16 => exec_modes.push(args[1]),   // OpExecutionMode
            54 => fn_controls.push(args[2]),  // OpFunction
            57 => call_targets.push(args[2]), // OpFunctionCall
            _ => {}
        }
        at += count;
    }
    assert_eq!(
        fn_controls,
        vec![FN_CONTROL_DONT_INLINE, 0],
        "expected exactly one DontInline helper + main"
    );
    assert_eq!(call_targets.len(), 4, "4 sites should emit 4 calls");
    assert!(
        call_targets.iter().all(|&t| t == call_targets[0]),
        "all 4 sites must share the single BVH helper"
    );
    // Zero RT capabilities, zero Float16 (9), zero SignedZeroInfNanPreserve (4461),
    // zero DenormPreserve (4464), zero DenormFlushToZero (4460).
    for forbidden in [9u32, 4460, 4461, 4464, 4478, 4479, 4481, 4482] {
        assert!(
            !caps.contains(&forbidden),
            "forbidden capability {forbidden} declared: {caps:?}"
        );
    }
    for forbidden_mode in 4459u32..=4466 {
        assert!(
            !exec_modes.contains(&forbidden_mode),
            "forbidden float-control execution mode {forbidden_mode} declared"
        );
    }

    // All four stages (compute, vertex, fragment, mesh) accept software BVH and pass spirv-val.
    let root = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
        .collect();
    let mut base = Vec::new();
    init_tsharp_s4_to_7(&mut base, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut base, 1, 11);
    base.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));

    let mut comp = base.clone();
    comp.push(0xBF81_0000);
    let m_comp = emit_compute_root_with(
        &build(&comp),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
        software_options(spec),
    )
    .expect("compute sw bvh");
    validate_vulkan_spirv("bvh_sw_stage_compute", &m_comp.words);

    let mut vs = base.clone();
    vs.extend([0xF800_08CF, 0x0F0E_0D0C, 0xBF81_0000]);
    let m_vs = emit_vertex_root_with_options(
        &build(&vs),
        &no_io(),
        &root,
        &bindings,
        VertexOptions::default(),
        &ParamWidths::default(),
        software_options(spec),
    )
    .expect("vertex sw bvh");
    validate_vulkan_spirv("bvh_sw_stage_vertex", &m_vs.words);

    let mut fs = base.clone();
    fs.extend([0xF800_080F, 0x0F0E_0D0C, 0xBF81_0000]);
    let m_fs = emit_fragment_root_with_options(
        &build(&fs),
        &no_io(),
        &root,
        &bindings,
        &ParamWidths::default(),
        software_options(spec),
    )
    .expect("fragment sw bvh");
    validate_vulkan_spirv("bvh_sw_stage_fragment", &m_fs.words);

    let mut mesh_w = vec![0xBE80_0380 | (124 << 16), 0xBF90_0009];
    mesh_w.extend_from_slice(&base);
    mesh_w.push(0xBF81_0000);
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let m_mesh = emit_mesh_root_with_options(
        &build(&mesh_w),
        &no_io(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default(),
        software_options(spec),
    )
    .expect("mesh sw bvh");
    validate_vulkan_spirv("bvh_sw_stage_mesh", &m_mesh.words);
}

#[test]
fn software_bvh_box32_and_box16_differential_matrix() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let module =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit box differential");
    validate_vulkan_spirv("bvh_sw_box_diff", &module.words);

    let bvh_base = 0x0000_0001_0000_1000u64;
    let mut mem = BTreeMap::new();

    // Node 0 (box32 at granules 0..2): 4 boxes along +z out of order with high-bit pointers.
    let c0 = 0x8000_0105u32;
    let c1 = 0xDEAD_BEE5u32;
    let c2 = 0xCAFE_BAB5u32;
    let c3 = 0x1234_5674u32;
    let node_four = write_box32(
        &mut mem,
        bvh_base,
        0,
        [c0, c1, c2, c3],
        [
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
        ],
    );
    // Node 1 (box32 at granules 2..4): reversed order of the same 4 boxes.
    let node_rev = write_box32(
        &mut mem,
        bvh_base,
        2,
        [c3, c2, c1, c0],
        [
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
        ],
    );
    // Node 2 (box32 at granules 4..6): tie + miss between tied hits.
    // Input keys will be [t=5, miss, t=5, t=2] — exercises stability on non-adjacent ties!
    let node_tie = write_box32(
        &mut mem,
        bvh_base,
        4,
        [0x1005, 0x2005, 0x3005, 0x4005],
        [
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0]),
            f32_aabb([10.0, 10.0, 5.0], [11.0, 11.0, 7.0]),
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
        ],
    );
    // Node 3 (box32 at granules 6..8): two ties [10, 10, 1, 20] — the tricky
    // stability permutation that breaks a naive key-only 5-comparator network!
    let node_tie_tricky = write_box32(
        &mut mem,
        bvh_base,
        6,
        [0xA005, 0xB005, 0xC005, 0xD005],
        [
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 13.0]),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 20.0], [1.0, 1.0, 21.0]),
        ],
    );
    // Node 4 (box32 at granules 8..10): special cases — one hit, empty child (with
    // overlapping bounds that must NOT be read!), NaN bound child, zero-thickness box.
    let node_special = write_box32(
        &mut mem,
        bvh_base,
        8,
        [0x1115, u32::MAX, 0x3335, 0x4445],
        [
            f32_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 5.0]),
            f32_aabb([-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]), // empty child
            (
                [0x7FC0_0001, 0, 0],
                [1.0f32.to_bits(), 1.0f32.to_bits(), 5.0f32.to_bits()],
            ), // NaN bound
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 6.0]),              // zero-thickness in z
        ],
    );
    // Node 5 (box32 at granules 10..12): infinite bounds, behind origin, ray-inside, tight box.
    let node_edge = write_box32(
        &mut mem,
        bvh_base,
        10,
        [0x5005, 0x6005, 0x7005, 0x8005],
        [
            f32_aabb([f32::NEG_INFINITY, -1.0, 2.0], [f32::INFINITY, 1.0, 4.0]), // half-space/inf
            f32_aabb([-1.0, -1.0, -5.0], [1.0, 1.0, -1.0]),                      // behind origin
            f32_aabb([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]),                       // contains origin
            f32_aabb([3.0, 7.0, 47.0], [4.0, 8.0, 47.0]),                        // tight box
        ],
    );
    // Node 6 (box32 at granules 12..14): range-class & denormal bounds.
    let node_range = write_box32(
        &mut mem,
        bvh_base,
        12,
        [0x9005, 0x9105, 0x9205, 0x9305],
        [
            // e(lo)=64 (2^64), e(inv)=63 (2^63) -> e_sum=127 (mul Row 5 overflow -> +inf)
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x5F80_0000)],
                [1.0, 1.0, f32::from_bits(0x6000_0000)],
            ),
            // e(lo)=-64 (2^-64), e(inv)=-63 (2^-63) -> e_sum=-127 (mul Row 6 underflow -> +0)
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x1F80_0000)],
                [1.0, 1.0, f32::from_bits(0x2000_0000)],
            ),
            // e(hi)=126 (2^126 = 0x7E80_0000) -> sub Row 6 range class -> +inf
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, f32::from_bits(0x7E80_0000)]),
            // Denormal bounds (flushed to +0)
            (
                [0x0000_0001, 0x8000_0001, 0x0000_0001],
                [0x0000_0002, 0x0000_0002, 1.0f32.to_bits()],
            ),
        ],
    );
    // Node 7 (box16 at granule 14): 4 packed f16 boxes (hits, empty, subnormal, f16 NaN).
    let node_b16 = write_box16(
        &mut mem,
        bvh_base,
        14,
        [0xB160, 0xB161, u32::MAX, 0xB163],
        [
            f16_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f16_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f16_aabb([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]), // empty child
            (
                [0x0001, 0x8001, f32_to_f16(1.0)],
                [f32_to_f16(1.0), f32_to_f16(1.0), f32_to_f16(3.0)],
            ),
        ],
    );
    // Node 8 (box16 at granule 15): f16 NaN bound on child 0, valid hit on child 1.
    let node_b16_nan = write_box16(
        &mut mem,
        bvh_base,
        15,
        [0xB170, 0xB171, u32::MAX, u32::MAX],
        [
            ([0x7E01, 0x0000, 0x0000], [0x3C00, 0x3C00, 0x4400]), // f16 NaN in min.x
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([0; 3], [0; 3]),
            ([0; 3], [0; 3]),
        ],
    );

    let t_sort = make_bvh_tsharp(bvh_base, 15, 0, true, 8);
    let t_unsort = make_bvh_tsharp(bvh_base, 15, 0, false, 8);
    let z_ray = TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);

    let mut cases: Vec<(&str, u64, TestRay, [u32; 4], Option<[u32; 4]>)> = vec![
        // Four hits sorted & reversed produce identical sorted pointers.
        (
            "four_hits_ordered",
            node_four,
            z_ray,
            t_sort,
            Some([c1, c3, c2, c0]),
        ),
        (
            "four_hits_reversed",
            node_rev,
            z_ray,
            t_sort,
            Some([c1, c3, c2, c0]),
        ),
        // Unsorted flag preserves slot order.
        (
            "four_hits_unsorted",
            node_four,
            z_ray,
            t_unsort,
            Some([c0, c1, c2, c3]),
        ),
        // Ties broken stably by child index; miss sorts last.
        (
            "tie_with_miss",
            node_tie,
            z_ray,
            t_sort,
            Some([0x4005, 0x1005, 0x3005, u32::MAX]),
        ),
        // Tricky permutation [10, 10, 1, 20]: must preserve 0xA005 before 0xB005!
        (
            "tie_tricky_stable",
            node_tie_tricky,
            z_ray,
            t_sort,
            Some([0xC005, 0xA005, 0xB005, 0xD005]),
        ),
        // All miss (ray off-axis).
        (
            "all_miss",
            node_four,
            TestRay::from_f32(100.0, [5.0, 5.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // Extent clipping: extent=4.0 hits c1 (t=2) and c3 (t=4 == extent), misses c2 (t=6) and c0 (t=10).
        (
            "extent_boundary",
            node_four,
            TestRay::from_f32(4.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([c1, c3, u32::MAX, u32::MAX]),
        ),
        // Special node: child 0 hits, child 1 empty (skipped), child 2 NaN bound (miss), child 3 zero-thickness hit.
        (
            "special_empty_nan_zerothick",
            node_special,
            z_ray,
            t_sort,
            Some([0x1115, 0x4445, u32::MAX, u32::MAX]),
        ),
        // Parallel to zero-thickness box off-plane -> miss.
        (
            "zero_thick_parallel_off",
            node_special,
            TestRay::from_f32(100.0, [0.0, 0.0, 5.5], [1.0, 0.0, 0.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // Axis-parallel ray on slab boundary (x = -1.0, dir.x = 0 -> 0 * inf = NaN -> R3 skip -> hit!).
        (
            "axis_parallel_on_boundary",
            node_four,
            TestRay::from_f32(100.0, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([c1, c3, c2, c0]),
        ),
        // Axis-parallel ray off slab (x = -1.5, dir.x = 0 -> miss).
        (
            "axis_parallel_off_slab",
            node_four,
            TestRay::from_f32(100.0, [-1.5, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // Negative-inf reciprocal with origin inside & outside.
        (
            "neg_inf_inv_inside",
            node_four,
            TestRay::from_f32_with_inv(
                100.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NEG_INFINITY, f32::INFINITY, 1.0],
            ),
            t_sort,
            Some([c1, c3, c2, c0]),
        ),
        (
            "neg_inf_inv_outside",
            node_four,
            TestRay::from_f32_with_inv(
                100.0,
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NEG_INFINITY, f32::INFINITY, 1.0],
            ),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // All 3 axes skipped (dir=0, origin on corner of child 1) -> [0, extent] hit!
        (
            "all_axes_skipped",
            node_four,
            TestRay::from_f32_with_inv(
                10.0,
                [-1.0, -1.0, 2.0],
                [0.0, 0.0, 0.0],
                [f32::INFINITY, f32::INFINITY, f32::INFINITY],
            ),
            t_sort,
            None,
        ),
        // R1: NaN extent, NaN origin, NaN inv -> all miss.
        (
            "nan_extent",
            node_four,
            TestRay::from_f32(f32::NAN, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        (
            "nan_origin",
            node_four,
            TestRay::from_f32(100.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        (
            "nan_inv",
            node_four,
            TestRay::from_f32_with_inv(
                100.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NAN, 1.0, 1.0],
            ),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // R2: Inf origin -> all miss.
        (
            "inf_origin",
            node_four,
            TestRay::from_f32(100.0, [f32::INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // Edge node: inf bound half-space (0x5005) + origin inside (0x7005, tnear=0); behind (0x6005) misses.
        (
            "edge_inf_inside_behind",
            node_edge,
            TestRay::from_f32(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([0x7005, 0x5005, u32::MAX, u32::MAX]),
        ),
        // Infinite extent (+inf) is legal.
        (
            "inf_extent",
            node_four,
            TestRay::from_f32(f32::INFINITY, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([c1, c3, c2, c0]),
        ),
        // Denormal / -0 extent flushes to +0: only ray-inside box hits!
        (
            "neg_zero_extent",
            node_edge,
            TestRay::from_f32(-0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([0x7005, u32::MAX, u32::MAX, u32::MAX]),
        ),
        (
            "denorm_extent",
            node_edge,
            TestRay::from_f32(f32::from_bits(1), [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([0x7005, u32::MAX, u32::MAX, u32::MAX]),
        ),
        // Negative extent -> all miss.
        (
            "neg_extent",
            node_edge,
            TestRay::from_f32(-1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([u32::MAX; 4]),
        ),
        // Range classes (mul Row 5 overflow, mul Row 6 underflow, sub Row 6 range class, denormals).
        (
            "range_overflow_mul",
            node_range,
            TestRay::from_f32_with_inv(
                f32::INFINITY,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::INFINITY, f32::from_bits(0x5F00_0000)],
            ),
            t_sort,
            None,
        ),
        (
            "range_underflow_mul",
            node_range,
            TestRay::from_f32_with_inv(
                10.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::INFINITY, f32::from_bits(0x2000_0000)],
            ),
            t_sort,
            None,
        ),
        (
            "range_sub_exp126_denorm",
            node_range,
            TestRay::from_f32(
                f32::INFINITY,
                [f32::from_bits(1), f32::from_bits(0x8000_0001), 0.0],
                [0.0, 0.0, 1.0],
            ),
            t_sort,
            None,
        ),
        // box16 cases: sorted, unsorted, subnormal bounds, f16 NaN bound.
        (
            "box16_sorted",
            node_b16,
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            t_sort,
            Some([0xB163, 0xB161, 0xB160, u32::MAX]),
        ),
        (
            "box16_unsorted",
            node_b16,
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            t_unsort,
            Some([0xB160, 0xB161, u32::MAX, 0xB163]),
        ),
        (
            "box16_nan_bound",
            node_b16_nan,
            z_ray,
            t_sort,
            Some([0xB171, u32::MAX, u32::MAX, u32::MAX]),
        ),
    ];

    // Tight box around triangle (3,7,47)-(4,7,47)-(3,8,47) from RFC 0017 §8.2:
    // With A=0 it misses; with A=4 (rdna2_public_spec) it MUST hit!
    let tight_ray = TestRay::from_f32(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0]);
    let mut spec_a0 = spec;
    spec_a0.grow_allowance_steps = Some(0);
    let tight_a0 = ref_box_intersect(spec_a0, &mem, node_edge, tight_ray, t_sort);
    assert!(
        !tight_a0.contains(&0x8005),
        "RFC 0017 §8.2 tight-box regression must miss at A=0, got {tight_a0:08X?}"
    );
    let tight_a4 = ref_box_intersect(spec, &mem, node_edge, tight_ray, t_sort);
    assert!(
        tight_a4.contains(&0x8005),
        "RFC 0017 §8.2 tight-box regression must hit at A=4, got {tight_a4:08X?}"
    );
    cases.push(("tight_box_a4", node_edge, tight_ray, t_sort, Some(tight_a4)));

    // Growth amount tests: g = 0, 1, 255 at exact gap g+A, g+A+1, g+A+2 beyond extent,
    // plus ray inside box with g=255 keeping tnear at +0.
    let base_tnear_key = ref_key(2.0f32.to_bits());
    for g in [0u8, 1, 255] {
        let steps = u32::from(g) + 4;
        let t_grow = make_bvh_tsharp(bvh_base, 15, g, true, 8);
        for (delta, expect_hit) in [(steps, true), (steps + 1, false), (steps + 2, false)] {
            let ext_bits = (base_tnear_key - delta) & 0x7FFF_FFFF; // key->f32 for positive normal
            let ray = TestRay::from_f32(f32::from_bits(ext_bits), [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
            let want = if expect_hit {
                [c1, u32::MAX, u32::MAX, u32::MAX]
            } else {
                [u32::MAX; 4]
            };
            let (got, _, _) =
                eval_software_module(&module.words, &mem, node_four, ray, t_grow, false, false);
            assert_eq!(got, want, "growth g={g} delta={delta}");
            assert_eq!(got, ref_box_intersect(spec, &mem, node_four, ray, t_grow));
            assert_eq!(got, naive_box_intersect(spec, &mem, node_four, ray, t_grow));
        }
    }
    let t_g255 = make_bvh_tsharp(bvh_base, 15, 255, true, 8);
    cases.push((
        "growth_255_inside_clamps_zero",
        node_edge,
        TestRay::from_f32(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        t_g255,
        Some([0x7005, u32::MAX, u32::MAX, u32::MAX]),
    ));

    for (name, ptr, ray, tsharp, explicit_want) in cases {
        let ref_res = ref_box_intersect(spec, &mem, ptr, ray, tsharp);
        let naive_res = naive_box_intersect(spec, &mem, ptr, ray, tsharp);
        assert_eq!(
            ref_res, naive_res,
            "{name}: reference oracle and naive oracle disagreed!"
        );
        if let Some(want) = explicit_want {
            assert_eq!(ref_res, want, "{name}: oracle vs explicit expected");
        }
        let (got, loads, float_ops) =
            eval_software_module(&module.words, &mem, ptr, ray, tsharp, false, false);
        assert_eq!(
            got, ref_res,
            "{name}: SPIR-V interpreter vs reference oracle"
        );
        assert!(float_ops > 0, "{name}: expected checked float ops to run");
        // Verify empty_child bounds were NEVER loaded on node_special or node_b16!
        if ptr == node_special {
            let empty_bounds_start = bvh_base + 8 * 64 + 40;
            let empty_bounds_end = empty_bounds_start + 24;
            assert!(
                !loads
                    .iter()
                    .any(|&a| (empty_bounds_start..empty_bounds_end).contains(&a)),
                "{name}: empty child bounds were loaded! loads={loads:X?}"
            );
        }
        if ptr == node_b16 {
            let empty_bounds_start = bvh_base + 14 * 64 + 40;
            let empty_bounds_end = empty_bounds_start + 12;
            assert!(
                !loads
                    .iter()
                    .any(|&a| (empty_bounds_start..empty_bounds_end).contains(&a)),
                "{name}: box16 empty child bounds were loaded! loads={loads:X?}"
            );
        }
    }
}

#[test]
fn software_bvh_a16_wide64_nsa_and_wave64_equivalence() {
    let spec = BvhSpec::rdna2_public_spec();
    let bvh_base = 0x0000_0001_0000_2000u64;
    let mut mem = BTreeMap::new();
    let ptr32 = write_box32(
        &mut mem,
        bvh_base,
        0,
        [0x1015, 0x2025, 0x3035, u32::MAX],
        [
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 6.0]),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 8.0], [1.0, 1.0, 9.0]),
            f32_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ],
    );
    let ptr16 = write_box16(
        &mut mem,
        bvh_base,
        2,
        [0xA160, 0xA161, 0xA162, u32::MAX],
        [
            f16_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 6.0]),
            f16_aabb([-1.0, -1.0, 1.5], [1.0, 1.0, 3.0]),
            f16_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 4.0]),
            ([0; 3], [0; 3]),
        ],
    );
    let tsharp = make_bvh_tsharp(bvh_base, 3, 0, true, 8);
    // Exact binary16 direction & reciprocal: dir=(0.5, 0.0, 1.0), inv=(2.0, +inf, 1.0).
    let ray = TestRay::from_f32_with_inv(
        10.0,
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 1.0],
        [2.0, f32::INFINITY, 1.0],
    );

    for (wide, a16, nsa, wave64, tag) in [
        (false, false, false, false, "bvh32_a32_seq"),
        (false, true, false, false, "bvh32_a16_seq"),
        (false, false, true, false, "bvh32_a32_nsa"),
        (false, true, true, false, "bvh32_a16_nsa"),
        (true, false, false, false, "bvh64_a32_seq"),
        (true, true, false, false, "bvh64_a16_seq"),
        (true, false, true, false, "bvh64_a32_nsa"),
        (true, true, true, false, "bvh64_a16_nsa"),
        (false, false, false, true, "bvh32_wave64"),
        (true, true, false, true, "bvh64_a16_wave64"),
    ] {
        let prog = build_single_bvh_shader(wide, a16, nsa, wave64);
        let push_dwords = 8 + match (wide, a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let module = emit_compute_with_options(
            &prog,
            &no_io(),
            push_dwords,
            [if wave64 { 64 } else { 32 }, 1, 1],
            0,
            software_options(spec),
        )
        .unwrap_or_else(|e| panic!("{tag}: emit failed: {e:?}"));
        validate_vulkan_spirv(tag, &module.words);

        for ptr in [ptr32, ptr16] {
            let want = ref_box_intersect(spec, &mem, ptr, ray, tsharp);
            let (got, _, _) =
                eval_software_module(&module.words, &mem, ptr, ray, tsharp, wide, a16);
            assert_eq!(got, want, "{tag} ptr=0x{ptr:X}");
        }
    }

    // 64-bit absolute addressing with T#.base_address == 0 (RFC 0017 §5.2):
    // ptr = (bvh_va >> 3) + ptr32.
    let prog64 = build_single_bvh_shader(true, false, false, false);
    let mod64 =
        emit_compute_with_options(&prog64, &no_io(), 20, [32, 1, 1], 0, software_options(spec))
            .expect("emit bvh64 abs");
    let t_abs = make_bvh_tsharp(0, (1u64 << 42) - 1, 0, true, 8);
    let abs_ptr32 = (bvh_base >> 3) + ptr32;
    let abs_ptr16 = (bvh_base >> 3) + ptr16;
    for (p_rel, p_abs) in [(ptr32, abs_ptr32), (ptr16, abs_ptr16)] {
        let want = ref_box_intersect(spec, &mem, p_rel, ray, tsharp);
        let (got, _, _) = eval_software_module(&mod64.words, &mem, p_abs, ray, t_abs, true, false);
        assert_eq!(got, want, "bvh64 base=0 absolute ptr 0x{p_abs:X}");
    }
}

#[test]
fn software_bvh_oob_size_va48_bad_type_nonbox_and_exec_emit_zero_loads() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog64 = build_single_bvh_shader(true, false, false, false);
    let mod64 =
        emit_compute_with_options(&prog64, &no_io(), 20, [32, 1, 1], 0, software_options(spec))
            .expect("emit bvh64 guard");
    validate_vulkan_spirv("bvh_sw_guards", &mod64.words);

    let bvh_base = 0x0000_0001_0000_3000u64;
    let mut mem = BTreeMap::new();
    let ptr_b32 = write_box32(
        &mut mem,
        bvh_base,
        4,
        [0x1115, u32::MAX, u32::MAX, u32::MAX],
        [
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([0.0; 3], [0.0; 3]),
            f32_aabb([0.0; 3], [0.0; 3]),
            f32_aabb([0.0; 3], [0.0; 3]),
        ],
    );
    let ptr_b16 = write_box16(
        &mut mem,
        bvh_base,
        2,
        [0x2224, u32::MAX, u32::MAX, u32::MAX],
        [
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([0; 3], [0; 3]),
            ([0; 3], [0; 3]),
            ([0; 3], [0; 3]),
        ],
    );
    let ray = TestRay::from_f32(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);

    // Size = 2: box16 at granule 2 is in-bounds (1 granule: index 2 <= 2),
    // while box32 at granule 2 (index 2 + 1 = 3 > 2) straddles past Size -> OOB, ZERO loads!
    let t_size2 = make_bvh_tsharp(bvh_base, 2, 0, true, 8);
    let (got_b16, loads_b16, _) =
        eval_software_module(&mod64.words, &mem, ptr_b16, ray, t_size2, true, false);
    assert_eq!(got_b16, [0x2224, u32::MAX, u32::MAX, u32::MAX]);
    assert!(!loads_b16.is_empty());

    let ptr_b32_straddle = (2u64 << 3) | 5;
    let (got_b32_oob, loads_b32_oob, _) = eval_software_module(
        &mod64.words,
        &mem,
        ptr_b32_straddle,
        ray,
        t_size2,
        true,
        false,
    );
    assert_eq!(got_b32_oob, [u32::MAX; 4]);
    assert!(
        loads_b32_oob.is_empty(),
        "straddling box32 past Size must execute zero loads, saw {loads_b32_oob:X?}"
    );

    // Every OOB / bad-descriptor / out-of-scope user node / 48-bit-wrap case
    // MUST return invalid with ZERO physical memory loads!
    let zero_load_cases: [(&str, u64, [u32; 4]); 10] = [
        ("box16_past_size", (3u64 << 3) | 4, t_size2),
        ("tri_tag0_past_size", (3u64 << 3) | 0, t_size2),
        ("tri_tag1_past_size", (3u64 << 3) | 1, t_size2),
        ("tri_tag2_past_size", (3u64 << 3) | 2, t_size2),
        ("tri_tag3_past_size", (3u64 << 3) | 3, t_size2),
        ("ptr64_u64_overflow_idx", 0xFFFF_FFFF_FFFF_FFF5, t_size2),
        (
            "va48_wrap",
            (3u64 << 3) | 5,
            make_bvh_tsharp((1u64 << 48) - 256, 16, 0, true, 8),
        ),
        (
            "runtime_bad_tsharp_type",
            ptr_b16,
            make_bvh_tsharp(bvh_base, 16, 0, true, 4),
        ),
        (
            "user_instance_tag_6",
            (2u64 << 3) | 6,
            make_bvh_tsharp(bvh_base, 16, 0, true, 8),
        ),
        (
            "user_procedural_tag_7",
            (2u64 << 3) | 7,
            make_bvh_tsharp(bvh_base, 16, 0, true, 8),
        ),
    ];
    for (name, ptr, tsharp) in zero_load_cases {
        let (got, loads, _) =
            eval_software_module(&mod64.words, &mem, ptr, ray, tsharp, true, false);
        assert_eq!(got, [u32::MAX; 4], "{name}: expected invalid");
        assert!(
            loads.is_empty(),
            "{name}: expected zero physical loads, saw {loads:X?}"
        );
        assert_eq!(
            got,
            ref_bvh_intersect(spec, &mem, ptr, ray, tsharp),
            "{name}"
        );
    }

    // EXEC-masked test: even lanes active (execute box32 hit), odd lanes inactive
    // (preserve SENTINELS and perform ZERO physical loads!).
    let mut exec_words = Vec::new();
    // Load addr from push s[8:18] into v[1:11].
    for i in 0..11u32 {
        exec_words.push(0x7E00_0200 | ((1 + i) << 17) | (8 + i));
    }
    // Prefill v[16:19] with SENTINELS.
    for (i, &s) in SENTINELS.iter().enumerate() {
        exec_words.push(0x7E00_02FF | ((16 + i as u32) << 17));
        exec_words.push(s);
    }
    // Save EXEC, mask to even lanes (tid & 1 == 0), issue BVH, restore EXEC.
    exec_words.push(0xBE80_047E | (20 << 16)); // s_mov_b64 s[20:21], exec
    exec_words.push(0x3628_0081); // v_and_b32 v20, 1, v0
    exec_words.push(0x7DA4_2880); // v_cmpx_eq_u32 0, v20
    exec_words.extend(mimg_bvh(BVH_OP, 16, 1, 4, false));
    exec_words.push(0xBEFE_0414); // s_mov_b64 exec, s[20:21]
    exec_words.push(0x7E00_0280 | (21 << 17)); // v_mov_b32 v21, 0
    for i in 0..4u32 {
        exec_words.push(0xDC70_8000 | (4 * i));
        exec_words.push(((16 + i) << 8) | 21);
    }
    exec_words.push(0xBF81_0000);
    let exec_prog = build(&exec_words);
    let exec_mod = emit_compute_with_options(
        &exec_prog,
        &tid_io(&exec_prog),
        19,
        [32, 1, 1],
        0,
        software_options(spec),
    )
    .expect("emit exec masked software bvh");
    validate_vulkan_spirv("bvh_sw_exec_masked", &exec_mod.words);

    let t_ok = make_bvh_tsharp(bvh_base, 16, 0, true, 8);
    let out_addr = 0x0000_0003_0000_0000u64;
    let push = pack_bvh_push(out_addr, t_ok, ptr_b32, ray, false, false);
    for lane in 0..4u32 {
        let mut env = Env::new(push.clone(), [lane, 0, 0], mem.clone());
        run_spirv(&exec_mod.words, &mut env);
        let got: [u32; 4] = std::array::from_fn(|i| {
            env.memory
                .get(&(out_addr + 4 * i as u64))
                .copied()
                .expect("exec store")
        });
        if lane % 2 == 0 {
            assert_eq!(
                got,
                [0x1115, u32::MAX, u32::MAX, u32::MAX],
                "active lane {lane}"
            );
            assert!(
                !env.phys_loads.is_empty(),
                "active lane {lane} must load node"
            );
        } else {
            assert_eq!(
                got, SENTINELS,
                "inactive lane {lane} must preserve sentinels"
            );
            assert!(
                env.phys_loads.is_empty(),
                "inactive lane {lane} must execute zero physical loads, saw {:X?}",
                env.phys_loads
            );
        }
    }
    // Same EXEC-masked check on a triangle node: even lanes hit, odd lanes keep
    // SENTINELS and execute ZERO physical memory loads!
    let ptr_tri = write_tri_node(
        &mut mem,
        bvh_base,
        6,
        [
            [-1.0, -1.0, 1.0],
            [2.0, -1.0, 1.0],
            [-1.0, 2.0, 1.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0x0000_0709,
    )[0];
    let push_tri = pack_bvh_push(out_addr, t_ok, ptr_tri, ray, false, false);
    let want_tri = ref_tri_intersect(spec, &mem, ptr_tri, ray, t_ok);
    assert_eq!(want_tri[3], 1, "active triangle lane must hit");
    for lane in 0..4u32 {
        let mut env = Env::new(push_tri.clone(), [lane, 0, 0], mem.clone());
        run_spirv(&exec_mod.words, &mut env);
        let got: [u32; 4] = std::array::from_fn(|i| {
            env.memory
                .get(&(out_addr + 4 * i as u64))
                .copied()
                .expect("exec tri store")
        });
        if lane % 2 == 0 {
            assert_eq!(got, want_tri, "active tri lane {lane}");
            assert!(
                !env.phys_loads.is_empty(),
                "active tri lane {lane} must load node"
            );
        } else {
            assert_eq!(
                got, SENTINELS,
                "inactive tri lane {lane} must preserve sentinels"
            );
            assert!(
                env.phys_loads.is_empty(),
                "inactive tri lane {lane} must execute zero physical loads, saw {:X?}",
                env.phys_loads
            );
        }
    }
}

// ============================================================================
// RFC 0017 BV3: Watertight triangle oracle, independent naive cross-check,
// differential tests (modes 0 & 1, tags 0..=3, T1-T3), 4,096-ray shared-edge
// watertightness fan, and 2-level BVH stack-walk proof.
// ============================================================================

fn make_bvh_tsharp_mode(
    base_addr: u64,
    size_42: u64,
    grow: u8,
    sort: bool,
    tri_mode1: bool,
    ty: u8,
) -> [u32; 4] {
    let mut t = make_bvh_tsharp(base_addr, size_42, grow, sort, ty);
    if tri_mode1 {
        t[3] |= 1u32 << 24;
    }
    t
}

fn write_tri_node(
    mem: &mut BTreeMap<u64, u32>,
    base_addr: u64,
    granule_idx: u64,
    verts: [[f32; 3]; 5],
    tri_id: u32,
) -> [u64; 4] {
    let addr = base_addr + granule_idx * 64;
    for (vi, v) in verts.iter().enumerate() {
        for (a, &c) in v.iter().enumerate() {
            mem.insert(addr + (vi * 12 + a * 4) as u64, c.to_bits());
        }
    }
    mem.insert(addr + 60, tri_id);
    std::array::from_fn(|tag| (granule_idx << 3) | tag as u64)
}

fn write_tri_node_bits(
    mem: &mut BTreeMap<u64, u32>,
    base_addr: u64,
    granule_idx: u64,
    verts: [[u32; 3]; 5],
    tri_id: u32,
) -> [u64; 4] {
    let addr = base_addr + granule_idx * 64;
    for (vi, v) in verts.iter().enumerate() {
        for (a, &bits) in v.iter().enumerate() {
            mem.insert(addr + (vi * 12 + a * 4) as u64, bits);
        }
    }
    mem.insert(addr + 60, tri_id);
    std::array::from_fn(|tag| (granule_idx << 3) | tag as u64)
}

/// Conditional exact power-of-two XY rescale matching `tri.rs` for tiny sheared
/// coordinates (`0 < exp_m < 97`, i.e. `2^-126 <= max(|x|, |y|) < 2^-30`).
fn ref_rescale_tri_xy(a: &mut [u32; 3], b: &mut [u32; 3], c: &mut [u32; 3]) {
    let exp = |x: u32| (x & 0x7F80_0000) >> 23;
    let exp_m = exp(a[0])
        .max(exp(a[1]))
        .max(exp(b[0]))
        .max(exp(b[1]))
        .max(exp(c[0]))
        .max(exp(c[1]));
    if exp_m > 0 && exp_m < 97 {
        let shift_bits = (127 - exp_m) << 23;
        for v in [a, b, c] {
            for coord in &mut v[..2] {
                if exp(*coord) != 0 {
                    *coord = coord.wrapping_add(shift_bits);
                }
            }
        }
    }
}

/// Pure-Rust RFC 0017 §5.4–§5.6 triangle intersection oracle.
fn ref_tri_intersect(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_40 = u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32);
    let base_addr = base_40 << 8;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);
    let tri_mode1 = ((tsharp[3] >> 24) & 1) != 0;

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let tri_idx = ty.wrapping_sub(spec.tri_node_type.unwrap());
    if tri_idx >= 4 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(spec.tri_size.unwrap());
    let granules = node_size / granule;
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(granules - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let byte_off = gran_idx * granule;
    let Some(node_addr) = (if spec.pointer_base_relative.unwrap() {
        base_addr.checked_add(byte_off)
    } else {
        Some(byte_off)
    }) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let v_base = spec.tri_vertex_offsets.unwrap();
    let v_all = [
        v_base[0],
        v_base[1],
        v_base[2],
        v_base[2] + 12,
        v_base[2] + 24,
    ];
    let tri_offs = match tri_idx {
        0 => [v_all[0], v_all[1], v_all[2]],
        1 => [v_all[1], v_all[3], v_all[2]],
        2 => [v_all[2], v_all[3], v_all[4]],
        _ => [v_all[2], v_all[4], v_all[0]],
    };
    let load_v = |off: u32| -> [u32; 3] {
        std::array::from_fn(|a| {
            mem.get(&(node_addr + u64::from(off + 4 * a as u32)))
                .copied()
                .unwrap_or(0)
        })
    };
    let va = load_v(tri_offs[0]);
    let vb = load_v(tri_offs[1]);
    let vc = load_v(tri_offs[2]);
    let tri_id_word = mem
        .get(&(node_addr + u64::from(spec.tri_id_offset.unwrap())))
        .copied()
        .unwrap_or(0);

    // Dominant axis kz on |dir| keys (lowest index on tie).
    let abs_d = ray.dir.map(|d| ref_canon(d) & 0x7FFF_FFFF);
    let mut kz = 0usize;
    if abs_d[1] > abs_d[kz] {
        kz = 1;
    }
    if abs_d[2] > abs_d[kz] {
        kz = 2;
    }
    let mut kx = (kz + 1) % 3;
    let mut ky = (kz + 2) % 3;
    if (ref_canon(ray.dir[kz]) & 0x8000_0000) != 0 {
        std::mem::swap(&mut kx, &mut ky);
    }

    // T1 & T2 guards.
    let non_fin = |x: u32| (x & 0x7FFF_FFFF) >= BVH_POS_INF;
    let t12_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&x| non_fin(x))
        || ray.dir.iter().any(|&x| non_fin(x))
        || va.iter().any(|&x| non_fin(x))
        || vb.iter().any(|&x| non_fin(x))
        || vc.iter().any(|&x| non_fin(x))
        || ref_is_zero(ray.dir[kz])
        || non_fin(ray.inv[kz])
        || ref_is_zero(ray.inv[kz]);
    if t12_bad {
        return if tri_mode1 {
            [0x7F80_0000, 0x3F80_0000, 0, 0]
        } else {
            [0, 0, 0, 0]
        };
    }

    let inv_z = ray.inv[kz];
    let sx = ref_checked_mul(ray.dir[kx], inv_z);
    let sy = ref_checked_mul(ray.dir[ky], inv_z);

    let shear = |v: [u32; 3]| -> [u32; 3] {
        let tx = ref_checked_sub(v[kx], ray.orig[kx]);
        let ty = ref_checked_sub(v[ky], ray.orig[ky]);
        let tz = ref_checked_sub(v[kz], ray.orig[kz]);
        let xs = ref_checked_sub(tx, ref_checked_mul(sx, tz));
        let ys = ref_checked_sub(ty, ref_checked_mul(sy, tz));
        let zs = ref_checked_mul(inv_z, tz);
        [xs, ys, zs]
    };
    let mut a = shear(va);
    let mut b = shear(vb);
    let mut c = shear(vc);
    ref_rescale_tri_xy(&mut a, &mut b, &mut c);

    let u = ref_checked_sub(ref_checked_mul(b[0], c[1]), ref_checked_mul(b[1], c[0]));
    let v = ref_checked_sub(ref_checked_mul(c[0], a[1]), ref_checked_mul(c[1], a[0]));
    let w = ref_checked_sub(ref_checked_mul(a[0], b[1]), ref_checked_mul(a[1], b[0]));

    let t_denom = ref_checked_add(ref_checked_add(u, v), w);
    let t_num = ref_checked_add(
        ref_checked_add(ref_checked_mul(u, a[2]), ref_checked_mul(v, b[2])),
        ref_checked_mul(w, c[2]),
    );

    let ext_canon = ref_canon(ray.extent);
    let abs_t_denom = t_denom & 0x7FFF_FFFF;
    let max_t_num = ref_checked_mul(ext_canon, abs_t_denom);

    let is_fin = |x: u32| (x & 0x7FFF_FFFF) < BVH_POS_INF;
    let all_fin = is_fin(u)
        && is_fin(v)
        && is_fin(w)
        && is_fin(t_denom)
        && is_fin(t_num)
        && !ref_is_nan(max_t_num);
    let ge0 = |x: u32| (x & 0x8000_0000) == 0;
    let le0 = |x: u32| (x & 0x8000_0000) != 0 || x == 0;
    let edges_ok = (ge0(u) && ge0(v) && ge0(w)) || (le0(u) && le0(v) && le0(w));
    let denom_nz = t_denom != 0;
    let t_sign_ok = t_num == 0 || ((t_num & 0x8000_0000) == (t_denom & 0x8000_0000));
    let ext_nonneg = (ext_canon & 0x8000_0000) == 0;
    let dist_ok = ref_key(t_num & 0x7FFF_FFFF) <= ref_key(max_t_num);

    let hit = all_fin && edges_ok && denom_nz && t_sign_ok && ext_nonneg && dist_ok;
    if tri_mode1 {
        if !hit {
            return [0x7F80_0000, 0x3F80_0000, 0, 0];
        }
        let byte = (tri_id_word >> (8 * tri_idx)) & 0xFF;
        let sel = |src: u32| match src & 3 {
            0 => u,
            1 => v,
            2 => w,
            _ => 0,
        };
        [t_num, t_denom, sel(byte), sel(byte >> 2)]
    } else {
        [t_num, t_denom, tri_id_word, u32::from(hit)]
    }
}

/// Unified RFC 0017 §5 BVH oracle covering `box16`, `box32`, and `triangle` (`0..=3`).
fn ref_bvh_intersect(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    if ty == spec.box16_node_type.unwrap() || ty == spec.box_node_type.unwrap() {
        ref_box_intersect(spec, mem, ptr, ray, tsharp)
    } else if ty.wrapping_sub(spec.tri_node_type.unwrap()) < 4 {
        ref_tri_intersect(spec, mem, ptr, ray, tsharp)
    } else {
        spec.invalid.unwrap()
    }
}

/// Independent naive triangle oracle (RFC 0017 §8.3) written with explicit
/// axis-table lookup and float-sign checks on finite values to cross-check
/// `ref_tri_intersect`.
fn naive_tri_intersect(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let tag = (ptr & 7) as usize;
    if tag >= 4 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);
    let gran_idx = ptr >> 3;
    if gran_idx > size_42 {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * 64) else {
        return invalid;
    };
    if node_addr.checked_add(64).is_none_or(|e| e > (1u64 << 48)) {
        return invalid;
    }

    let verts5: [[u32; 3]; 5] = std::array::from_fn(|vi| {
        std::array::from_fn(|a| {
            mem.get(&(node_addr + (vi * 12 + a * 4) as u64))
                .copied()
                .unwrap_or(0)
        })
    });
    let tri_table = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
    let [i0, i1, i2] = tri_table[tag];
    let tris = [verts5[i0], verts5[i1], verts5[i2]];
    let tri_id = mem.get(&(node_addr + 60)).copied().unwrap_or(0);

    // Dominant axis via key comparison.
    let k = ray.dir.map(|d| ref_key(ref_canon(d) & 0x7FFF_FFFF));
    let kz = if k[0] >= k[1] && k[0] >= k[2] {
        0
    } else if k[1] >= k[2] {
        1
    } else {
        2
    };
    let (kx, ky) = match (kz, (ref_canon(ray.dir[kz]) & 0x8000_0000) != 0) {
        (0, false) => (1, 2),
        (0, true) => (2, 1),
        (1, false) => (2, 0),
        (1, true) => (0, 2),
        (_, false) => (0, 1),
        (_, true) => (1, 0),
    };

    let any_bad_t12 = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&x| ref_is_nan(x) || ref_is_inf(x))
        || ray.dir.iter().any(|&x| ref_is_nan(x) || ref_is_inf(x))
        || tris
            .iter()
            .flatten()
            .any(|&x| ref_is_nan(x) || ref_is_inf(x))
        || ref_is_zero(ray.dir[kz])
        || ref_is_nan(ray.inv[kz])
        || ref_is_inf(ray.inv[kz])
        || ref_is_zero(ray.inv[kz]);
    let tri_mode1 = ((tsharp[3] >> 24) & 1) != 0;
    if any_bad_t12 {
        return if tri_mode1 {
            [0x7F80_0000, 0x3F80_0000, 0, 0]
        } else {
            [0; 4]
        };
    }

    let inv_z = ray.inv[kz];
    let sx = ref_checked_mul(ray.dir[kx], inv_z);
    let sy = ref_checked_mul(ray.dir[ky], inv_z);

    let mut p = [[0u32; 3]; 3];
    for (ti, v) in tris.iter().enumerate() {
        let dx = ref_checked_sub(v[kx], ray.orig[kx]);
        let dy = ref_checked_sub(v[ky], ray.orig[ky]);
        let dz = ref_checked_sub(v[kz], ray.orig[kz]);
        p[ti][0] = ref_checked_sub(dx, ref_checked_mul(sx, dz));
        p[ti][1] = ref_checked_sub(dy, ref_checked_mul(sy, dz));
        p[ti][2] = ref_checked_mul(inv_z, dz);
    }
    let [mut p0, mut p1, mut p2] = p;
    ref_rescale_tri_xy(&mut p0, &mut p1, &mut p2);
    p = [p0, p1, p2];

    let e0 = ref_checked_sub(
        ref_checked_mul(p[1][0], p[2][1]),
        ref_checked_mul(p[1][1], p[2][0]),
    );
    let e1 = ref_checked_sub(
        ref_checked_mul(p[2][0], p[0][1]),
        ref_checked_mul(p[2][1], p[0][0]),
    );
    let e2 = ref_checked_sub(
        ref_checked_mul(p[0][0], p[1][1]),
        ref_checked_mul(p[0][1], p[1][0]),
    );
    let det = ref_checked_add(ref_checked_add(e0, e1), e2);
    let t_scaled = ref_checked_add(
        ref_checked_add(ref_checked_mul(e0, p[0][2]), ref_checked_mul(e1, p[1][2])),
        ref_checked_mul(e2, p[2][2]),
    );
    let ext_c = ref_canon(ray.extent);
    let upper = ref_checked_mul(ext_c, det & 0x7FFF_FFFF);

    let hit = if [e0, e1, e2, det, t_scaled]
        .iter()
        .any(|&x| ref_is_nan(x) || ref_is_inf(x))
        || ref_is_nan(upper)
        || det == 0
        || f32::from_bits(ext_c) < 0.0
    {
        false
    } else {
        let (f0, f1, f2) = (f32::from_bits(e0), f32::from_bits(e1), f32::from_bits(e2));
        let (fd, ft) = (f32::from_bits(det), f32::from_bits(t_scaled));
        let edges = (f0 >= 0.0 && f1 >= 0.0 && f2 >= 0.0) || (f0 <= 0.0 && f1 <= 0.0 && f2 <= 0.0);
        let sign = ft == 0.0 || (ft > 0.0) == (fd > 0.0);
        let dist = ft.abs() <= f32::from_bits(upper);
        edges && sign && dist
    };

    if tri_mode1 {
        if !hit {
            return [0x7F80_0000, 0x3F80_0000, 0, 0];
        }
        let b = (tri_id >> (tag * 8)) & 0xFF;
        let pick = |s: u32| [e0, e1, e2, 0][(s & 3) as usize];
        [t_scaled, det, pick(b), pick(b >> 2)]
    } else {
        [t_scaled, det, tri_id, u32::from(hit)]
    }
}

#[test]
fn software_bvh_triangle_spec_incomplete_or_invalid_fails_closed() {
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut words, 1, 11);
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0xBF81_0000);

    let full = BvhSpec::rdna2_public_spec();
    let bad_specs: [(&str, fn(&mut BvhSpec)); 11] = [
        ("missing_tri_node_type", |s| s.tri_node_type = None),
        ("missing_tri_size", |s| s.tri_size = None),
        ("missing_tri_vertex_offsets", |s| {
            s.tri_vertex_offsets = None
        }),
        ("missing_tri_id_offset", |s| s.tri_id_offset = None),
        ("missing_tri_formula", |s| s.tri_formula = None),
        ("tri_size_not_granule_multiple", |s| s.tri_size = Some(32)),
        ("tri_vertex_oob", |s| {
            s.tri_vertex_offsets = Some([0, 12, 40])
        }),
        ("tri_vertex_unaligned", |s| {
            s.tri_vertex_offsets = Some([2, 12, 24])
        }),
        ("tri_id_oob", |s| s.tri_id_offset = Some(64)),
        ("tri_formula_unsupported", |s| s.tri_formula = Some(1)),
        ("tri_tag_collides_box16", |s| s.tri_node_type = Some(2)),
    ];
    for (name, mutate) in bad_specs {
        let mut s = full;
        mutate(&mut s);
        let prog = build(&words);
        match emit_compute_with_options(&prog, &no_io(), 0, [1, 1, 1], 0, software_options(s)) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "bvh node spec", "{name}");
            }
            other => panic!("{name}: expected bvh node spec, got {other:?}"),
        }
    }
}

#[test]
fn software_bvh_triangle_differential_matrix_modes_0_and_1() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let module =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit tri differential");
    validate_vulkan_spirv("bvh_sw_tri_diff", &module.words);

    // Verify ZERO OpFDiv (136) in emitted module!
    let mut at = 5;
    while at < module.words.len() {
        let count = (module.words[at] >> 16) as usize;
        let op = module.words[at] & 0xFFFF;
        assert_ne!(op, 136, "software BVH helper must emit ZERO OpFDiv!");
        at += count;
    }

    let bvh_base = 0x0000_0001_0000_4000u64;
    let mut mem = BTreeMap::new();

    // Node 0: 4 compressed triangles (tags 0..=3) sharing v0..v4 with distinct
    // per-tag swizzles in triangle_id:
    //   byte 0 (tag 0): 0x09 (I_SRC=1 -> V, J_SRC=2 -> W, identity)
    //   byte 1 (tag 1): 0x06 (I_SRC=2 -> W, J_SRC=1 -> V, swapped)
    //   byte 2 (tag 2): 0x04 (I_SRC=0 -> U, J_SRC=1 -> V)
    //   byte 3 (tag 3): 0x0F (I_SRC=3 -> 0, J_SRC=3 -> 0, out-of-range clamp)
    let tri_id_swiz = 0x0F_04_06_09u32;
    let t_quad = write_tri_node(
        &mut mem,
        bvh_base,
        0,
        [
            [0.0, 0.0, 1.0],  // v0
            [2.0, 0.0, 1.0],  // v1
            [0.0, 2.0, 1.0],  // v2
            [2.0, 2.0, 1.0],  // v3
            [-2.0, 2.0, 1.0], // v4
        ],
        tri_id_swiz,
    );
    // Node 1: Degenerate (collinear) triangle on tag 0, zero-area coincident on tag 1.
    let t_degen = write_tri_node(
        &mut mem,
        bvh_base,
        1,
        [
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        0x0909_0909,
    );
    // Node 2: NaN vertex (tag 0) and Inf vertex (tag 1 -> uses v3).
    let t_special_v = write_tri_node_bits(
        &mut mem,
        bvh_base,
        2,
        [
            [0x7FC0_0001, 0, 1.0f32.to_bits()],
            [2.0f32.to_bits(), 0, 1.0f32.to_bits()],
            [0, 2.0f32.to_bits(), 1.0f32.to_bits()],
            [f32::INFINITY.to_bits(), 2.0f32.to_bits(), 1.0f32.to_bits()],
            [0; 3],
        ],
        0x1234_5678,
    );
    // Node 3: Huge coordinates triggering T3 product overflow (mul Row 5 -> Inf, hit_status=0).
    let huge = f32::from_bits(0x6000_0000); // 2^65 -> huge*huge overflows Row 5!
    let t_overflow = write_tri_node(
        &mut mem,
        bvh_base,
        3,
        [
            [0.0, 0.0, 1.0],
            [huge, 0.0, 1.0],
            [0.0, huge, 1.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0x0909_0909,
    );
    // Node 4: Tilted 3D triangle for oblique / negative dominant-axis tests.
    let t_oblique = write_tri_node(
        &mut mem,
        bvh_base,
        4,
        [
            [3.0, 7.0, 47.0],
            [4.0, 7.0, 47.0],
            [3.0, 8.0, 47.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0x0000_0009,
    );

    let t_m0 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, false, 8);
    let t_m1 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, true, 8);

    let cases: Vec<(&str, u64, TestRay)> = vec![
        // Interior hit on tag 0 (RFC 0017 §8.2 canonical triangle).
        (
            "interior_tag0",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        // Tag 1 (v1, v3, v2), tag 2 (v2, v3, v4), tag 3 (v2, v4, v0).
        (
            "interior_tag1_swapped_swizzle",
            t_quad[1],
            TestRay::from_f32(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "interior_tag2_u_swizzle",
            t_quad[2],
            TestRay::from_f32(10.0, [0.5, 1.9, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "interior_tag3_oob_swizzle_zero",
            t_quad[3],
            TestRay::from_f32(10.0, [-0.5, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        // Miss past each of the three edges.
        (
            "miss_past_e0",
            t_quad[0],
            TestRay::from_f32(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "miss_past_e1",
            t_quad[0],
            TestRay::from_f32(10.0, [-0.25, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "miss_past_e2",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, -0.25, 0.0], [0.0, 0.0, 1.0]),
        ),
        // Back face (opposite direction): MUST hit with negated t_denom!
        (
            "back_face_hit",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 2.0], [0.0, 0.0, -1.0]),
        ),
        // Ray on exact edge -> edge function cancels to canonical 0x0000_0000 (never -0.0)!
        (
            "exact_edge_zero_canonical",
            t_quad[0],
            TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        // Ray at origin (t == 0) on both front face and back face!
        (
            "at_origin_front",
            t_quad[0],
            TestRay::from_f32(0.0, [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]),
        ),
        (
            "at_origin_back",
            t_quad[0],
            TestRay::from_f32(0.0, [0.5, 0.5, 1.0], [0.0, 0.0, -1.0]),
        ),
        // Behind origin (t < 0), exact extent (t == 1), beyond extent (t > extent).
        (
            "behind_origin",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 2.0], [0.0, 0.0, 1.0]),
        ),
        (
            "at_exact_extent",
            t_quad[0],
            TestRay::from_f32(1.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "beyond_extent",
            t_quad[0],
            TestRay::from_f32(0.999, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "negative_extent",
            t_quad[0],
            TestRay::from_f32(-1.0, [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]),
        ),
        (
            "neg_zero_extent_at_plane",
            t_quad[0],
            TestRay::from_f32(-0.0, [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]),
        ),
        (
            "denorm_extent_at_plane",
            t_quad[0],
            TestRay::from_f32(f32::from_bits(1), [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]),
        ),
        // Infinite extent (+inf): hits inside, misses outside, misses parallel!
        (
            "inf_extent_hit",
            t_quad[0],
            TestRay::from_f32(f32::INFINITY, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "inf_extent_miss",
            t_quad[0],
            TestRay::from_f32(f32::INFINITY, [3.0, 3.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        // Parallel ray (t_denom == 0) & degenerate triangles.
        (
            "parallel_ray",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 1.0], [1.0, 0.0, 0.0]),
        ),
        (
            "parallel_ray_inf_extent",
            t_quad[0],
            TestRay::from_f32(f32::INFINITY, [0.5, 0.5, 1.0], [1.0, 0.0, 0.0]),
        ),
        (
            "degenerate_collinear",
            t_degen[0],
            TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "degenerate_coincident",
            t_degen[1],
            TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        // T1 & T2: NaN / Inf / zero direction / zero or Inf dominant inv -> [0; 4].
        (
            "t1_nan_extent",
            t_quad[0],
            TestRay::from_f32(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "t1_nan_origin",
            t_quad[0],
            TestRay::from_f32(10.0, [f32::NAN, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "t1_nan_dir",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, f32::NAN, 1.0]),
        ),
        (
            "t1_nan_dom_inv",
            t_quad[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5, 0.5, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, f32::NAN],
            ),
        ),
        (
            "t1_nan_vertex",
            t_special_v[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "t2_inf_origin",
            t_quad[0],
            TestRay::from_f32(10.0, [f32::INFINITY, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "t2_inf_dir",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, f32::INFINITY]),
        ),
        (
            "t2_inf_vertex",
            t_special_v[1],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "t2_zero_dir",
            t_quad[0],
            TestRay::from_f32_with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ),
        (
            "t2_denorm_dir",
            t_quad[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5, 0.5, 0.0],
                [f32::from_bits(1), 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ),
        ),
        (
            "t2_inf_dom_inv",
            t_quad[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5, 0.5, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, f32::INFINITY],
            ),
        ),
        (
            "t2_zero_dom_inv",
            t_quad[0],
            TestRay::from_f32_with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]),
        ),
        // Non-dominant inv_dir with NaN/Inf/0 MUST be ignored (still hits!).
        (
            "nondom_inv_nan_inf_ignored",
            t_quad[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5, 0.5, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NAN, f32::NEG_INFINITY, 1.0],
            ),
        ),
        // T3 overflow in intermediate chain -> Inf word, hit_status=0.
        (
            "t3_chain_overflow",
            t_overflow[0],
            TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        // T3 max_t_num overflow (finite large extent) passes finite |t_num|!
        (
            "t3_max_t_num_overflow_hits",
            t_quad[0],
            TestRay::from_f32(
                f32::from_bits(0x7E00_0000),
                [0.5, 0.5, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        // Dominant axis ties & negative dominant axes (-x, -y, +x, +y).
        (
            "dom_tie_xyz",
            t_quad[0],
            TestRay::from_f32(10.0, [-0.5, -0.5, 0.0], [1.0, 1.0, 1.0]),
        ),
        (
            "dom_neg_x",
            t_quad[0],
            TestRay::from_f32(10.0, [2.5, 0.5, 0.0], [-2.0, 0.0, 1.0]),
        ),
        (
            "dom_neg_y",
            t_quad[0],
            TestRay::from_f32(10.0, [0.5, 2.5, 0.0], [0.0, -2.0, 1.0]),
        ),
        // RFC 0017 §8.2 tight-box triangle (3,7,47)-(4,7,47)-(3,8,47).
        (
            "tight_box_triangle",
            t_oblique[0],
            TestRay::from_f32(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0]),
        ),
    ];

    for (name, ptr, ray) in &cases {
        for (mode_label, tsharp) in [("mode0", t_m0), ("mode1", t_m1)] {
            let ref_res = ref_tri_intersect(spec, &mem, *ptr, *ray, tsharp);
            let naive_res = naive_tri_intersect(spec, &mem, *ptr, *ray, tsharp);
            assert_eq!(
                ref_res, naive_res,
                "{name}/{mode_label}: ref vs naive oracle disagreed"
            );
            let (got, _, float_ops) =
                eval_software_module(&module.words, &mem, *ptr, *ray, tsharp, false, false);
            assert_eq!(got, ref_res, "{name}/{mode_label}: SPIR-V vs oracle");
            assert!(float_ops > 0, "{name}/{mode_label}: expected float ops");
        }
    }

    // Explicit semantic checks on key cases:
    // 1. Interior hit front vs back face: both hit, opposite t_denom sign, exact t=1.0, I=0.25, J=0.25.
    let front_m0 = ref_tri_intersect(spec, &mem, t_quad[0], cases[0].2, t_m0);
    let front_m1 = ref_tri_intersect(spec, &mem, t_quad[0], cases[0].2, t_m1);
    let back_m0 = ref_tri_intersect(spec, &mem, t_quad[0], cases[7].2, t_m0);
    assert_eq!(front_m0[2], tri_id_swiz);
    assert_eq!(front_m0[3], 1);
    assert_eq!(back_m0[3], 1);
    assert!(f32::from_bits(front_m0[1]) > 0.0);
    assert!(f32::from_bits(back_m0[1]) < 0.0);
    assert_eq!(
        f32::from_bits(front_m0[0]) / f32::from_bits(front_m0[1]),
        1.0
    );
    assert_eq!(f32::from_bits(back_m0[0]) / f32::from_bits(back_m0[1]), 1.0);
    assert_eq!(
        f32::from_bits(front_m1[2]) / f32::from_bits(front_m1[1]),
        0.25
    );
    assert_eq!(
        f32::from_bits(front_m1[3]) / f32::from_bits(front_m1[1]),
        0.25
    );
    // Third barycentric coordinate = (t_denom - I_num - J_num) / t_denom = 0.5.
    let third =
        (f32::from_bits(front_m1[1]) - f32::from_bits(front_m1[2]) - f32::from_bits(front_m1[3]))
            / f32::from_bits(front_m1[1]);
    assert_eq!(third, 0.5);

    // 2. Exact edge hit produces canonical 0x0000_0000 (never 0x8000_0000) for U (edge opposite v0).
    let edge_m0 = ref_tri_intersect(spec, &mem, t_quad[0], cases[8].2, t_m0);
    assert_eq!(edge_m0[3], 1, "edge hit must succeed");
    // Using tag 2's U-swizzle check on edge: verify canonical zero on mode 1 too.
    let edge_u_ray = TestRay::from_f32(10.0, [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]); // W == 0 (edge v0-v1)
    let edge_u_m1 = ref_tri_intersect(spec, &mem, t_quad[0], edge_u_ray, t_m1);
    assert_eq!(
        edge_u_m1[3], 0x0000_0000,
        "cancelled edge function must be +0 (0x0000_0000), never -0"
    );

    // 3. Infinite extent hit matches finite extent bit-for-bit!
    let inf_m0 = ref_tri_intersect(spec, &mem, t_quad[0], cases[17].2, t_m0);
    assert_eq!(inf_m0, front_m0);
    let inf_miss = ref_tri_intersect(spec, &mem, t_quad[0], cases[18].2, t_m0);
    assert_eq!(inf_miss[3], 0);

    // 4. T1/T2 cases return [0; 4] in mode 0 and [+Inf, 1.0, 0, 0] in mode 1;
    //    every miss (including T3 geometric/distance/degenerate/overflow) returns
    //    [+Inf, 1.0, 0, 0] in mode 1.
    for &(name, ptr, ray) in &cases {
        let m0 = ref_tri_intersect(spec, &mem, ptr, ray, t_m0);
        let m1 = ref_tri_intersect(spec, &mem, ptr, ray, t_m1);
        if name.starts_with("t1_") || name.starts_with("t2_") {
            assert_eq!(m0, [0; 4], "{name} mode0");
            assert_eq!(m1, [0x7F80_0000, 0x3F80_0000, 0, 0], "{name} mode1");
        } else if m0[3] == 0 {
            assert_eq!(m1, [0x7F80_0000, 0x3F80_0000, 0, 0], "{name} mode1 miss");
        }
    }

    // 5. Out-of-range mode-1 selector `3` on tag 3 produces 0x0000_0000 in dwords 2 & 3.
    let tag3_m1 = ref_tri_intersect(spec, &mem, t_quad[3], cases[3].2, t_m1);
    assert_eq!((tag3_m1[2], tag3_m1[3]), (0, 0));

    // 6. A16 == A32, wide 64-bit == 32-bit, NSA, and wave64 equivalence on triangles.
    let f16_ray =
        TestRay::from_f32_with_inv(10.0, [0.25, 0.25, 0.0], [0.5, 0.25, 1.0], [2.0, 4.0, 1.0]);
    for (wide, a16, nsa, wave64, tag) in [
        (false, true, false, false, "tri_bvh32_a16"),
        (true, false, false, false, "tri_bvh64_a32"),
        (true, true, true, false, "tri_bvh64_a16_nsa"),
        (false, false, false, true, "tri_bvh32_wave64"),
    ] {
        let p = build_single_bvh_shader(wide, a16, nsa, wave64);
        let push_dwords = 8 + match (wide, a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let m = emit_compute_with_options(
            &p,
            &no_io(),
            push_dwords,
            [if wave64 { 64 } else { 32 }, 1, 1],
            0,
            software_options(spec),
        )
        .expect("emit tri variant");
        validate_vulkan_spirv(tag, &m.words);
        for tsharp in [t_m0, t_m1] {
            let want = ref_tri_intersect(spec, &mem, t_quad[0], f16_ray, tsharp);
            let (got, _, _) =
                eval_software_module(&m.words, &mem, t_quad[0], f16_ray, tsharp, wide, a16);
            assert_eq!(got, want, "{tag}");
        }
    }
}

#[test]
fn software_bvh_triangle_4096_ray_watertight_shared_edge_fan() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let module =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit watertight test");
    validate_vulkan_spirv("bvh_sw_tri_watertight", &module.words);

    let bvh_base = 0x0000_0001_0000_5000u64;
    let mut mem = BTreeMap::new();

    // Two adjacent coplanar triangles on an oblique plane sharing diagonal edge (v1, v2):
    //   tag 0: (v0, v1, v2)
    //   tag 1: (v1, v3, v2)
    // Non-power-of-two tilted coordinates stress IEEE 754 rounding along the shared edge.
    let v0 = [-1.37f32, -1.19, 3.11];
    let v1 = [1.43, -1.07, 3.83];
    let v2 = [-1.13, 1.51, 4.19];
    let v3 = [1.67, 1.63, 4.91]; // v1 + v2 - v0 -> strictly coplanar parallelogram!
    let ptrs = write_tri_node(
        &mut mem,
        bvh_base,
        0,
        [v0, v1, v2, v3, [0.0; 3]],
        0x0909_0909,
    );
    let tsharp = make_bvh_tsharp_mode(bvh_base, 15, 0, true, false, 8);

    // 64 x 64 = 4,096 rays sweeping across the shared diagonal edge (v1 -> v2)
    // from a 2D grid of origins with sub-ULP perturbations across the edge.
    let mut total_hits = 0usize;
    let mut spv_checked = 0usize;
    for oi in 0..64usize {
        let ox = -0.31 + 0.01 * (oi as f32);
        let oy = -0.27 + 0.009 * (oi as f32);
        let oz = -0.13 + 0.004 * (oi as f32);
        for ej in 0..64usize {
            // Parameter s in (0.05 .. 0.95) strictly inside the shared edge segment (v1, v2),
            // with tiny alternating +/- perturbations across the edge in the plane.
            let s = 0.05 + 0.90 * ((ej as f32 + 0.5) / 64.0);
            let eps = match ej % 4 {
                0 => 0.0f32,
                1 => 1.0e-7,
                2 => -1.0e-7,
                _ => 5.0e-8,
            };
            let target = [
                v1[0] + s * (v2[0] - v1[0]) + eps * (v3[0] - v0[0]),
                v1[1] + s * (v2[1] - v1[1]) + eps * (v3[1] - v0[1]),
                v1[2] + s * (v2[2] - v1[2]) + eps * (v3[2] - v0[2]),
            ];
            let dir = [target[0] - ox, target[1] - oy, target[2] - oz];
            let ray = TestRay::from_f32(100.0, [ox, oy, oz], dir);
            let r0 = ref_tri_intersect(spec, &mem, ptrs[0], ray, tsharp);
            let r1 = ref_tri_intersect(spec, &mem, ptrs[1], ray, tsharp);
            let h0 = r0[3] == 1;
            let h1 = r1[3] == 1;
            assert!(
                h0 || h1,
                "WATER LEAK at ray ({oi}, {ej}) s={s} eps={eps}: both triangles missed! r0={r0:08X?} r1={r1:08X?}"
            );
            total_hits += usize::from(h0) + usize::from(h1);

            // Cross-check SPIR-V interpreter bit-for-bit on 256 evenly spaced rays
            // across all 64 origins and edge positions (including all eps=0 exact edge rays).
            if (oi + ej) % 16 == 0 {
                let (g0, _, _) =
                    eval_software_module(&module.words, &mem, ptrs[0], ray, tsharp, false, false);
                let (g1, _, _) =
                    eval_software_module(&module.words, &mem, ptrs[1], ray, tsharp, false, false);
                assert_eq!(g0, r0, "spv tri0 mismatch at ({oi},{ej})");
                assert_eq!(g1, r1, "spv tri1 mismatch at ({oi},{ej})");
                spv_checked += 1;
            }
        }
    }
    assert!(total_hits >= 4096);
    assert_eq!(spv_checked, 256);

    // 6-triangle fan sharing a central vertex (RFC 0017 §8.2 vertex hit):
    // ray directly through the shared center vertex must hit at least one triangle.
    let center = [0.37f32, -0.41, 2.73];
    let ring: [[f32; 3]; 6] = std::array::from_fn(|k| {
        let ang = (k as f32) * std::f32::consts::TAU / 6.0 + 0.17;
        [center[0] + ang.cos(), center[1] + ang.sin(), center[2]]
    });
    let mut fan_ptrs = [0u64; 6];
    for k in 0..6 {
        let p = write_tri_node(
            &mut mem,
            bvh_base,
            1 + k as u64,
            [center, ring[k], ring[(k + 1) % 6], [0.0; 3], [0.0; 3]],
            k as u32,
        );
        fan_ptrs[k] = p[0];
    }
    let v_ray = TestRay::from_f32(
        10.0,
        [0.11, -0.19, 0.0],
        [center[0] - 0.11, center[1] + 0.19, center[2]],
    );
    let mut fan_hits = 0usize;
    for &fp in &fan_ptrs {
        let r = ref_tri_intersect(spec, &mem, fp, v_ray, tsharp);
        let (g, _, _) = eval_software_module(&module.words, &mem, fp, v_ray, tsharp, false, false);
        assert_eq!(g, r);
        if r[3] == 1 {
            fan_hits += 1;
        }
    }
    assert!(fan_hits >= 1, "shared vertex of 6-triangle fan leaked!");
}

/// Build the lane-local wave32 2-level BVH stack-walk compute shader using
/// bounded per-lane `scratch_store_dword` / `scratch_load_dword` and
/// `image_bvh_intersect_ray` (exact mirror of `texload/bvh_walk.rs`).
fn build_bvh_walk_words() -> Vec<u32> {
    let scratch_op = |op: u32, vdst: u8, vaddr: u8, vdata: u8| -> [u32; 2] {
        [
            0xDC00_0000 | ((op & 0x7F) << 18) | (1 << 14),
            (u32::from(vdst) << 24)
                | (u32::from(crate::gfx10::NULL) << 16)
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        ]
    };

    let mut w: Vec<u32> = vec![
        // s_buffer_load_dwordx4 s[12:15], s[4:7], null
        0xF428_0302,
        0xFA00_0000,
        // v_lshlrev_b32 v1, 6, v0 (64 B ray stride)
        0x3402_0086,
        // Load ray+root_ptr (11 dwords) into v[16:26]
        0xE038_1000,
        0x7D02_1001, // buffer_load_dwordx4 v[16:19], v1, s[8:11], null offen offset:0
        0xE038_1010,
        0x7D02_1401, // buffer_load_dwordx4 v[20:23], v1, s[8:11], null offen offset:16
        0xE038_1020,
        0x7D02_1801, // buffer_load_dwordx4 v[24:27], v1, s[8:11], null offen offset:32
        // Push root_ptr (v16) to scratch[0]
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E16_0280, // v_mov_b32 v11, 0
    ];
    w.extend(scratch_op(0x01C, 0, 2, 16)); // scratch_store_dword v2, v16, off
    w.extend([
        0x7E08_0281, // v_mov_b32 v4, 1 (sp = 1)
        0x7E0A_0280, // v_mov_b32 v5, 0 (hit_mask = 0)
        0x7E0C_0280, // v_mov_b32 v6, 0 (hit_count = 0)
        0x7E0E_0280, // v_mov_b32 v7, 0 (xor_t = 0)
        0x7E10_0280, // v_mov_b32 v8, 0 (nodes_visited = 0)
        0x7E14_0281, // v_mov_b32 v10, 1 (const 1 for v_cndmask / shift)
        0xBE90_037E, // s_mov_b32 s16, exec_lo (save initial EXEC)
        0xBE94_0395, // s_mov_b32 s20, 21 (max iterations: 1 root + 4 boxes + 16 tris)
    ]);

    let loop_top = w.len();
    w.extend([
        0x7DAA_0880, // v_cmpx_ne_u32 0, v4 (mask off finished lanes where sp == 0)
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4 (sp -= 1)
        0x3616_088F, // v_and_b32 v11, 15, v4 (idx = sp & 15, bounded [0..15])
        0x3404_1682, // v_lshlrev_b32 v2, 2, v11 (byte_off = idx << 2, bounded [0..60])
    ]);
    w.extend(scratch_op(0x00C, 16, 2, 0)); // scratch_load_dword v16, v2, off
    w.extend([
        0x4A10_1081, // v_add_nc_u32 v8, 1, v8 (nodes_visited += 1)
        0xF198_9F01,
        0x0003_0C10, // image_bvh_intersect_ray v[12:15], v[16:26], s[12:15] dmask:0xf unorm r128
        0x3606_2087, // v_and_b32 v3, 7, v16 (tag = ptr & 7)
        0x7D86_0684, // v_cmp_le_u32 vcc_lo, 4, v3 (is_box: 4 <= tag)
        0xBE92_036A, // s_mov_b32 s18, vcc_lo (s18 = is_box)
    ]);

    // Push up to 4 children far-to-near (v15, v14, v13, v12) into scratch[sp].
    for r in [15u8, 14, 13, 12] {
        w.extend([
            0x3616_088F, // v_and_b32 v11, 15, v4
            0x3404_1682, // v_lshlrev_b32 v2, 2, v11
        ]);
        w.extend(scratch_op(0x01C, 0, 2, r)); // scratch_store_dword v2, v[r], off
        w.extend([
            0x7D8A_00C1 | (u32::from(r) << 9), // v_cmp_ne_u32 vcc_lo, -1, v[r]
            0x876A_126A,                       // s_and_b32 vcc_lo, vcc_lo, s18
            0x0212_1480,                       // v_cndmask_b32 v9, 0, v10, vcc_lo
            0x4A08_0909,                       // v_add_nc_u32 v4, v9, v4 (sp += push)
        ]);
    }

    // Record triangle hit: is_hit = !is_box && (v15 != 0).
    w.extend([
        0x7D8A_1E80, // v_cmp_ne_u32 vcc_lo, 0, v15 (hit_status != 0)
        0x8A6A_126A, // s_andn2_b32 vcc_lo, vcc_lo, s18 (vcc = hit_status && !is_box)
        0x2C12_1C88, // v_lshrrev_b32 v9, 8, v14 (tri_index = tri_id >> 8)
        0x3412_1509, // v_lshlrev_b32 v9, v9, v10 (bit = 1 << tri_index)
        0x0212_1280, // v_cndmask_b32 v9, 0, v9, vcc_lo
        0x380A_0B09, // v_or_b32 v5, v9, v5 (hit_mask |= hit_bit)
        0x0212_1480, // v_cndmask_b32 v9, 0, v10, vcc_lo
        0x4A0C_0D09, // v_add_nc_u32 v6, v9, v6 (hit_count += is_hit)
        0x3A12_1B0C, // v_xor_b32 v9, v12, v13 (t_num ^ t_denom)
        0x0212_1280, // v_cndmask_b32 v9, 0, v9, vcc_lo
        0x3A0E_0F09, // v_xor_b32 v7, v9, v7 (xor_t ^= is_hit ? (t_num ^ t_denom) : 0)
        0x8094_8114, // s_sub_u32 s20, s20, 1
        0xBF08_8014, // s_cmp_gt_u32 s20, 0
    ]);
    let rel = (loop_top as i32 - (w.len() as i32 + 1)) as u16 as u32;
    w.extend([
        0xBF85_0000 | rel, // s_cbranch_scc1 loop_top
        0xBEFE_0310,       // s_mov_b32 exec_lo, s16 (restore EXEC)
        0x3404_0084,       // v_lshlrev_b32 v2, 4, v0 (out = tid * 16)
        0xE078_1000,
        0x7D00_0502, // buffer_store_dwordx4 v[5:8], v2, s[0:3], null offen offset:0
        0xBF81_0000, // s_endpgm
    ]);
    w
}

#[test]
fn software_bvh_two_level_stack_walk_matches_direct_triangle_oracle() {
    let spec = BvhSpec::rdna2_public_spec();
    let walk_words = build_bvh_walk_words();
    let prog = build(&walk_words);
    let root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("root");
    let mut bindings = Vec::new();
    for f in 0..3usize {
        for d in 0..4u32 {
            bindings.push((
                (f * 4 + d as usize) as u8,
                SgprBinding::Descriptor { field: f, dword: d },
            ));
        }
    }
    let module = emit_compute_root_with(
        &prog,
        &tid_io(&prog),
        &root,
        &bindings,
        [64, 1, 1],
        0,
        software_options(spec),
    )
    .expect("emit 2-level walk shader");
    validate_vulkan_spirv("bvh_sw_2level_walk", &module.words);
    assert!(module.texture.is_none());
    assert!(
        module.required_subgroup_size.is_none(),
        "2-level stack walk must remain lane-local"
    );

    // Build a 2-level BVH: 1 root box32 + 4 child box32 + 16 triangle nodes (26 granules).
    let bvh_base = 0x0000_0001_0000_6000u64;
    let out_base = 0x0000_0003_0000_0000u64;
    let tsharp_addr = 0x0000_0002_0000_0000u64;
    let ray_base = 0x0000_0004_0000_0000u64;

    let mut mem = BTreeMap::new();
    let mut tri_ptrs = Vec::new();
    let mut tri_aabbs = Vec::new();
    // 4 clusters of 4 triangles each:
    //   Cluster 0: 2 shared-edge quads at z=2, z=4
    //   Cluster 1: 4 stacked triangles along +z at x in [3..5]
    //   Cluster 2: 2 tilted coplanar triangles + 2 back-facing triangles
    //   Cluster 3: includes RFC 0017 §8.2 tight-box triangle (3,7,47)-(4,7,47)-(3,8,47)
    let tris: [[[f32; 3]; 3]; 16] = [
        [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]],
        [[2.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0]],
        [[0.0, 0.0, 4.0], [2.0, 0.0, 4.0], [0.0, 2.0, 4.0]],
        [[2.0, 0.0, 4.0], [2.0, 2.0, 4.0], [0.0, 2.0, 4.0]],
        [[3.0, 0.0, 2.0], [5.0, 0.0, 2.0], [3.0, 2.0, 2.0]],
        [[3.0, 0.0, 3.0], [5.0, 0.0, 3.0], [3.0, 2.0, 3.0]],
        [[3.0, 0.0, 5.0], [5.0, 0.0, 5.0], [3.0, 2.0, 5.0]],
        [[3.0, 0.0, 7.0], [5.0, 0.0, 7.0], [3.0, 2.0, 7.0]],
        [[-3.0, 0.0, 2.5], [-1.0, 0.0, 2.8], [-3.0, 2.0, 3.1]],
        [[-1.0, 0.0, 2.8], [-1.0, 2.0, 3.4], [-3.0, 2.0, 3.1]],
        [[-3.0, 0.0, 5.0], [-3.0, 2.0, 5.0], [-1.0, 0.0, 5.0]], // back-facing
        [[-1.0, 0.0, 5.0], [-3.0, 2.0, 5.0], [-1.0, 2.0, 5.0]], // back-facing
        [[3.0, 7.0, 47.0], [4.0, 7.0, 47.0], [3.0, 8.0, 47.0]], // tight-box pair
        [[3.0, 7.0, 50.0], [4.0, 7.0, 50.0], [3.0, 8.0, 50.0]],
        [[0.0, -3.0, 3.0], [2.0, -3.0, 3.0], [0.0, -1.0, 3.0]],
        [[2.0, -3.0, 3.0], [2.0, -1.0, 3.0], [0.0, -1.0, 3.0]],
    ];
    let tri_aabb = |t: [[f32; 3]; 3]| -> ([f32; 3], [f32; 3]) {
        let lo = std::array::from_fn(|a| t[0][a].min(t[1][a]).min(t[2][a]));
        let hi = std::array::from_fn(|a| t[0][a].max(t[1][a]).max(t[2][a]));
        (lo, hi)
    };
    let union_aabb = |a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])| -> ([f32; 3], [f32; 3]) {
        (
            std::array::from_fn(|k| a.0[k].min(b.0[k])),
            std::array::from_fn(|k| a.1[k].max(b.1[k])),
        )
    };

    for (i, &t) in tris.iter().enumerate() {
        let gran = 10 + i as u64;
        let ptrs = write_tri_node(
            &mut mem,
            bvh_base,
            gran,
            [t[0], t[1], t[2], [0.0; 3], [0.0; 3]],
            ((i as u32) << 8) | 0x09,
        );
        tri_ptrs.push(ptrs[0]);
        tri_aabbs.push(tri_aabb(t));
    }

    let mut l1_ptrs = [0u32; 4];
    let mut l1_aabbs = [([0.0f32; 3], [0.0f32; 3]); 4];
    for c in 0..4usize {
        let base_t = c * 4;
        let children: [u32; 4] = std::array::from_fn(|k| tri_ptrs[base_t + k] as u32);
        let bounds: [([u32; 3], [u32; 3]); 4] =
            std::array::from_fn(|k| f32_aabb(tri_aabbs[base_t + k].0, tri_aabbs[base_t + k].1));
        l1_ptrs[c] = write_box32(&mut mem, bvh_base, 2 + (c as u64) * 2, children, bounds) as u32;
        let mut u = tri_aabbs[base_t];
        for k in 1..4 {
            u = union_aabb(u, tri_aabbs[base_t + k]);
        }
        l1_aabbs[c] = u;
    }
    let root_ptr = write_box32(
        &mut mem,
        bvh_base,
        0,
        l1_ptrs,
        std::array::from_fn(|c| f32_aabb(l1_aabbs[c].0, l1_aabbs[c].1)),
    );
    let tsharp = make_bvh_tsharp_mode(bvh_base, 25, 0, true, false, 8);
    for (i, &w) in tsharp.iter().enumerate() {
        mem.insert(tsharp_addr + 4 * i as u64, w);
    }

    let test_rays = [
        TestRay::from_f32(10.0, [10.0, 10.0, 0.0], [0.0, 0.0, 1.0]), // miss all
        TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),   // hits tri 0 & 2
        TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]), // shared diagonal edge (0,1,2,3)
        TestRay::from_f32(10.0, [3.5, 0.5, 0.0], [0.0, 0.0, 1.0]), // hits 4 stacked tris (4..7)
        TestRay::from_f32(10.0, [-2.0, 1.0, 0.0], [0.0, 0.0, 1.0]), // tilted + back-face (8..11)
        TestRay::from_f32(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0]), // tight-box regression (tri 12)!
        TestRay::from_f32(10.0, [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]), // box slab plane x=0
    ];
    for (lane, &ray) in test_rays.iter().enumerate() {
        let base = ray_base + (lane as u64) * 64;
        let words = [
            root_ptr as u32,
            ray.extent,
            ray.orig[0],
            ray.orig[1],
            ray.orig[2],
            ray.dir[0],
            ray.dir[1],
            ray.dir[2],
            ray.inv[0],
            ray.inv[1],
            ray.inv[2],
        ];
        for (k, &w) in words.iter().enumerate() {
            mem.insert(base + 4 * k as u64, w);
        }
    }

    let push = vec![
        out_base as u32,
        (out_base >> 32) as u32,
        1024,
        0,
        tsharp_addr as u32,
        (tsharp_addr >> 32) as u32,
        16,
        0,
        ray_base as u32,
        (ray_base >> 32) as u32,
        4096,
        0,
    ];
    for (lane, &ray) in test_rays.iter().enumerate() {
        let mut env = Env::new(push.clone(), [lane as u32, 0, 0], mem.clone());
        run_spirv(&module.words, &mut env);
        let out = out_base + (lane as u64) * 16;
        let got_mask = env.memory[&out];
        let got_count = env.memory[&(out + 4)];
        let got_xor = env.memory[&(out + 8)];
        let got_visited = env.memory[&(out + 12)];

        // Direct triangle-only oracle over all 16 triangles (no boxes, no stack!).
        let mut want_mask = 0u32;
        let mut want_count = 0u32;
        let mut want_xor = 0u32;
        for (i, &tp) in tri_ptrs.iter().enumerate() {
            let r = ref_tri_intersect(spec, &mem, tp, ray, tsharp);
            if r[3] == 1 {
                want_mask |= 1u32 << i;
                want_count += 1;
                want_xor ^= r[0] ^ r[1];
            }
        }
        assert_eq!(got_mask, want_mask, "walk lane {lane} hit_mask");
        assert_eq!(got_count, want_count, "walk lane {lane} hit_count");
        assert_eq!(got_xor, want_xor, "walk lane {lane} xor_t");
        assert!(got_visited >= 1, "walk lane {lane} must visit root");
    }
}

// ============================================================================
// RFC 0017 BV4: BvhAddressMode::GuestVaHook and BvhFloatMode::NativeFloatPreserve
// ============================================================================

fn decode_spirv_string(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).expect("utf8 spirv string");
            }
            bytes.push(b);
        }
    }
    String::from_utf8(bytes).expect("utf8 spirv string")
}

/// Find the SPIR-V function ID decorated with `OpName <id> name`.
fn find_named_id(words: &[u32], name: &str) -> Option<u32> {
    let mut at = 5usize;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        if op == 5 && count >= 3 {
            let target = words[at + 1];
            if decode_spirv_string(&words[at + 2..at + count]) == name {
                return Some(target);
            }
        }
        at += count;
    }
    None
}

/// Synthetic downstream SPIR-V rewriter pass for `BvhAddressMode::GuestVaHook`:
/// locates `gantry_bvh_translate_va(guest_va: u64, byte_len: u32) -> u64` via
/// `OpName`, replaces its body with a window rebaser mapping
/// `[guest_base, guest_base + window_bytes]` to `host_base + (guest_va - guest_base)`
/// (returning `0` outside the mapped window), and updates the SPIR-V ID bound.
fn rewrite_va_hook_rebase(
    words: &[u32],
    guest_base: u64,
    window_bytes: u64,
    host_base: u64,
) -> Vec<u32> {
    let hook_fn = find_named_id(words, "gantry_bvh_translate_va")
        .expect("module must export OpName gantry_bvh_translate_va");

    let mut insts: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        insts.push((words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
        at += count;
    }

    let mut u64_ty = None;
    let mut bool_ty = None;
    let mut first_fn_idx = None;
    let mut hook_start = None;
    let mut hook_end = None;
    let mut hook_fn_type = None;
    for (idx, (op, a)) in insts.iter().enumerate() {
        match *op {
            20 => bool_ty = Some(a[0]),
            21 if a[1] == 64 && a[2] == 0 => u64_ty = Some(a[0]),
            54 => {
                if first_fn_idx.is_none() {
                    first_fn_idx = Some(idx);
                }
                if a[1] == hook_fn {
                    hook_start = Some(idx);
                    hook_fn_type = Some(a[3]);
                }
            }
            56 if hook_start.is_some() && hook_end.is_none() => {
                hook_end = Some(idx);
            }
            _ => {}
        }
    }
    let u64_ty = u64_ty.expect("u64 type");
    let bool_ty = bool_ty.expect("bool type");
    let first_fn_idx = first_fn_idx.expect("first function");
    let hook_start = hook_start.expect("hook start");
    let hook_end = hook_end.expect("hook end");
    let hook_fn_type = hook_fn_type.expect("hook fn type");
    assert_eq!(insts[hook_start + 1].0, 55, "param 0");
    assert_eq!(insts[hook_start + 2].0, 55, "param 1");
    let p_va = insts[hook_start + 1].1[1];
    let p_len = insts[hook_start + 2].1[1];
    let p_len_ty = insts[hook_start + 2].1[0];

    let mut next_id = words[3];
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Add 64-bit constants for guest_base, guest_end, host_base, and 0 before the first OpFunction.
    let k_guest_base = alloc();
    let k_guest_end = alloc();
    let k_host_base = alloc();
    let k_zero = alloc();
    let guest_end = guest_base + window_bytes;
    let new_consts = vec![
        (
            43u32,
            vec![
                u64_ty,
                k_guest_base,
                guest_base as u32,
                (guest_base >> 32) as u32,
            ],
        ),
        (
            43u32,
            vec![
                u64_ty,
                k_guest_end,
                guest_end as u32,
                (guest_end >> 32) as u32,
            ],
        ),
        (
            43u32,
            vec![
                u64_ty,
                k_host_base,
                host_base as u32,
                (host_base >> 32) as u32,
            ],
        ),
        (43u32, vec![u64_ty, k_zero, 0, 0]),
    ];

    let lbl = alloc();
    let len64 = alloc();
    let end_va = alloc();
    let ge_base = alloc();
    let no_wrap = alloc();
    let le_end = alloc();
    let in0 = alloc();
    let in_window = alloc();
    let rel_off = alloc();
    let host_va = alloc();
    let res = alloc();
    let new_hook = vec![
        (54u32, vec![u64_ty, hook_fn, 2, hook_fn_type]),
        (55, vec![u64_ty, p_va]),
        (55, vec![p_len_ty, p_len]),
        (248, vec![lbl]),
        (113, vec![u64_ty, len64, p_len]),
        (128, vec![u64_ty, end_va, p_va, len64]),
        (174, vec![bool_ty, ge_base, p_va, k_guest_base]),
        (174, vec![bool_ty, no_wrap, end_va, p_va]),
        (178, vec![bool_ty, le_end, end_va, k_guest_end]),
        (167, vec![bool_ty, in0, ge_base, no_wrap]),
        (167, vec![bool_ty, in_window, in0, le_end]),
        (130, vec![u64_ty, rel_off, p_va, k_guest_base]),
        (128, vec![u64_ty, host_va, k_host_base, rel_off]),
        (169, vec![u64_ty, res, in_window, host_va, k_zero]),
        (254, vec![res]),
        (56, vec![]),
    ];

    let mut out_insts = Vec::new();
    for (idx, inst) in insts.into_iter().enumerate() {
        if idx == first_fn_idx {
            out_insts.extend(new_consts.iter().cloned());
        }
        if idx == hook_start {
            out_insts.extend(new_hook.iter().cloned());
        } else if idx > hook_start && idx <= hook_end {
            continue;
        } else {
            out_insts.push(inst);
        }
    }

    let mut out = vec![words[0], words[1], words[2], next_id, words[4]];
    for (op, args) in out_insts {
        out.push((((args.len() + 1) as u32) << 16) | op);
        out.extend(args);
    }
    out
}

/// Pure-Rust `BvhFloatMode::NativeFloatPreserve` oracle for differential testing
/// against `CheckedPortable` (RFC 0017 D7).
fn ref_native_post(x: u32) -> u32 {
    let c = ref_canon(x);
    if ref_is_nan(c) { 0x7FC0_0000 } else { c }
}

fn ref_box_intersect_native(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let grow = (tsharp[1] >> 23) & 0xFF;
    let sort_enable = (tsharp[1] >> 31) != 0;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let is_box16 = ty == spec.box16_node_type.unwrap();
    let is_box32 = ty == spec.box_node_type.unwrap();
    if !is_box16 && !is_box32 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(if is_box32 {
        spec.box_size.unwrap()
    } else {
        spec.box16_size.unwrap()
    });
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(node_size / granule - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * granule) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let ray_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&o| ref_is_nan(o) || ref_is_inf(o))
        || ray.inv.iter().any(|&iv| ref_is_nan(iv));
    let ext_key = ref_key(ref_canon(ray.extent));
    let steps = grow + spec.grow_allowance_steps.unwrap();
    let empty = spec.empty_child.unwrap();
    let miss_ptr = spec.miss_pointer.unwrap();

    let mut out_ptrs = [miss_ptr; 4];
    let mut out_keys = [u32::MAX; 4];
    for c in 0..4 {
        let c_off = if is_box32 {
            spec.box_child_offsets.unwrap()[c]
        } else {
            spec.box16_child_offsets.unwrap()[c]
        };
        let child_ptr = mem
            .get(&(node_addr + u64::from(c_off)))
            .copied()
            .unwrap_or(0);
        if child_ptr == empty {
            continue;
        }
        let bounds: [u32; 6] = if is_box32 {
            let bo = spec.box_bounds_offsets.unwrap()[c];
            std::array::from_fn(|k| {
                mem.get(&(node_addr + u64::from(bo + 4 * k as u32)))
                    .copied()
                    .unwrap_or(0)
            })
        } else {
            let bo = spec.box16_bounds_offsets.unwrap()[c];
            let w0 = mem.get(&(node_addr + u64::from(bo))).copied().unwrap_or(0);
            let w1 = mem
                .get(&(node_addr + u64::from(bo + 4)))
                .copied()
                .unwrap_or(0);
            let w2 = mem
                .get(&(node_addr + u64::from(bo + 8)))
                .copied()
                .unwrap_or(0);
            [
                ref_f16_to_f32_bits(w0 as u16),
                ref_f16_to_f32_bits((w0 >> 16) as u16),
                ref_f16_to_f32_bits(w1 as u16),
                ref_f16_to_f32_bits((w1 >> 16) as u16),
                ref_f16_to_f32_bits(w2 as u16),
                ref_f16_to_f32_bits((w2 >> 16) as u16),
            ]
        };
        let bounds_inverted = (0..3)
            .any(|a| ref_key(ref_canon(bounds[a])) > ref_key(ref_canon(bounds[a + 3])));
        if ray_bad || bounds.iter().any(|&b| ref_is_nan(b)) || bounds_inverted {
            continue;
        }
        let mut tnear = 0x8000_0000u32;
        let mut tfar = 0xFF80_0000u32;
        for a in 0..3 {
            let t0 = ((f32::from_bits(bounds[a]) - f32::from_bits(ray.orig[a]))
                * f32::from_bits(ray.inv[a]))
            .to_bits();
            let t1 = ((f32::from_bits(bounds[a + 3]) - f32::from_bits(ray.orig[a]))
                * f32::from_bits(ray.inv[a]))
            .to_bits();
            if ref_is_nan(t0) || ref_is_nan(t1) {
                continue;
            }
            let (k0, k1) = (ref_key(ref_canon(t0)), ref_key(ref_canon(t1)));
            tnear = tnear.max(k0.min(k1));
            tfar = tfar.min(k0.max(k1));
        }
        let tnear_g = if tnear - 0x8000_0000 <= steps {
            0x8000_0000
        } else {
            tnear - steps
        };
        let tfar_g = if 0xFF80_0000 - tfar <= steps {
            0xFF80_0000
        } else {
            tfar + steps
        };
        if tnear_g <= tfar_g.min(ext_key) {
            out_ptrs[c] = child_ptr;
            out_keys[c] = tnear;
        }
    }
    if !sort_enable {
        return out_ptrs;
    }
    let mut pairs: [(u64, u32); 4] =
        std::array::from_fn(|i| ((u64::from(out_keys[i]) << 2) | (i as u64), out_ptrs[i]));
    for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
        if pairs[a].0 > pairs[b].0 {
            pairs.swap(a, b);
        }
    }
    pairs.map(|(_, p)| p)
}

fn ref_tri_intersect_native(
    spec: BvhSpec,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);
    let tri_mode1 = ((tsharp[3] >> 24) & 1) != 0;

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let tri_idx = ty.wrapping_sub(spec.tri_node_type.unwrap());
    if tri_idx >= 4 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(spec.tri_size.unwrap());
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(node_size / granule - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * granule) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let v_base = spec.tri_vertex_offsets.unwrap();
    let v_all = [
        v_base[0],
        v_base[1],
        v_base[2],
        v_base[2] + 12,
        v_base[2] + 24,
    ];
    let tri_offs = match tri_idx {
        0 => [v_all[0], v_all[1], v_all[2]],
        1 => [v_all[1], v_all[3], v_all[2]],
        2 => [v_all[2], v_all[3], v_all[4]],
        _ => [v_all[2], v_all[4], v_all[0]],
    };
    let load_v = |off: u32| -> [u32; 3] {
        std::array::from_fn(|a| {
            mem.get(&(node_addr + u64::from(off + 4 * a as u32)))
                .copied()
                .unwrap_or(0)
        })
    };
    let va = load_v(tri_offs[0]);
    let vb = load_v(tri_offs[1]);
    let vc = load_v(tri_offs[2]);
    let tri_id_word = mem
        .get(&(node_addr + u64::from(spec.tri_id_offset.unwrap())))
        .copied()
        .unwrap_or(0);

    let abs_d = ray.dir.map(|d| ref_canon(d) & 0x7FFF_FFFF);
    let mut kz = 0usize;
    if abs_d[1] > abs_d[kz] {
        kz = 1;
    }
    if abs_d[2] > abs_d[kz] {
        kz = 2;
    }
    let mut kx = (kz + 1) % 3;
    let mut ky = (kz + 2) % 3;
    if (ref_canon(ray.dir[kz]) & 0x8000_0000) != 0 {
        std::mem::swap(&mut kx, &mut ky);
    }

    let non_fin = |x: u32| (x & 0x7FFF_FFFF) >= 0x7F80_0000;
    let t12_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&x| non_fin(x))
        || ray.dir.iter().any(|&x| non_fin(x))
        || va.iter().any(|&x| non_fin(x))
        || vb.iter().any(|&x| non_fin(x))
        || vc.iter().any(|&x| non_fin(x))
        || ref_is_zero(ray.dir[kz])
        || non_fin(ray.inv[kz])
        || ref_is_zero(ray.inv[kz]);
    if t12_bad {
        return if tri_mode1 {
            [0x7F80_0000, 0x3F80_0000, 0, 0]
        } else {
            [0; 4]
        };
    }

    let f = f32::from_bits;
    let inv_z = f(ray.inv[kz]);
    let sx = f(ray.dir[kx]) * inv_z;
    let sy = f(ray.dir[ky]) * inv_z;
    let shear = |v: [u32; 3]| -> [f32; 3] {
        let tx = f(v[kx]) - f(ray.orig[kx]);
        let ty = f(v[ky]) - f(ray.orig[ky]);
        let tz = f(v[kz]) - f(ray.orig[kz]);
        [tx - sx * tz, ty - sy * tz, inv_z * tz]
    };
    let mut a_bits = shear(va).map(f32::to_bits);
    let mut b_bits = shear(vb).map(f32::to_bits);
    let mut c_bits = shear(vc).map(f32::to_bits);
    ref_rescale_tri_xy(&mut a_bits, &mut b_bits, &mut c_bits);
    let a = a_bits.map(f32::from_bits);
    let b = b_bits.map(f32::from_bits);
    let c = c_bits.map(f32::from_bits);

    let u_raw = b[0] * c[1] - b[1] * c[0];
    let v_raw = c[0] * a[1] - c[1] * a[0];
    let w_raw = a[0] * b[1] - a[1] * b[0];
    let t_denom_raw = (u_raw + v_raw) + w_raw;
    let t_num_raw = (u_raw * a[2] + v_raw * b[2]) + w_raw * c[2];
    let u = ref_native_post(u_raw.to_bits());
    let v = ref_native_post(v_raw.to_bits());
    let w = ref_native_post(w_raw.to_bits());
    let t_denom = ref_native_post(t_denom_raw.to_bits());
    let t_num = ref_native_post(t_num_raw.to_bits());
    let ext_canon = ref_canon(ray.extent);
    let max_t_num = ref_canon((f(ext_canon) * f(t_denom & 0x7FFF_FFFF)).to_bits());

    let is_fin = |x: u32| (x & 0x7FFF_FFFF) < 0x7F80_0000;
    let all_fin = is_fin(u)
        && is_fin(v)
        && is_fin(w)
        && is_fin(t_denom)
        && is_fin(t_num)
        && !ref_is_nan(max_t_num);
    let ge0 = |x: u32| (x & 0x8000_0000) == 0;
    let le0 = |x: u32| (x & 0x8000_0000) != 0 || x == 0;
    let edges_ok = (ge0(u) && ge0(v) && ge0(w)) || (le0(u) && le0(v) && le0(w));
    let denom_nz = t_denom != 0;
    let t_sign_ok = t_num == 0 || ((t_num & 0x8000_0000) == (t_denom & 0x8000_0000));
    let ext_nonneg = (ext_canon & 0x8000_0000) == 0;
    let dist_ok = ref_key(t_num & 0x7FFF_FFFF) <= ref_key(max_t_num);

    let hit = all_fin && edges_ok && denom_nz && t_sign_ok && ext_nonneg && dist_ok;
    if tri_mode1 {
        if !hit {
            return [0x7F80_0000, 0x3F80_0000, 0, 0];
        }
        let byte = (tri_id_word >> (8 * tri_idx)) & 0xFF;
        let sel = |src: u32| match src & 3 {
            0 => u,
            1 => v,
            2 => w,
            _ => 0,
        };
        [t_num, t_denom, sel(byte), sel(byte >> 2)]
    } else {
        [t_num, t_denom, tri_id_word, u32::from(hit)]
    }
}

#[test]
fn bvh_address_and_float_mode_defaults_preserve_byte_identical_modules() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let implicit =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit default software");
    let explicit = emit_compute_with_options(
        &prog,
        &no_io(),
        19,
        [1, 1, 1],
        0,
        software_options(spec)
            .with_bvh_address_mode(BvhAddressMode::Direct)
            .with_bvh_float_mode(BvhFloatMode::CheckedPortable),
    )
    .expect("emit explicit Direct + CheckedPortable");
    assert_eq!(implicit.words, explicit.words);
    assert!(find_named_id(&implicit.words, "gantry_bvh_translate_va").is_none());

    // Non-BVH modules must remain byte-identical even when BVH modes are set.
    let plain = build(&[
        0x7E00_0281, // v_mov_b32 v0, 1
        0xBF81_0000, // s_endpgm
    ]);
    let plain_default =
        emit_compute_with_options(&plain, &no_io(), 0, [1, 1, 1], 0, EmitOptions::default())
            .expect("plain default");
    let plain_opts = emit_compute_with_options(
        &plain,
        &no_io(),
        0,
        [1, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
            .with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
    )
    .expect("plain with BVH modes");
    assert_eq!(plain_default.words, plain_opts.words);

    // StubMiss must also remain byte-identical regardless of BVH address/float modes.
    let stub_prog = build(&BVH_STUB_WORDS);
    let stub_base = emit_compute_with_options(
        &stub_prog,
        &tid_io(&stub_prog),
        8,
        [64, 1, 1],
        0,
        stub_options(),
    )
    .expect("stub default");
    let stub_opts = emit_compute_with_options(
        &stub_prog,
        &tid_io(&stub_prog),
        8,
        [64, 1, 1],
        0,
        stub_options()
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
            .with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
    )
    .expect("stub with BVH modes");
    assert_eq!(stub_base.words, stub_opts.words);
}

#[test]
fn software_bvh_guest_va_hook_signature_guards_and_custom_rewriter() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let module = emit_compute_with_options(
        &prog,
        &no_io(),
        19,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_address_mode(BvhAddressMode::GuestVaHook),
    )
    .expect("emit GuestVaHook");
    validate_vulkan_spirv("bvh_sw_guest_va_hook_default", &module.words);

    // Verify exact OpName, DontInline, and signature `(u64, u32) -> u64`.
    let hook_fn = find_named_id(&module.words, "gantry_bvh_translate_va")
        .expect("GuestVaHook must emit OpName gantry_bvh_translate_va");
    let mut types = HashMap::new();
    let mut fn_types = HashMap::new();
    let mut hook_found = false;
    let mut at = 5usize;
    while at < module.words.len() {
        let count = (module.words[at] >> 16) as usize;
        let op = module.words[at] & 0xFFFF;
        let a = &module.words[at + 1..at + count];
        match op {
            21 => _ = types.insert(a[0], (a[1], a[2])),
            33 => _ = fn_types.insert(a[0], a[1..].to_vec()),
            54 if a[1] == hook_fn => {
                assert_eq!(a[2], 2, "gantry_bvh_translate_va must be DontInline");
                let sig = &fn_types[&a[3]];
                assert_eq!(sig.len(), 3, "expected (u64, u32) -> u64");
                assert_eq!(types[&sig[0]], (64, 0), "return type must be u64");
                assert_eq!(types[&sig[1]], (64, 0), "param 0 must be guest_va: u64");
                assert_eq!(types[&sig[2]], (32, 0), "param 1 must be byte_len: u32");
                hook_found = true;
            }
            _ => {}
        }
        at += count;
    }
    assert!(hook_found, "gantry_bvh_translate_va OpFunction missing");

    // 1. Default clean-room body: matches Direct mode on valid addresses, and
    //    pre-hook Size guard prevents calling the hook or issuing any loads.
    let direct_base = 0x0000_0001_0000_8000u64;
    let mut direct_mem = BTreeMap::new();
    let box_ptr = write_box32(
        &mut direct_mem,
        direct_base,
        0,
        [0x1005, 0x2005, u32::MAX, u32::MAX],
        [
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f32_aabb([0.0; 3], [0.0; 3]),
            f32_aabb([0.0; 3], [0.0; 3]),
        ],
    );
    let tri_ptrs = write_tri_node(
        &mut direct_mem,
        direct_base,
        2,
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0xCAFE_0009,
    );
    let tsharp_direct = make_bvh_tsharp_mode(direct_base, 2, 0, true, false, 8);
    let ray = TestRay::from_f32(20.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);

    let (got_box, _, _) = eval_software_module(
        &module.words,
        &direct_mem,
        box_ptr,
        ray,
        tsharp_direct,
        false,
        false,
    );
    assert_eq!(
        got_box,
        ref_box_intersect(spec, &direct_mem, box_ptr, ray, tsharp_direct)
    );
    let (got_tri, _, _) = eval_software_module(
        &module.words,
        &direct_mem,
        tri_ptrs[0],
        ray,
        tsharp_direct,
        false,
        false,
    );
    assert_eq!(
        got_tri,
        ref_tri_intersect(spec, &direct_mem, tri_ptrs[0], ray, tsharp_direct)
    );

    // Pre-hook Size guard: OOB pointer must NOT invoke gantry_bvh_translate_va and must issue 0 loads.
    let oob_ptr = (10u64 << 3) | 5;
    let oob_out_addr = 0x0000_0003_0000_0000u64;
    let mut env_oob = Env::new(
        pack_bvh_push(oob_out_addr, tsharp_direct, oob_ptr, ray, false, false),
        [0, 0, 0],
        direct_mem.clone(),
    );
    run_spirv(&module.words, &mut env_oob);
    let oob_out = [
        env_oob.memory[&oob_out_addr],
        env_oob.memory[&(oob_out_addr + 4)],
        env_oob.memory[&(oob_out_addr + 8)],
        env_oob.memory[&(oob_out_addr + 12)],
    ];
    assert_eq!(oob_out, spec.invalid.unwrap());
    assert!(
        !env_oob.fn_calls.contains(&hook_fn),
        "OOB Size guard must run BEFORE calling gantry_bvh_translate_va"
    );
    assert!(
        env_oob.phys_loads.is_empty(),
        "OOB Size must issue zero BVH physical loads: {:?}",
        env_oob.phys_loads
    );

    // 2. Custom rewriter pass: rebase synthetic guest VA window -> completely
    //    separate host BDA, and verify unmapped VA (returning 0) yields
    //    invalid with ZERO physical loads!
    let guest_base = 0x0000_0020_0000_0000u64;
    let host_base = 0x0000_0005_4000_0000u64;
    let mapped_bytes = 3 * 64u64; // covers box32 at gran 0..2 + tri at gran 2
    let rewritten = rewrite_va_hook_rebase(&module.words, guest_base, mapped_bytes, host_base);
    validate_vulkan_spirv("bvh_sw_guest_va_hook_rewritten", &rewritten);

    // Populate BVH node data ONLY at host_base (guest_base memory is completely empty!).
    let mut host_mem = BTreeMap::new();
    let g_box_ptr = write_box32(
        &mut host_mem,
        host_base,
        0,
        [0xAAAA_0005, 0xBBBB_0005, u32::MAX, u32::MAX],
        [
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0]),
            f32_aabb([-1.0, -1.0, 1.5], [1.0, 1.0, 3.0]),
            f32_aabb([0.0; 3], [0.0; 3]),
            f32_aabb([0.0; 3], [0.0; 3]),
        ],
    );
    let g_tri_ptrs = write_tri_node(
        &mut host_mem,
        host_base,
        2,
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0x1357_0009,
    );
    // T# points to guest_base with Size = 7 (so gran 4 is in-Size for T# but
    // outside the rewriter's mapped_bytes window -> hook returns 0!).
    let tsharp_guest = make_bvh_tsharp_mode(guest_base, 7, 0, true, false, 8);
    let tsharp_host_ref = make_bvh_tsharp_mode(host_base, 7, 0, true, false, 8);

    // Mapped box32: hook translates guest_base -> host_base, loads from host_base!
    let (got_gbox, loads_gbox, _) = eval_software_module(
        &rewritten,
        &host_mem,
        g_box_ptr,
        ray,
        tsharp_guest,
        false,
        false,
    );
    assert_eq!(
        got_gbox,
        ref_box_intersect(spec, &host_mem, g_box_ptr, ray, tsharp_host_ref)
    );
    let bvh_loads_gbox: Vec<u64> = loads_gbox
        .into_iter()
        .filter(|a| !(TSHARP_ADDR..TSHARP_ADDR + 16).contains(a))
        .collect();
    assert!(!bvh_loads_gbox.is_empty());
    assert!(
        bvh_loads_gbox
            .iter()
            .all(|&a| (host_base..host_base + 128).contains(&a)),
        "all rewritten box loads must target host_base: {bvh_loads_gbox:016X?}"
    );

    // Mapped triangle: hook translates guest_base + 128 -> host_base + 128!
    let (got_gtri, loads_gtri, _) = eval_software_module(
        &rewritten,
        &host_mem,
        g_tri_ptrs[0],
        ray,
        tsharp_guest,
        false,
        false,
    );
    assert_eq!(
        got_gtri,
        ref_tri_intersect(spec, &host_mem, g_tri_ptrs[0], ray, tsharp_host_ref)
    );
    let bvh_loads_gtri: Vec<u64> = loads_gtri
        .into_iter()
        .filter(|a| !(TSHARP_ADDR..TSHARP_ADDR + 16).contains(a))
        .collect();
    assert!(!bvh_loads_gtri.is_empty());
    assert!(
        bvh_loads_gtri
            .iter()
            .all(|&a| (host_base + 128..host_base + 192).contains(&a)),
        "all rewritten tri loads must target host_base + 128: {bvh_loads_gtri:016X?}"
    );

    // Unmapped guest VA (in T# Size=7, outside rewriter window -> hook returns 0):
    // must return invalid with ZERO BVH physical loads!
    let unmapped_ptr = (4u64 << 3) | 5;
    let (got_unmapped, loads_unmapped, _) = eval_software_module(
        &rewritten,
        &host_mem,
        unmapped_ptr,
        ray,
        tsharp_guest,
        false,
        false,
    );
    assert_eq!(got_unmapped, spec.invalid.unwrap());
    assert!(
        loads_unmapped
            .iter()
            .all(|&a| (TSHARP_ADDR..TSHARP_ADDR + 16).contains(&a)),
        "hook returning 0 must perform ZERO physical loads: {loads_unmapped:016X?}"
    );
}

#[test]
fn software_bvh_native_float_preserve_header_and_differential_model() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let checked_mod =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit CheckedPortable");
    let native_mod = emit_compute_with_options(
        &prog,
        &no_io(),
        19,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
    )
    .expect("emit NativeFloatPreserve");
    validate_vulkan_spirv("bvh_sw_native_float_preserve", &native_mod.words);

    // NativeFloatPreserve must emit Capability 4466 + ExecutionMode 4461 32,
    // zero extra OpExtension beyond SPV_KHR_physical_storage_buffer, and be
    // significantly smaller than CheckedPortable.
    let mut has_cap_4466 = false;
    let mut has_mode_4461_32 = false;
    let mut extensions = Vec::new();
    let mut at = 5usize;
    while at < native_mod.words.len() {
        let count = (native_mod.words[at] >> 16) as usize;
        let op = native_mod.words[at] & 0xFFFF;
        let a = &native_mod.words[at + 1..at + count];
        match op {
            17 if a[0] == 4466 => has_cap_4466 = true,
            16 if a.len() >= 3 && a[1] == 4461 && a[2] == 32 => has_mode_4461_32 = true,
            10 => extensions.push(decode_spirv_string(a)),
            _ => {}
        }
        at += count;
    }
    assert!(
        has_cap_4466,
        "missing Capability SignedZeroInfNanPreserve (4466)"
    );
    assert!(
        has_mode_4461_32,
        "missing ExecutionMode SignedZeroInfNanPreserve 32"
    );
    assert_eq!(
        extensions,
        vec!["SPV_KHR_physical_storage_buffer".to_string()],
        "SPIR-V 1.6 SignedZeroInfNanPreserve needs zero extra extensions"
    );
    assert!(
        native_mod.words.len() < checked_mod.words.len() / 2,
        "NativeFloatPreserve ({} words) should be less than half of CheckedPortable ({} words)",
        native_mod.words.len(),
        checked_mod.words.len()
    );

    // Differential tests against the separate NativeFloatPreserve Rust model.
    let bvh_base = 0x0000_0001_0000_9000u64;
    let mut mem = BTreeMap::new();
    // Node 0: box32 with ordinary children + range-class boundary children!
    // Child 0: lo.z = 2^64 (0x5F80_0000), hi.z = 2^65 (0x6000_0000).
    //   With inv.z = 2^63 (0x5F00_0000):
    //   - CheckedPortable hits mul row 5 (e(a)+e(b) = 127 -> +Inf), missing extent = 2^127.5!
    //   - NativeFloatPreserve computes exact finite 2^127, HITTING extent = 2^127.5!
    // Child 1: lo.z = 2^126 (0x7E80_0000), hi.z = 2^126 + 2^104.
    //   With orig.z = 1.0, inv.z = 1.0, extent = 2^127:
    //   - CheckedPortable hits add row 6 (e(a) >= 126 -> +Inf), missing extent = 2^127!
    //   - NativeFloatPreserve computes exact finite 2^126 - 1.0 = 2^126, HITTING extent = 2^127!
    // Child 2: ordinary box z in [2.0, 4.0]
    // Child 3: zero-thickness slab at z = 0.0 (tests -0.0 canonicalization when inv.z = -1.0!)
    let box_range = write_box32(
        &mut mem,
        bvh_base,
        0,
        [0x1005, 0x2005, 0x3005, 0x4005],
        [
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x5F80_0000)],
                [1.0, 1.0, f32::from_bits(0x6000_0000)],
            ),
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x7E80_0000)],
                [1.0, 1.0, f32::from_bits(0x7E80_0001)],
            ),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]),
        ],
    );
    let box16_ptr = write_box16(
        &mut mem,
        bvh_base,
        2,
        [0xB004, 0xB104, u32::MAX, u32::MAX],
        [
            f16_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 6.0]),
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([0; 3], [0; 3]),
            ([0; 3], [0; 3]),
        ],
    );
    let tri_ptrs = write_tri_node(
        &mut mem,
        bvh_base,
        3,
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [-2.0, 2.0, 1.0],
        ],
        0x0F_04_06_09,
    );
    let tsharp_m0 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, false, 8);
    let tsharp_m1 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, true, 8);

    // 1. Differential range-class case A: mul e(a)+e(b) = 127 (2^64 * 2^63 = 2^127).
    let ray_mul_diff = TestRay::from_f32_with_inv(
        f32::from_bits(0x7F40_0000), // 1.5 * 2^127 (finite, > 2^127)
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::INFINITY, f32::INFINITY, f32::from_bits(0x5F00_0000)],
    );
    let (got_checked_a, _, _) = eval_software_module(
        &checked_mod.words,
        &mem,
        box_range,
        ray_mul_diff,
        tsharp_m0,
        false,
        false,
    );
    let (got_native_a, _, _) = eval_software_module(
        &native_mod.words,
        &mem,
        box_range,
        ray_mul_diff,
        tsharp_m0,
        false,
        false,
    );
    assert_eq!(
        got_checked_a,
        ref_box_intersect(spec, &mem, box_range, ray_mul_diff, tsharp_m0)
    );
    assert_eq!(
        got_native_a,
        ref_box_intersect_native(spec, &mem, box_range, ray_mul_diff, tsharp_m0)
    );
    // Child 0 (0x1005) misses in CheckedPortable (row 5 overflow -> +Inf > finite extent)
    // and hits in NativeFloatPreserve (exact 2^127 <= 1.5 * 2^127)!
    assert!(!got_checked_a.contains(&0x1005));
    assert!(got_native_a.contains(&0x1005));

    // 2. Differential range-class case B: sub e(a) = 126 (2^126 - 1.0 = 2^126).
    let ray_add_diff = TestRay::from_f32(
        f32::from_bits(0x7F00_0000), // 2^127
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    );
    let (got_checked_b, _, _) = eval_software_module(
        &checked_mod.words,
        &mem,
        box_range,
        ray_add_diff,
        tsharp_m0,
        false,
        false,
    );
    let (got_native_b, _, _) = eval_software_module(
        &native_mod.words,
        &mem,
        box_range,
        ray_add_diff,
        tsharp_m0,
        false,
        false,
    );
    assert_eq!(
        got_checked_b,
        ref_box_intersect(spec, &mem, box_range, ray_add_diff, tsharp_m0)
    );
    assert_eq!(
        got_native_b,
        ref_box_intersect_native(spec, &mem, box_range, ray_add_diff, tsharp_m0)
    );
    // Child 1 (0x2005) misses in CheckedPortable (row 6 -> +Inf) and hits in NativeFloatPreserve!
    assert!(!got_checked_b.contains(&0x2005));
    assert!(got_native_b.contains(&0x2005));

    // 3. Special cases where NativeFloatPreserve matches CheckedPortable:
    //    -0.0 product canonicalization, 0*Inf axis skip (R3), NaN ray (R1),
    //    box16 widening, and triangles (tags 0..=3, modes 0 & 1, shared edge, back face).
    for (ptr, ray, tsharp) in [
        // -0.0 product: (0.0 - 0.0) * (-1.0) = -0.0 -> canonicalized to +0.0 before key!
        (
            box_range,
            TestRay::from_f32(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            tsharp_m0,
        ),
        // R3 axis-parallel ray on slab boundary (0 * Inf = NaN -> skip axis).
        (
            box_range,
            TestRay::from_f32(10.0, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
        // R1 NaN ray -> all miss.
        (
            box_range,
            TestRay::from_f32(f32::NAN, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
        // box16 ordinary hit.
        (
            box16_ptr,
            TestRay::from_f32(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
    ] {
        let (gn, _, _) =
            eval_software_module(&native_mod.words, &mem, ptr, ray, tsharp, false, false);
        assert_eq!(gn, ref_box_intersect_native(spec, &mem, ptr, ray, tsharp));
        assert_eq!(gn, ref_box_intersect(spec, &mem, ptr, ray, tsharp));
    }

    for (ptr, ray, tsharp) in [
        (
            tri_ptrs[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
        (
            tri_ptrs[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m1,
        ),
        (
            tri_ptrs[1],
            TestRay::from_f32(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m1,
        ),
        (
            tri_ptrs[0],
            TestRay::from_f32(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
        (
            tri_ptrs[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 2.0], [0.0, 0.0, -1.0]),
            tsharp_m0,
        ),
        (
            tri_ptrs[0],
            TestRay::from_f32(f32::INFINITY, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0,
        ),
    ] {
        let (gn, _, _) =
            eval_software_module(&native_mod.words, &mem, ptr, ray, tsharp, false, false);
        assert_eq!(gn, ref_tri_intersect_native(spec, &mem, ptr, ray, tsharp));
        assert_eq!(gn, ref_tri_intersect(spec, &mem, ptr, ray, tsharp));
    }

    // 4. Combined GuestVaHook + NativeFloatPreserve passes spirv-val and interpreter.
    let combined = emit_compute_with_options(
        &prog,
        &no_io(),
        19,
        [1, 1, 1],
        0,
        software_options(spec)
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
            .with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
    )
    .expect("emit combined GuestVaHook + NativeFloatPreserve");
    validate_vulkan_spirv("bvh_sw_guest_va_hook_native_float", &combined.words);
    assert!(find_named_id(&combined.words, "gantry_bvh_translate_va").is_some());
    let (gc, _, _) = eval_software_module(
        &combined.words,
        &mem,
        tri_ptrs[0],
        TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        tsharp_m0,
        false,
        false,
    );
    assert_eq!(
        gc,
        ref_tri_intersect_native(
            spec,
            &mem,
            tri_ptrs[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
            tsharp_m0
        )
    );
}

// ============================================================================
// Opt-in BvhTelemetry counters (#218)
// ============================================================================

fn spirv_has_opcode(words: &[u32], target_op: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) == target_op {
            return true;
        }
        i += len.max(1);
    }
    false
}

fn build_telemetry_root() -> (RootBlock, Vec<(u8, SgprBinding)>) {
    // Field 0: Constants(19) for s[0..19] (out ptr, tsharp, ray addr dwords).
    // Field 1: Constants(2) for telemetry u64 BDA (unbound to SGPRs, loaded directly).
    let root = RootBlock::layout(&[RootShape::Constants(19), RootShape::Constants(2)], false)
        .expect("telemetry root");
    let bindings: Vec<(u8, SgprBinding)> = (0..19u32)
        .map(|d| (d as u8, SgprBinding::Constant { field: 0, dword: d }))
        .collect();
    (root, bindings)
}

fn eval_telemetry_case(
    words: &[u32],
    mem: &BTreeMap<u64, u32>,
    telem_addr: u64,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
    wide: bool,
    a16: bool,
) -> ([u32; 4], [u32; 16], BTreeMap<u64, u32>) {
    let out_addr = 0x0000_0003_0000_0000u64;
    let mut push = pack_bvh_push(out_addr, tsharp, ptr, ray, wide, a16);
    push.resize(19, 0);
    push.push(telem_addr as u32);
    push.push((telem_addr >> 32) as u32);
    let mut env = Env::new(push, [0, 0, 0], mem.clone());
    if telem_addr != 0 {
        for i in 0..16u64 {
            env.memory.entry(telem_addr + i * 4).or_insert(0);
        }
    }
    run_spirv(words, &mut env);
    let res: [u32; 4] = std::array::from_fn(|i| {
        env.memory
            .get(&(out_addr + 4 * i as u64))
            .copied()
            .expect("bvh store")
    });
    let counters: [u32; 16] = std::array::from_fn(|i| {
        if telem_addr == 0 {
            env.memory.get(&(i as u64 * 4)).copied().unwrap_or(0)
        } else {
            env.memory
                .get(&(telem_addr + i as u64 * 4))
                .copied()
                .unwrap_or(0)
        }
    });
    (res, counters, env.memory)
}

#[test]
fn bvh_telemetry_off_is_byte_identical_and_rejects_invalid_config() {
    let spec = BvhSpec::rdna2_public_spec();
    assert_eq!(EmitOptions::default().bvh_telemetry(), BvhTelemetry::Off);

    // 1. Byte-identical when BvhTelemetry::Off is passed explicitly.
    let (root, bindings) = build_telemetry_root();
    let prog = build_single_bvh_shader(false, false, false, false);
    let implicit =
        emit_compute_root_with(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0, software_options(spec))
            .expect("implicit off");
    let explicit_off = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(BvhTelemetry::Off),
    )
    .expect("explicit off");
    assert_eq!(implicit.words, explicit_off.words);
    assert!(!spirv_has_opcode(&implicit.words, OP_ATOMIC_I_ADD));

    // 2. Non-BVH shader remains byte-identical even with CountersAt set.
    let plain = build(&[
        0x7E00_0281, // v_mov_b32 v0, 1
        0xBF81_0000, // s_endpgm
    ]);
    let plain_default =
        emit_compute_with_options(&plain, &no_io(), 0, [1, 1, 1], 0, EmitOptions::default())
            .expect("plain default");
    let plain_telem = emit_compute_with_options(
        &plain,
        &no_io(),
        0,
        [1, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_telemetry(BvhTelemetry::CountersAt {
                field: 99,
                lo_dword: 0,
            }),
    )
    .expect("plain with bvh telemetry");
    assert_eq!(plain_default.words, plain_telem.words);

    // 3. StubMiss remains byte-identical with CountersAt set.
    let stub_prog = build(&BVH_STUB_WORDS);
    let stub_base = emit_compute_with_options(
        &stub_prog,
        &tid_io(&stub_prog),
        8,
        [64, 1, 1],
        0,
        stub_options(),
    )
    .expect("stub default");
    let stub_telem = emit_compute_with_options(
        &stub_prog,
        &tid_io(&stub_prog),
        8,
        [64, 1, 1],
        0,
        stub_options().with_bvh_telemetry(BvhTelemetry::CountersAt {
            field: 1,
            lo_dword: 0,
        }),
    )
    .expect("stub with bvh telemetry");
    assert_eq!(stub_base.words, stub_telem.words);

    // 4. Invalid CountersAt configurations are rejected cleanly for Software BVH.
    let err_legacy = emit_compute_with_options(
        &prog,
        &no_io(),
        19,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(BvhTelemetry::CountersAt {
            field: 0,
            lo_dword: 0,
        }),
    )
    .expect_err("legacy mode must reject bvh telemetry");
    assert!(matches!(err_legacy, ShaderError::Unsupported { what: "bvh telemetry", .. }));

    let err_oob_field = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(BvhTelemetry::CountersAt {
            field: 2,
            lo_dword: 0,
        }),
    )
    .expect_err("oob field");
    assert!(matches!(err_oob_field, ShaderError::Unsupported { what: "bvh telemetry", .. }));

    let err_oob_dword = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(BvhTelemetry::CountersAt {
            field: 1,
            lo_dword: 1,
        }),
    )
    .expect_err("lo_dword + 2 > count");
    assert!(matches!(err_oob_dword, ShaderError::Unsupported { what: "bvh telemetry", .. }));

    let bad_root = RootBlock::layout(&[RootShape::Constants(19), RootShape::Descriptor], false)
        .expect("bad root");
    let err_non_const = emit_compute_root_with(
        &prog,
        &no_io(),
        &bad_root,
        &bindings,
        [1, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(BvhTelemetry::CountersAt {
            field: 1,
            lo_dword: 0,
        }),
    )
    .expect_err("non-constants field");
    assert!(matches!(err_non_const, ShaderError::Unsupported { what: "bvh telemetry", .. }));
}

#[test]
fn bvh_telemetry_exact_counts_zero_bda_invalid_tags_and_exec_mask() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let opts = software_options(spec).with_bvh_telemetry(BvhTelemetry::CountersAt {
        field: 1,
        lo_dword: 0,
    });

    // Wave32 & Wave64 + GuestVaHook must all pass spirv-val --target-env vulkan1.3.
    let prog_w32 = build_single_bvh_shader(false, false, false, false);
    let mod_w32 = emit_compute_root_with(&prog_w32, &no_io(), &root, &bindings, [32, 1, 1], 0, opts.clone())
        .expect("emit w32 telemetry");
    validate_vulkan_spirv("bvh_telemetry_w32", &mod_w32.words);
    assert!(spirv_has_opcode(&mod_w32.words, OP_ATOMIC_I_ADD));

    let prog_w64 = build_single_bvh_shader(false, false, false, true);
    let mod_w64 = emit_compute_root_with(&prog_w64, &no_io(), &root, &bindings, [64, 1, 1], 0, opts.clone())
        .expect("emit w64 telemetry");
    validate_vulkan_spirv("bvh_telemetry_w64", &mod_w64.words);

    let mod_hook = emit_compute_root_with(
        &prog_w32,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        opts.clone().with_bvh_address_mode(BvhAddressMode::GuestVaHook),
    )
    .expect("emit hook telemetry");
    validate_vulkan_spirv("bvh_telemetry_va_hook", &mod_hook.words);

    // Build synthetic BVH in memory at bvh_base.
    let bvh_base = 0x0000_0001_0000_0000u64;
    let telem_addr = 0x0000_0004_0000_0000u64;
    let mut mem = BTreeMap::new();
    // Granule 0 (box16): 2 empty children (u32::MAX) + 2 non-empty (slot 0 hits, slot 2 misses).
    let b16_ptr = write_box16(
        &mut mem,
        bvh_base,
        0,
        [0x105, u32::MAX, 0x205, u32::MAX],
        [
            f16_aabb([0.0, 0.0, 1.0], [1.0, 1.0, 2.0]),
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f16_aabb([5.0, 5.0, 1.0], [6.0, 6.0, 2.0]),
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ],
    );
    // Granule 2 (box32): 1 empty child + 3 non-empty (slots 0 and 2 hit, slot 3 misses).
    let b32_ptr = write_box32(
        &mut mem,
        bvh_base,
        2,
        [0x100, u32::MAX, 0x200, 0x300],
        [
            f32_aabb([-1.0, -1.0, 1.0], [2.0, 2.0, 5.0]),
            f32_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f32_aabb([0.0, 0.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([9.0, 9.0, 1.0], [10.0, 10.0, 2.0]),
        ],
    );
    // Granule 4 (tri): simple triangle at z = 2.
    let tri_ptrs = write_tri_node(
        &mut mem,
        bvh_base,
        4,
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 0.0, 0.0],
        ],
        0x42,
    );
    let tsharp_ok = make_bvh_tsharp(bvh_base, 15, 0, true, 8);
    let tsharp_bad_type = make_bvh_tsharp(bvh_base, 15, 0, true, 4);
    let ray_hit = TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let ray_miss = TestRay::from_f32(10.0, [10.0, 10.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_nan = TestRay::from_f32(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);

    // [box16_tests, box32_tests, tri_tests, tri_hits, box_hits, invalid_nodes,
    //  tri_bad_or_degenerate, translate_invalid_nodes, box_inverted_bounds_rejected,
    //  box_hit_child_box, box_hit_child_tri, box_hit_child_instance,
    //  box_hit_child_other, box_nan_bounds_rejected, box_ray_bad_rejected,
    //  box_miss_slab]
    let (_, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, b16_ptr, ray_hit, tsharp_ok, false, false);
    assert_eq!(
        c,
        [2, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        "box16 2 non-empty, 1 hit (box child 0x105), 1 slab miss"
    );

    let (_, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, b32_ptr, ray_hit, tsharp_ok, false, false);
    assert_eq!(
        c,
        [0, 3, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
        "box32 3 non-empty, 2 hits (tri children 0x100/0x200), 1 slab miss"
    );

    let (res_hit, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, tri_ptrs[0], ray_hit, tsharp_ok, false, false);
    assert_eq!(res_hit[3], 1);
    assert_eq!(c, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "tri hit");

    let (res_miss, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, tri_ptrs[0], ray_miss, tsharp_ok, false, false);
    assert_eq!(res_miss[3], 0);
    assert_eq!(c, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "tri miss");

    let (res_nan, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, tri_ptrs[0], ray_nan, tsharp_ok, false, false);
    assert_eq!(res_nan, [0, 0, 0, 0]);
    assert_eq!(
        c,
        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "tri T1 NaN counts test and tri_bad_or_degenerate"
    );

    // Invalid tags 6 & 7, OOB pointer, and wrong T# type.
    for (label, ptr, ts) in [
        ("tag6", 6u64, tsharp_ok),
        ("tag7", 7u64, tsharp_ok),
        ("oob", (20u64 << 3) | 5, tsharp_ok),
        ("bad_tsharp", tri_ptrs[0], tsharp_bad_type),
    ] {
        let (res, c, _) = eval_telemetry_case(&mod_w32.words, &mem, telem_addr, ptr, ray_hit, ts, false, false);
        assert_eq!(res, [u32::MAX; 4], "{label} returns invalid");
        assert_eq!(
            c,
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "{label} invalid_nodes=1, translate_invalid=0"
        );
    }

    // GuestVaHook returning 0 counts both invalid_nodes=1 and translate_invalid_nodes=1.
    let zero_hook = rewrite_va_hook_rebase(&mod_hook.words, bvh_base + 0x0010_0000, 64, bvh_base);
    let (res_zh, c_zh, _) = eval_telemetry_case(&zero_hook, &mem, telem_addr, tri_ptrs[0], ray_hit, tsharp_ok, false, false);
    assert_eq!(res_zh, [u32::MAX; 4]);
    assert_eq!(
        c_zh,
        [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "GuestVaHook returning 0 increments invalid_nodes and translate_invalid_nodes"
    );

    // Zero-BDA is a strict no-op (no writes at address 0..64).
    let (res_z, c_z, mem_z) = eval_telemetry_case(&mod_w32.words, &mem, 0, b32_ptr, ray_hit, tsharp_ok, false, false);
    assert_eq!(res_z[0], 0x100);
    assert_eq!(c_z, [0; 16], "zero BDA leaves counters untouched");
    for off in 0..16u64 {
        assert!(!mem_z.contains_key(&(off * 4)), "zero BDA must not write addr {}", off * 4);
    }

    // Masked-off EXEC lane MUST NOT increment invalid_nodes (or any counter).
    let mut masked_words = Vec::new();
    // s[0..19] = out_ptr (0..1), tsharp (4..7), addr (8..18)
    for i in 0..11u32 {
        masked_words.push(0x7E00_0200 | ((1 + i) << 17) | (8 + i));
    }
    // Save exec, mask off lane 0 (v0 == 0, v_cmpx_ne_u32 0, v0).
    masked_words.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_0080, // v_cmpx_ne_u32 0, v0 (lane 0 masked off!)
    ]);
    masked_words.extend(mimg_bvh(BVH_OP, 16, 1, 4, false));
    masked_words.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0xBF81_0000, // s_endpgm
    ]);
    let masked_prog = build(&masked_words);
    let tid = masked_prog
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, val)| *val)
        .expect("v0 input");
    let masked_io = Io {
        inputs: vec![(tid, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let masked_mod = emit_compute_root_with(&masked_prog, &masked_io, &root, &bindings, [32, 1, 1], 0, opts)
        .expect("emit masked telemetry");
    validate_vulkan_spirv("bvh_telemetry_masked_exec", &masked_mod.words);
    let mut push = pack_bvh_push(0x3_0000_0000, tsharp_ok, tri_ptrs[0], ray_hit, false, false);
    push.resize(19, 0);
    push.push(telem_addr as u32);
    push.push((telem_addr >> 32) as u32);
    let mut env = Env::new(push, [0, 0, 0], mem.clone());
    for i in 0..16u64 {
        env.memory.insert(telem_addr + i * 4, 0);
    }
    run_spirv(&masked_mod.words, &mut env);
    let masked_counters: [u32; 16] = std::array::from_fn(|i| env.memory[&(telem_addr + i as u64 * 4)]);
    assert_eq!(masked_counters, [0; 16], "masked-off EXEC lane must not increment any counter");
}

#[test]
fn software_bvh_tri_mode1_miss_sentinel_tiny_scale_and_telemetry_slots() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let telem_opts = |float_mode: BvhFloatMode| {
        software_options(spec)
            .with_bvh_float_mode(float_mode)
            .with_bvh_telemetry(BvhTelemetry::CountersAt {
                field: 1,
                lo_dword: 0,
            })
    };

    let prog = build_single_bvh_shader(false, false, false, false);
    let mod_checked = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        telem_opts(BvhFloatMode::CheckedPortable),
    )
    .expect("emit checked telemetry");
    validate_vulkan_spirv("bvh_g233_checked", &mod_checked.words);

    let mod_native = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        telem_opts(BvhFloatMode::NativeFloatPreserve),
    )
    .expect("emit native telemetry");
    validate_vulkan_spirv("bvh_g233_native", &mod_native.words);

    let mod_hook = emit_compute_root_with(
        &prog,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        telem_opts(BvhFloatMode::CheckedPortable)
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook),
    )
    .expect("emit hook telemetry");
    validate_vulkan_spirv("bvh_g233_hook", &mod_hook.words);

    let bvh_base = 0x0000_0001_0000_0000u64;
    let telem_addr = 0x0000_0004_0000_0000u64;
    let mut mem = BTreeMap::new();

    // Granule 0: normal O(1) triangle (tag 0: v0=(0,0,1), v1=(2,0,1), v2=(0,2,1), I_SRC=1, J_SRC=2).
    let tri_o1 = write_tri_node(
        &mut mem,
        bvh_base,
        0,
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [0.0; 3],
        ],
        0x0000_0909,
    );

    // Granule 1: tiny-scale 2^-113 quantized BLAS triangle quad (tags 0 and 1 share edge v1-v2).
    let s113 = f32::from_bits((127 - 113) << 23); // exact 2^-113
    let inv113 = f32::from_bits((127 + 113) << 23); // exact 2^+113
    let tri_113 = write_tri_node(
        &mut mem,
        bvh_base,
        1,
        [
            [0.0, 0.0, s113],
            [2.0 * s113, 0.0, s113],
            [0.0, 2.0 * s113, s113],
            [3.0 * s113, 3.0 * s113, s113], // different exp_m from tag 0 to stress watertightness
            [0.0; 3],
        ],
        0x0000_0909,
    );

    // Granule 2: tiny-scale 2^-64 and 2^-120 triangles (tag 0 uses 2^-64, granule 3 uses 2^-120).
    let s64 = f32::from_bits((127 - 64) << 23);
    let inv64 = f32::from_bits((127 + 64) << 23);
    let tri_64 = write_tri_node(
        &mut mem,
        bvh_base,
        2,
        [
            [0.0, 0.0, s64],
            [2.0 * s64, 0.0, s64],
            [0.0, 2.0 * s64, s64],
            [0.0; 3],
            [0.0; 3],
        ],
        0x0000_0009,
    );
    let s120 = f32::from_bits((127 - 120) << 23);
    let inv120 = f32::from_bits((127 + 120) << 23);
    let tri_120 = write_tri_node(
        &mut mem,
        bvh_base,
        3,
        [
            [0.0, 0.0, s120],
            [2.0 * s120, 0.0, s120],
            [0.0, 2.0 * s120, s120],
            [0.0; 3],
            [0.0; 3],
        ],
        0x0000_0009,
    );

    // Granule 4: all-zero degenerate triangle (v0 = v1 = v2 = 0).
    let tri_zero = write_tri_node(&mut mem, bvh_base, 4, [[0.0; 3]; 5], 0x0000_0009);

    let t_m0 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, false, 8);
    // Include big_page bit (bit 27 -> 0x0800_0000) + tri_mode1 (bit 24 -> 0x0100_0000) => t3 = 0x8900_0000 | size_hi
    let mut t_m1 = make_bvh_tsharp_mode(bvh_base, 15, 0, true, true, 8);
    t_m1[3] |= 1u32 << 27;

    let mode1_miss_sentinel = [0x7F80_0000u32, 0x3F80_0000, 0, 0];

    // 1. tri_mode1 hit vs miss sentinel across CheckedPortable and NativeFloatPreserve.
    let ray_o1_hit = TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let ray_o1_miss_geo = TestRay::from_f32(10.0, [5.0, 5.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_o1_miss_behind = TestRay::from_f32(10.0, [0.5, 0.5, 2.0], [0.0, 0.0, 1.0]);
    let ray_o1_miss_extent = TestRay::from_f32(0.5, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let ray_o1_parallel = TestRay::from_f32(10.0, [0.5, 0.5, 1.0], [1.0, 0.0, 0.0]);
    let ray_t1_nan = TestRay::from_f32(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let ray_t2_zero_dir =
        TestRay::from_f32_with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);

    for (label, words) in [
        ("checked", &mod_checked.words),
        ("native", &mod_native.words),
    ] {
        // Hit in mode 1 returns exact (t_num, t_denom, u, v) with t=1.0, u=0.25, v=0.25.
        let (hit_m1, c_hit, _) =
            eval_telemetry_case(words, &mem, telem_addr, tri_o1[0], ray_o1_hit, t_m1, false, false);
        assert_eq!(f32::from_bits(hit_m1[0]) / f32::from_bits(hit_m1[1]), 1.0, "{label} m1 hit t");
        assert_eq!(f32::from_bits(hit_m1[2]) / f32::from_bits(hit_m1[1]), 0.25, "{label} m1 hit u");
        assert_eq!(f32::from_bits(hit_m1[3]) / f32::from_bits(hit_m1[1]), 0.25, "{label} m1 hit v");
        assert_eq!(c_hit, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "{label} o1 hit counters");

        // Geometric / behind / extent misses: mode 1 returns [+Inf, 1.0, 0, 0], slot [6] stays 0.
        for (miss_name, ray) in [
            ("geo_miss", ray_o1_miss_geo),
            ("behind_miss", ray_o1_miss_behind),
            ("extent_miss", ray_o1_miss_extent),
        ] {
            let (res_m1, c_m1, _) =
                eval_telemetry_case(words, &mem, telem_addr, tri_o1[0], ray, t_m1, false, false);
            assert_eq!(res_m1, mode1_miss_sentinel, "{label} {miss_name} mode1 sentinel");
            assert_eq!(c_m1, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "{label} {miss_name} slot[6]=0");
        }

        // Degenerate / parallel / T1 / T2 misses: mode 1 returns [+Inf, 1.0, 0, 0], slot [6] == 1!
        for (bad_name, ptr, ray) in [
            ("all_zero_tri", tri_zero[0], ray_o1_hit),
            ("parallel_ray", tri_o1[0], ray_o1_parallel),
            ("t1_nan", tri_o1[0], ray_t1_nan),
            ("t2_zero_dir", tri_o1[0], ray_t2_zero_dir),
        ] {
            let (res_m1, c_m1, _) =
                eval_telemetry_case(words, &mem, telem_addr, ptr, ray, t_m1, false, false);
            assert_eq!(res_m1, mode1_miss_sentinel, "{label} {bad_name} mode1 sentinel");
            assert_eq!(
                c_m1,
                [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "{label} {bad_name} increments tri_bad_or_degenerate"
            );
            // Mode 0 preserves hit_status=0 and [0;4] on T1/T2.
            let (res_m0, c_m0, _) =
                eval_telemetry_case(words, &mem, telem_addr, ptr, ray, t_m0, false, false);
            assert_eq!(res_m0[3], 0, "{label} {bad_name} mode0 miss");
            if bad_name.starts_with("t1_") || bad_name.starts_with("t2_") {
                assert_eq!(res_m0, [0; 4], "{label} {bad_name} mode0 T1/T2 zeros");
            }
            assert_eq!(
                c_m0,
                [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "{label} {bad_name} mode0 increments tri_bad_or_degenerate"
            );
        }

        // 2. Tiny-scale 2^-113 quantized BLAS (scaled ray: orig/dir ~ 2^-113, inv ~ 2^+113).
        let ray_113_hit = TestRay::from_f32_with_inv(
            10.0,
            [0.5 * s113, 0.5 * s113, 0.0],
            [0.0, 0.0, s113],
            [f32::INFINITY, f32::INFINITY, inv113],
        );
        let ray_113_oblique = TestRay::from_f32_with_inv(
            10.0,
            [0.25 * s113, 0.25 * s113, 0.0],
            [0.5 * s113, 0.25 * s113, s113],
            [2.0 * inv113, 4.0 * inv113, inv113],
        );
        let ray_113_unit_dir = TestRay::from_f32(
            10.0 * s113,
            [0.5 * s113, 0.5 * s113, 0.0],
            [0.0, 0.0, 1.0],
        );
        let ray_113_miss = TestRay::from_f32_with_inv(
            10.0,
            [3.0 * s113, 3.0 * s113, 0.0],
            [0.0, 0.0, s113],
            [f32::INFINITY, f32::INFINITY, inv113],
        );
        let ray_64_hit = TestRay::from_f32_with_inv(
            10.0,
            [0.5 * s64, 0.5 * s64, 0.0],
            [0.0, 0.0, s64],
            [f32::INFINITY, f32::INFINITY, inv64],
        );
        let ray_120_hit = TestRay::from_f32_with_inv(
            10.0,
            [0.5 * s120, 0.5 * s120, 0.0],
            [0.0, 0.0, s120],
            [f32::INFINITY, f32::INFINITY, inv120],
        );

        for (scale_name, ptr, ray, want_t, want_u, want_v) in [
            ("scale_2^-113_axis", tri_113[0], ray_113_hit, 1.0f32, 0.25f32, 0.25f32),
            ("scale_2^-113_oblique", tri_113[0], ray_113_oblique, 1.0, 0.375, 0.25),
            ("scale_2^-113_unit_dir", tri_113[0], ray_113_unit_dir, s113, 0.25, 0.25),
            ("scale_2^-64", tri_64[0], ray_64_hit, 1.0, 0.25, 0.25),
            ("scale_2^-120", tri_120[0], ray_120_hit, 1.0, 0.25, 0.25),
        ] {
            let (r_m0, c_m0, _) =
                eval_telemetry_case(words, &mem, telem_addr, ptr, ray, t_m0, false, false);
            assert_eq!(r_m0[3], 1, "{label} {scale_name} mode0 must hit");
            assert_eq!(c_m0, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "{label} {scale_name} tri_hits=1");
            let (r_m1, c_m1, _) =
                eval_telemetry_case(words, &mem, telem_addr, ptr, ray, t_m1, false, false);
            assert_eq!(c_m1, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "{label} {scale_name} m1 tri_hits=1");
            let t = f32::from_bits(r_m1[0]) / f32::from_bits(r_m1[1]);
            let u = f32::from_bits(r_m1[2]) / f32::from_bits(r_m1[1]);
            let v = f32::from_bits(r_m1[3]) / f32::from_bits(r_m1[1]);
            assert_eq!(t, want_t, "{label} {scale_name} t");
            assert_eq!(u, want_u, "{label} {scale_name} u");
            assert_eq!(v, want_v, "{label} {scale_name} v");
            // Matches Rust oracle bit-for-bit.
            assert_eq!(r_m1, ref_tri_intersect(spec, &mem, ptr, ray, t_m1), "{label} {scale_name}");
        }

        // Tiny-scale miss in mode 1 returns [+Inf, 1.0, 0, 0] with tri_hits=0, slot[6]=0.
        let (r_113_miss, c_113_miss, _) = eval_telemetry_case(
            words,
            &mem,
            telem_addr,
            tri_113[0],
            ray_113_miss,
            t_m1,
            false,
            false,
        );
        assert_eq!(r_113_miss, mode1_miss_sentinel, "{label} 2^-113 miss sentinel");
        assert_eq!(c_113_miss, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "{label} 2^-113 miss counters");

        // Shared-edge watertightness at 2^-113 scale across tags 0 and 1 (different exp_m).
        for step in 1..16u32 {
            let f = step as f32 / 16.0;
            let px = (2.0 * f) * s113;
            let py = (2.0 * (1.0 - f)) * s113;
            let edge_ray = TestRay::from_f32_with_inv(
                10.0,
                [px, py, 0.0],
                [0.0, 0.0, s113],
                [f32::INFINITY, f32::INFINITY, inv113],
            );
            let (r0, _, _) =
                eval_telemetry_case(words, &mem, telem_addr, tri_113[0], edge_ray, t_m0, false, false);
            let (r1, _, _) =
                eval_telemetry_case(words, &mem, telem_addr, tri_113[1], edge_ray, t_m0, false, false);
            assert!(
                r0[3] == 1 || r1[3] == 1,
                "{label} 2^-113 shared-edge crack at step {step}"
            );
        }
    }

    // 3. Telemetry slot [7] (`translate_invalid_nodes`) splits GuestVaHook==0 from tag-6/7/OOB.
    let zero_hook = rewrite_va_hook_rebase(&mod_hook.words, bvh_base + 0x0010_0000, 64, bvh_base);
    let (res_unmapped, c_unmapped, _) = eval_telemetry_case(
        &zero_hook,
        &mem,
        telem_addr,
        tri_o1[0],
        ray_o1_hit,
        t_m1,
        false,
        false,
    );
    assert_eq!(res_unmapped, [u32::MAX; 4]);
    assert_eq!(
        c_unmapped,
        [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "unmapped VA via GuestVaHook==0 increments both invalid_nodes and translate_invalid_nodes"
    );
    let (res_tag6, c_tag6, _) =
        eval_telemetry_case(&zero_hook, &mem, telem_addr, 6u64, ray_o1_hit, t_m1, false, false);
    assert_eq!(res_tag6, [u32::MAX; 4]);
    assert_eq!(
        c_tag6,
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "tag 6 hits invalid_blk only: invalid_nodes=1, translate_invalid_nodes=0"
    );
}

fn assert_bvh_telemetry_partitions(c: [u32; 16], label: &str) {
    let box_total = c[0] + c[1];
    let box_outcomes = c[4] + c[15] + c[8] + c[13] + c[14];
    assert_eq!(
        box_outcomes, box_total,
        "{label}: box outcome partition mismatch: hits({}) + slab_miss({}) + inv({}) + nan({}) + ray_bad({}) != box16({}) + box32({})",
        c[4], c[15], c[8], c[13], c[14], c[0], c[1]
    );
    let child_tags = c[9] + c[10] + c[11] + c[12];
    assert_eq!(
        child_tags, c[4],
        "{label}: hit child tag partition mismatch: box({}) + tri({}) + inst({}) + other({}) != box_hits({})",
        c[9], c[10], c[11], c[12], c[4]
    );
}

#[test]
fn software_bvh_inverted_aabb_slab_edges_and_telemetry_16_slots() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let prog = build_single_bvh_shader(false, false, false, false);

    let emit_pair = |float_mode: BvhFloatMode, name: &str| {
        let base_opts = software_options(spec).with_bvh_float_mode(float_mode);
        let mod_off = emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            base_opts.clone(),
        )
        .expect("emit off");
        let mod_explicit_off = emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            base_opts.clone().with_bvh_telemetry(BvhTelemetry::Off),
        )
        .expect("emit explicit off");
        assert_eq!(
            mod_off.words, mod_explicit_off.words,
            "{name}: BvhTelemetry::Off must stay byte-identical"
        );
        validate_vulkan_spirv(&format!("bvh_g235_{name}_off"), &mod_off.words);

        let mod_on = emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            base_opts.with_bvh_telemetry(BvhTelemetry::CountersAt {
                field: 1,
                lo_dword: 0,
            }),
        )
        .expect("emit on");
        validate_vulkan_spirv(&format!("bvh_g235_{name}_on"), &mod_on.words);
        (mod_off.words, mod_on.words)
    };

    let (checked_off, checked_on) = emit_pair(BvhFloatMode::CheckedPortable, "checked");
    let (native_off, native_on) = emit_pair(BvhFloatMode::NativeFloatPreserve, "native");

    let bvh_base = 0x0000_0001_0000_0000u64;
    let telem_addr = 0x0000_0004_0000_0000u64;
    let mut mem = BTreeMap::new();

    // Granule 0..1 (box32): all-axis inverted [+FLT_MAX, -FLT_MAX], single-axis X, Y, Z inverted.
    let b32_inv = write_box32(
        &mut mem,
        bvh_base,
        0,
        [0x105, 0x204, 0x300, 0x406],
        [
            f32_aabb([f32::MAX, f32::MAX, f32::MAX], [-f32::MAX, -f32::MAX, -f32::MAX]),
            f32_aabb([2.0, -1.0, 1.0], [-2.0, 1.0, 3.0]),
            f32_aabb([-1.0, 2.0, 1.0], [1.0, -2.0, 3.0]),
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 1.0]),
        ],
    );

    // Granule 2 (box16): all-axis inverted [+65504, -65504], single-axis X, Y, Z inverted.
    let b16_inv = write_box16(
        &mut mem,
        bvh_base,
        2,
        [0x115, 0x214, 0x310, 0x416],
        [
            f16_aabb([65504.0, 65504.0, 65504.0], [-65504.0, -65504.0, -65504.0]),
            f16_aabb([2.0, -1.0, 1.0], [-2.0, 1.0, 3.0]),
            f16_aabb([-1.0, 2.0, 1.0], [1.0, -2.0, 3.0]),
            f16_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 1.0]),
        ],
    );

    // Granule 4..5 (box32): degenerate zero-thickness & point boxes including [+0.0, -0.0] and [-0.0, +0.0].
    let b32_degen = write_box32(
        &mut mem,
        bvh_base,
        4,
        [0x504, 0x501, 0x506, 0x507],
        [
            // Slot 0 (box16 tag 4): [+0.0, +0.0, 2.0] .. [-0.0, -0.0, 2.0] (degenerate point, NOT inverted!)
            (
                [0x0000_0000, 0x0000_0000, 2.0f32.to_bits()],
                [0x8000_0000, 0x8000_0000, 2.0f32.to_bits()],
            ),
            // Slot 1 (tri1 tag 1): [-0.0, -1.0, 1.0] .. [+0.0, 1.0, 3.0] (zero-thickness X plane at 0)
            (
                [0x8000_0000, (-1.0f32).to_bits(), 1.0f32.to_bits()],
                [0x0000_0000, 1.0f32.to_bits(), 3.0f32.to_bits()],
            ),
            // Slot 2 (instance tag 6): [1.0, 1.0, 2.0] .. [1.0, 1.0, 2.0] (point at (1,1,2))
            f32_aabb([1.0, 1.0, 2.0], [1.0, 1.0, 2.0]),
            // Slot 3 (other tag 7): [-1.0, -1.0, 3.0] .. [1.0, 1.0, 3.0] (Z plane at z=3)
            f32_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 3.0]),
        ],
    );

    // Granule 6 (box16): degenerate [+0.0, -0.0] & point boxes across all 4 child-tag classes.
    let b16_degen = write_box16(
        &mut mem,
        bvh_base,
        6,
        [0x605, 0x602, 0x606, 0x607],
        [
            // Slot 0 (box32 tag 5): [+0.0, +0.0, 2.0] .. [-0.0, -0.0, 2.0]
            ([0x0000, 0x0000, f32_to_f16(2.0)], [0x8000, 0x8000, f32_to_f16(2.0)]),
            // Slot 1 (tri2 tag 2): [-0.0, -1.0, 1.0] .. [+0.0, 1.0, 3.0]
            (
                [0x8000, f32_to_f16(-1.0), f32_to_f16(1.0)],
                [0x0000, f32_to_f16(1.0), f32_to_f16(3.0)],
            ),
            // Slot 2 (instance tag 6): [1.0, 1.0, 2.0] .. [1.0, 1.0, 2.0]
            f16_aabb([1.0, 1.0, 2.0], [1.0, 1.0, 2.0]),
            // Slot 3 (other tag 7): [-1.0, -1.0, 3.0] .. [1.0, 1.0, 3.0]
            f16_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 3.0]),
        ],
    );

    // Granule 8..9 (box32): mixed outcomes: valid hit, slab miss, inverted [+Inf, -Inf], NaN + inverted.
    let b32_outcomes = write_box32(
        &mut mem,
        bvh_base,
        8,
        [0x705, 0x703, 0x706, 0x707],
        [
            // Slot 0 (box32): normal box [-1,-1,1]..[1,1,4]
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 4.0]),
            // Slot 1 (tri3): normal box [5,5,1]..[6,6,4]
            f32_aabb([5.0, 5.0, 1.0], [6.0, 6.0, 4.0]),
            // Slot 2 (instance): inverted [+Inf, -Inf] on X
            f32_aabb([f32::INFINITY, -1.0, 1.0], [f32::NEG_INFINITY, 1.0, 4.0]),
            // Slot 3 (other): NaN in min_x AND inverted in Y (2.0 > -2.0) -> MUST be nan_reject, NOT inverted_reject!
            (
                [0x7FC0_0001, 2.0f32.to_bits(), 1.0f32.to_bits()],
                [1.0f32.to_bits(), (-2.0f32).to_bits(), 4.0f32.to_bits()],
            ),
        ],
    );

    // Granule 10 (box16): mixed outcomes: valid hit, slab miss, inverted, NaN + inverted.
    let b16_outcomes = write_box16(
        &mut mem,
        bvh_base,
        10,
        [0x804, 0x800, 0x806, 0x807],
        [
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 4.0]),
            f16_aabb([5.0, 5.0, 1.0], [6.0, 6.0, 4.0]),
            f16_aabb([65504.0, -1.0, 1.0], [-65504.0, 1.0, 4.0]),
            // NaN in min_x (0x7E01) AND inverted in Y (2.0 > -2.0) -> nan_reject, NOT inverted_reject!
            (
                [0x7E01, f32_to_f16(2.0), f32_to_f16(1.0)],
                [f32_to_f16(1.0), f32_to_f16(-2.0), f32_to_f16(4.0)],
            ),
        ],
    );

    // Granule 12..13 (box32): all 4 child-tag classes hit simultaneously (box, tri, inst, other).
    let b32_all_tags = write_box32(
        &mut mem,
        bvh_base,
        12,
        [0x904, 0x903, 0x906, 0x907],
        [
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
            f32_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
        ],
    );

    let t_g0 = make_bvh_tsharp(bvh_base, 15, 0, true, 8);
    let t_g255 = make_bvh_tsharp(bvh_base, 15, 255, true, 8);

    // Ray suite covering positive, negative, parallel (+Inf / -Inf), on-plane, off-plane, and bad rays.
    let ray_pos_z = TestRay::from_f32(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_neg_z = TestRay::from_f32(10.0, [0.0, 0.0, 6.0], [0.0, 0.0, -1.0]);
    let ray_neg_oblique = TestRay::from_f32(20.0, [2.0, 2.0, 6.0], [-0.5, -0.5, -1.0]);
    let ray_par_neg_inf = TestRay::from_f32_with_inv(
        10.0,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::NEG_INFINITY, f32::INFINITY, 1.0],
    );
    let ray_par_on_inv_bound = TestRay::from_f32_with_inv(
        10.0,
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::INFINITY, f32::NEG_INFINITY, 1.0],
    );
    let ray_par_off_plane = TestRay::from_f32_with_inv(
        10.0,
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::INFINITY, f32::INFINITY, 1.0],
    );
    let ray_par_off_plane_neg_inf = TestRay::from_f32_with_inv(
        10.0,
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::NEG_INFINITY, f32::NEG_INFINITY, 1.0],
    );
    let ray_par_inside_boundary = TestRay::from_f32_with_inv(
        10.0,
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::INFINITY, f32::NEG_INFINITY, 1.0],
    );
    let ray_par_outside = TestRay::from_f32_with_inv(
        10.0,
        [-2.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [f32::INFINITY, f32::INFINITY, 1.0],
    );
    let ray_pos_miss_behind = TestRay::from_f32(10.0, [0.0, 0.0, 6.0], [0.0, 0.0, 1.0]);
    let ray_bad_nan = TestRay::from_f32(f32::NAN, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_bad_inf_orig = TestRay::from_f32(10.0, [f32::INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0]);

    for (mode_name, is_native, words_off, words_on) in [
        ("checked", false, &checked_off, &checked_on),
        ("native", true, &native_off, &native_on),
    ] {
        let check_case = |label: &str,
                          ptr: u64,
                          ray: TestRay,
                          tsharp: [u32; 4],
                          expected_res: [u32; 4],
                          expected_cnt: [u32; 16]| {
            let full_label = format!("{mode_name}/{label}");
            let (res_on, cnt, _) =
                eval_telemetry_case(words_on, &mem, telem_addr, ptr, ray, tsharp, false, false);
            let (res_off, _, _) =
                eval_telemetry_case(words_off, &mem, 0, ptr, ray, tsharp, false, false);
            assert_eq!(res_on, res_off, "{full_label}: telemetry on/off output mismatch");
            assert_eq!(res_on, expected_res, "{full_label}: unexpected intersection result");
            assert_eq!(cnt, expected_cnt, "{full_label}: unexpected u32[16] counters");
            assert_bvh_telemetry_partitions(cnt, &full_label);

            let want_ref = if is_native {
                ref_box_intersect_native(spec, &mem, ptr, ray, tsharp)
            } else {
                ref_box_intersect(spec, &mem, ptr, ray, tsharp)
            };
            assert_eq!(res_on, want_ref, "{full_label}: mismatch vs ref_box_intersect");
            if !is_native {
                let want_naive = naive_box_intersect(spec, &mem, ptr, ray, tsharp);
                assert_eq!(res_on, want_naive, "{full_label}: mismatch vs naive_box_intersect");
            }
        };

        // 1. Inverted box32 & box16 MUST reject all 4 children across positive, negative,
        //    parallel (+Inf/-Inf, origin on bound), and max growth g=255.
        for (ray_name, ray) in [
            ("pos_z", ray_pos_z),
            ("neg_z", ray_neg_z),
            ("neg_oblique", ray_neg_oblique),
            ("par_neg_inf", ray_par_neg_inf),
            ("par_on_bound", ray_par_on_inv_bound),
        ] {
            for (g_name, ts) in [("g0", t_g0), ("g255", t_g255)] {
                check_case(
                    &format!("b32_inv_{ray_name}_{g_name}"),
                    b32_inv,
                    ray,
                    ts,
                    [u32::MAX; 4],
                    [0, 4, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0],
                );
                check_case(
                    &format!("b16_inv_{ray_name}_{g_name}"),
                    b16_inv,
                    ray,
                    ts,
                    [u32::MAX; 4],
                    [4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0],
                );
            }
        }

        // 2. Degenerate boxes (including [+0.0, -0.0]): on-plane parallel ray hits slots 0, 1, 3
        //    (misses point at (1,1,2)); off-plane parallel ray (x=0.5) misses slots 0, 1, 2 and hits slot 3!
        check_case(
            "b32_degen_on_plane_pos",
            b32_degen,
            ray_pos_z,
            t_g0,
            [0x501, 0x504, 0x507, u32::MAX],
            [0, 4, 0, 0, 3, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        );
        check_case(
            "b16_degen_on_plane_pos",
            b16_degen,
            ray_pos_z,
            t_g0,
            [0x602, 0x605, 0x607, u32::MAX],
            [4, 0, 0, 0, 3, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        );
        check_case(
            "b32_degen_on_plane_neg_z",
            b32_degen,
            ray_neg_z,
            t_g0,
            [0x501, 0x507, 0x504, u32::MAX],
            [0, 4, 0, 0, 3, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        );
        check_case(
            "b16_degen_on_plane_neg_z",
            b16_degen,
            ray_neg_z,
            t_g0,
            [0x602, 0x607, 0x605, u32::MAX],
            [4, 0, 0, 0, 3, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        );
        // Parallel ray at (0.5, 0.0): off-plane for X=0 boxes (slots 0, 1) and (1,1,2) (slot 2),
        // inside [-1,1]x[-1,1] for slot 3 -> only slot 3 hits!
        for (par_name, ray) in [
            ("off_plane_pos_inf", ray_par_off_plane),
            ("off_plane_neg_inf", ray_par_off_plane_neg_inf),
        ] {
            check_case(
                &format!("b32_degen_{par_name}"),
                b32_degen,
                ray,
                t_g0,
                [0x507, u32::MAX, u32::MAX, u32::MAX],
                [0, 4, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3],
            );
            check_case(
                &format!("b16_degen_{par_name}"),
                b16_degen,
                ray,
                t_g0,
                [0x607, u32::MAX, u32::MAX, u32::MAX],
                [4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3],
            );
        }
        // Negative oblique ray from (2,2,6) dir (-0.5,-0.5,-1):
        // At t=3: (0.5, 0.5, 3) -> hits slot 3 (z=3 plane); at t=4: (0,0,2) -> hits slot 0 & slot 1!
        check_case(
            "b32_degen_neg_oblique",
            b32_degen,
            ray_neg_oblique,
            t_g0,
            [0x507, 0x504, 0x501, u32::MAX],
            [0, 4, 0, 0, 3, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
        );

        // 3. Mixed outcomes (1 hit + 1 slab miss + 1 inverted + 1 NaN-and-inverted):
        //    verifies NaN increments slot [13], NOT slot [8]!
        check_case(
            "b32_outcomes_pos",
            b32_outcomes,
            ray_pos_z,
            t_g0,
            [0x705, u32::MAX, u32::MAX, u32::MAX],
            [0, 4, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1],
        );
        check_case(
            "b16_outcomes_pos",
            b16_outcomes,
            ray_pos_z,
            t_g0,
            [0x804, u32::MAX, u32::MAX, u32::MAX],
            [4, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1],
        );
        // Parallel ray on slab boundary (-1, 1) hits slot 0; parallel ray outside (-2, 0) misses slot 0!
        check_case(
            "b32_outcomes_par_boundary",
            b32_outcomes,
            ray_par_inside_boundary,
            t_g0,
            [0x705, u32::MAX, u32::MAX, u32::MAX],
            [0, 4, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1],
        );
        check_case(
            "b32_outcomes_par_outside",
            b32_outcomes,
            ray_par_outside,
            t_g0,
            [u32::MAX; 4],
            [0, 4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2],
        );
        // Positive ray starting behind box (z=6, dir=+z): slots 0 & 1 slab-miss, slot 2 inverted, slot 3 NaN.
        check_case(
            "b32_outcomes_behind",
            b32_outcomes,
            ray_pos_miss_behind,
            t_g0,
            [u32::MAX; 4],
            [0, 4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2],
        );
        // Negative ray from z=6 looking back (-z): hits slot 0!
        check_case(
            "b32_outcomes_neg_z",
            b32_outcomes,
            ray_neg_z,
            t_g0,
            [0x705, u32::MAX, u32::MAX, u32::MAX],
            [0, 4, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1],
        );

        // 4. ray_bad takes precedence over both bounds_nan and bounds_inverted!
        for (bad_name, ray) in [("nan_ext", ray_bad_nan), ("inf_orig", ray_bad_inf_orig)] {
            check_case(
                &format!("b32_outcomes_ray_bad_{bad_name}"),
                b32_outcomes,
                ray,
                t_g0,
                [u32::MAX; 4],
                [0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0],
            );
            check_case(
                &format!("b16_outcomes_ray_bad_{bad_name}"),
                b16_outcomes,
                ray,
                t_g0,
                [u32::MAX; 4],
                [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0],
            );
        }

        // 5. All four hit child-tag classes (box, tri, instance, other) in one node.
        check_case(
            "b32_all_tags_pos",
            b32_all_tags,
            ray_pos_z,
            t_g0,
            [0x904, 0x903, 0x906, 0x907],
            [0, 4, 0, 0, 4, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        );
        // Reversed sort order for negative ray from z=6: nearest is slot 3 (z in [4,5]), farthest is slot 0!
        check_case(
            "b32_all_tags_neg",
            b32_all_tags,
            ray_neg_z,
            t_g0,
            [0x907, 0x906, 0x903, 0x904],
            [0, 4, 0, 0, 4, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        );
    }
}

#[test]
fn bvh_telemetry_zero_child_ptr_counts_as_other_not_tri() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let prog = build_single_bvh_shader(false, false, false, false);

    let bvh_base = 0x0000_0001_0000_0000u64;
    let telem_addr = 0x0000_0004_0000_0000u64;
    let mut mem = BTreeMap::new();

    // Granule 0..1 (box32):
    //   slot 0: child_ptr == 0 with [0,0,0]..[0,0,0] (passes non-empty check, hits at t=0,
    //           MUST still be returned as 0 and counted in box_hit_child_other [12], NOT tri [10]).
    //   slot 1: child_ptr == 0x0000_0008 (non-zero tag 0 tri, MUST count in box_hit_child_tri [10]).
    //   slot 2: child_ptr == 0x0000_0105 (box32 tag 5 -> box_hit_child_box [9]).
    //   slot 3: child_ptr == 0x0000_0206 (instance tag 6 -> box_hit_child_instance [11]).
    let b32_zero = write_box32(
        &mut mem,
        bvh_base,
        0,
        [0x0000_0000, 0x0000_0008, 0x0000_0105, 0x0000_0206],
        [
            f32_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
            f32_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 4.0]),
        ],
    );

    // Granule 2 (box16): same layout in FP16 bounds.
    let b16_zero = write_box16(
        &mut mem,
        bvh_base,
        2,
        [0x0000_0000, 0x0000_0008, 0x0000_0104, 0x0000_0206],
        [
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f16_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
            f16_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 4.0]),
        ],
    );

    // Granule 4..5 (box32): all-zero node (all 4 slots have child_ptr == 0, bounds [0,0,0]..[0,0,0]).
    let b32_all_zero = write_box32(
        &mut mem,
        bvh_base,
        4,
        [0, 0, 0, 0],
        [f32_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]); 4],
    );

    let tsharp = make_bvh_tsharp(bvh_base, 15, 0, true, 8);
    let ray_origin = TestRay::from_f32(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);

    for (mode_name, float_mode) in [
        ("checked", BvhFloatMode::CheckedPortable),
        ("native", BvhFloatMode::NativeFloatPreserve),
    ] {
        let base_opts = software_options(spec).with_bvh_float_mode(float_mode);
        let mod_off = emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            base_opts.clone(),
        )
        .expect("emit off");
        let mod_on = emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            base_opts.with_bvh_telemetry(BvhTelemetry::CountersAt {
                field: 1,
                lo_dword: 0,
            }),
        )
        .expect("emit on");
        validate_vulkan_spirv(&format!("bvh_zero_child_{mode_name}"), &mod_on.words);

        for (label, ptr, expected_res, expected_cnt) in [
            (
                "box32_mixed_zero",
                b32_zero,
                [0x0000_0000, 0x0000_0008, 0x0000_0105, 0x0000_0206],
                [0, 4, 0, 0, 4, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
            ),
            (
                "box16_mixed_zero",
                b16_zero,
                [0x0000_0000, 0x0000_0008, 0x0000_0104, 0x0000_0206],
                [4, 0, 0, 0, 4, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
            ),
            (
                "box32_all_zero",
                b32_all_zero,
                [0, 0, 0, 0],
                [0, 4, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0],
            ),
        ] {
            let full_label = format!("{mode_name}/{label}");
            let (res_on, cnt, _) = eval_telemetry_case(
                &mod_on.words,
                &mem,
                telem_addr,
                ptr,
                ray_origin,
                tsharp,
                false,
                false,
            );
            let (res_off, _, _) = eval_telemetry_case(
                &mod_off.words,
                &mem,
                0,
                ptr,
                ray_origin,
                tsharp,
                false,
                false,
            );
            assert_eq!(res_on, res_off, "{full_label}: telemetry must not alter outputs");
            assert_eq!(res_on, expected_res, "{full_label}: zero child_ptr must still be returned");
            assert_eq!(cnt, expected_cnt, "{full_label}: unexpected telemetry counters");
            assert_bvh_telemetry_partitions(cnt, &full_label);
        }
    }
}

mod call_limit;
mod samples;

#[test]
fn a_bvh_node_at_address_zero_is_not_loaded() {
    let spec = BvhSpec::rdna2_public_spec();
    let prog = build_single_bvh_shader(false, false, false, false);
    let module =
        emit_compute_with_options(&prog, &no_io(), 19, [1, 1, 1], 0, software_options(spec))
            .expect("emit null base");
    validate_vulkan_spirv("bvh_sw_null_base", &module.words);
    let ray = TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    // One box node ahead of the ray, `granule` granules above the base.
    let run = |base: u64, granule: u64| {
        let mut mem = BTreeMap::new();
        let ahead = f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]);
        let children = [0x101, u32::MAX, u32::MAX, u32::MAX];
        let ptr = write_box32(&mut mem, base, granule, children, [ahead; 4]);
        let tsharp = make_bvh_tsharp(base, 0xFF_FFFF, 0, true, 8);
        eval_software_module(&module.words, &mem, ptr, ray, tsharp, false, false)
    };

    // A node at the base, and a base of 0 under a pointer that leaves it, are
    // both legal.
    for (base, granule) in [(0x0000_0001_0000_1000, 0), (0, 4)] {
        let (result, loads, _) = run(base, granule);
        assert_eq!(result[0], 0x101, "base 0x{base:X}");
        assert!(!loads.is_empty());
    }

    let (result, loads, _) = run(0, 0);
    assert_eq!(Some(result), spec.invalid);
    assert!(loads.is_empty(), "loads at address 0: {loads:X?}");
}

fn eval_a16_raw_module(
    words: &[u32],
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    extent: u32,
    orig: [u32; 3],
    dir_f16: [u16; 3],
    inv_f16: [u16; 3],
    tsharp: [u32; 4],
    wide: bool,
) -> [u32; 4] {
    let out_addr = 0x0000_0003_0000_0000u64;
    let mut push = vec![out_addr as u32, (out_addr >> 32) as u32, 0, 0];
    push.extend_from_slice(&tsharp);
    push.push(ptr as u32);
    if wide {
        push.push((ptr >> 32) as u32);
    }
    push.push(extent);
    push.extend_from_slice(&orig);
    push.push(u32::from(dir_f16[0]) | (u32::from(dir_f16[1]) << 16));
    push.push(u32::from(dir_f16[2]) | (u32::from(inv_f16[0]) << 16));
    push.push(u32::from(inv_f16[1]) | (u32::from(inv_f16[2]) << 16));
    let mut env = Env::new(push, [0, 0, 0], mem.clone());
    run_spirv(words, &mut env);
    std::array::from_fn(|i| {
        env.memory
            .get(&(out_addr + 4 * i as u64))
            .copied()
            .expect("bvh store")
    })
}

fn count_aligned16_vector_loads(words: &[u32]) -> usize {
    let mut vector_types = std::collections::HashSet::new();
    let mut count = 0usize;
    let mut at = 5usize;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        let a = &words[at + 1..at + len];
        match op {
            23 if a[2] == 4 => {
                vector_types.insert(a[0]);
            }
            61 if vector_types.contains(&a[0])
                && a.len() >= 5
                && (a[3] & MEMORY_ACCESS_ALIGNED) != 0
                && a[4] == 16 =>
            {
                count += 1;
            }
            _ => {}
        }
        at += len.max(1);
    }
    count
}

fn count_glsl_ext_inst(words: &[u32], ext_op: u32) -> usize {
    let mut count = 0usize;
    let mut at = 5usize;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        let a = &words[at + 1..at + len];
        if op == 12 && a.len() >= 4 && a[3] == ext_op {
            count += 1;
        }
        at += len.max(1);
    }
    count
}

#[test]
fn software_bvh_native_matches_checked_across_special_values_and_modes() {
    let spec = BvhSpec::rdna2_public_spec();

    let emit_pair = |wide: bool, a16: bool, addr_mode: BvhAddressMode, tag: &str| {
        let prog = build_single_bvh_shader(wide, a16, false, false);
        let push_dwords = 8 + match (wide, a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let checked = emit_compute_with_options(
            &prog,
            &no_io(),
            push_dwords,
            [32, 1, 1],
            0,
            software_options(spec)
                .with_bvh_address_mode(addr_mode)
                .with_bvh_float_mode(BvhFloatMode::CheckedPortable),
        )
        .expect("emit CheckedPortable");
        let native = emit_compute_with_options(
            &prog,
            &no_io(),
            push_dwords,
            [32, 1, 1],
            0,
            software_options(spec)
                .with_bvh_address_mode(addr_mode)
                .with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
        )
        .expect("emit NativeFloatPreserve");
        validate_vulkan_spirv(&format!("bvh_fast_native_{tag}"), &native.words);
        (checked.words, native.words)
    };

    let (checked_a32, native_a32) = emit_pair(false, false, BvhAddressMode::Direct, "direct_a32");
    let (checked_a16, native_a16) = emit_pair(false, true, BvhAddressMode::Direct, "direct_a16");
    let (checked_64_a16, native_64_a16) =
        emit_pair(true, true, BvhAddressMode::Direct, "direct_64_a16");
    let (checked_hook, native_hook) =
        emit_pair(false, false, BvhAddressMode::GuestVaHook, "hook_a32");

    // Structural verification of the NativeFloatPreserve optimizations:
    // - Direct mode emits Aligned 16 128-bit vector loads (1 q0 + 6 box32 + 3 box16 + 4 tri = 14);
    //   GuestVaHook emits 0 Aligned 16 vector loads (alignment unknown across opaque hook);
    //   CheckedPortable emits 0 Aligned 16 vector loads.
    assert_eq!(count_aligned16_vector_loads(&checked_a32), 0);
    assert_eq!(count_aligned16_vector_loads(&native_a32), 14);
    assert_eq!(count_aligned16_vector_loads(&native_hook), 0);
    // - NativeFloatPreserve uses UnpackHalf2x16 (12 in box16 vec4 load; +3 at A16 call site),
    //   OpFUnordGreaterThan (187), OpShiftRightArithmetic (195) for 3-op key, and no Fma (50).
    assert_eq!(count_glsl_ext_inst(&checked_a32, 62), 0);
    assert_eq!(count_glsl_ext_inst(&checked_a16, 62), 0);
    assert_eq!(count_glsl_ext_inst(&native_a32, 62), 12);
    assert_eq!(count_glsl_ext_inst(&native_a16, 62), 15);
    assert_eq!(count_glsl_ext_inst(&native_a32, 50), 0);
    assert!(spirv_has_opcode(&native_a32, OP_F_UNORD_GREATER_THAN));
    assert!(spirv_has_opcode(&native_a32, OP_SHIFT_RIGHT_ARITHMETIC));

    let bvh_base = 0x0000_0001_0000_0000u64;
    let mut mem = BTreeMap::new();

    // --- Box32 nodes (granules 0..16) ---
    // Granules 0..1: NaNs (quiet, payload, signaling, negative NaN) + valid hit.
    let b32_nan = write_box32(
        &mut mem,
        bvh_base,
        0,
        [0x1005, 0x1015, 0x1025, 0x1035],
        [
            (
                [0x7FC0_1234, (-1.0f32).to_bits(), 1.0f32.to_bits()],
                [1.0f32.to_bits(), 1.0f32.to_bits(), 3.0f32.to_bits()],
            ),
            (
                [(-1.0f32).to_bits(), 0x7F80_0001, 1.0f32.to_bits()],
                [1.0f32.to_bits(), 1.0f32.to_bits(), 3.0f32.to_bits()],
            ),
            (
                [(-1.0f32).to_bits(), (-1.0f32).to_bits(), 1.0f32.to_bits()],
                [1.0f32.to_bits(), 1.0f32.to_bits(), 0xFFC0_5678],
            ),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
        ],
    );
    // Granules 2..3: infinities (half-space, [+Inf, -Inf] inverted, [+Inf, +Inf], [-Inf, -Inf]).
    let b32_inf = write_box32(
        &mut mem,
        bvh_base,
        2,
        [0x2005, 0x2015, 0x2025, 0x2035],
        [
            f32_aabb([f32::NEG_INFINITY, -1.0, 2.0], [f32::INFINITY, 1.0, 4.0]),
            f32_aabb([f32::INFINITY, -1.0, 2.0], [f32::NEG_INFINITY, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, f32::INFINITY], [1.0, 1.0, f32::INFINITY]),
            f32_aabb(
                [-1.0, -1.0, f32::NEG_INFINITY],
                [1.0, 1.0, f32::NEG_INFINITY],
            ),
        ],
    );
    // Granules 4..5: signed zeros, zero-thickness planes/point, non-inverted subnormals.
    let b32_zero_sub = write_box32(
        &mut mem,
        bvh_base,
        4,
        [0x3005, 0x3015, 0x3025, 0x3035],
        [
            // [+0.0, -0.0] on X and Y, plane at z = 2.0 (NOT inverted!)
            (
                [0x0000_0000, 0x0000_0000, 2.0f32.to_bits()],
                [0x8000_0000, 0x8000_0000, 2.0f32.to_bits()],
            ),
            // [-0.0, +0.0] on all 3 axes (point at origin)
            (
                [0x8000_0000, 0x8000_0000, 0x8000_0000],
                [0x0000_0000, 0x0000_0000, 0x0000_0000],
            ),
            // Non-inverted f32 subnormal bounds [-sub, +2*sub] straddling 0
            (
                [0x8000_0001, 0x8000_0001, 1.0f32.to_bits()],
                [0x0000_0002, 0x0000_0002, 3.0f32.to_bits()],
            ),
            // Inverted on Y only
            f32_aabb([-1.0, 2.0, 1.0], [1.0, -2.0, 3.0]),
        ],
    );
    // Granules 6..7: empty children interleaved with tied hits.
    let b32_ties = write_box32(
        &mut mem,
        bvh_base,
        6,
        [0x4005, 0x4015, 0x4025, 0x4035],
        [
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 13.0]),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 20.0], [1.0, 1.0, 21.0]),
        ],
    );
    let b32_tie_miss = write_box32(
        &mut mem,
        bvh_base,
        8,
        [0x4105, u32::MAX, 0x4125, 0x4135],
        [
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0]),
            f32_aabb([-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]),
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
        ],
    );
    let b32_pairs = write_box32(
        &mut mem,
        bvh_base,
        10,
        [0x4205, 0x4215, 0x4225, 0x4235],
        [
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 6.0]),
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
        ],
    );

    // --- Box16 nodes (granules 12..16) ---
    // Granule 12: f16 NaN payloads (quiet 0x7E01, signaling 0x7C01, neg 0xFEAB) + valid hit.
    let b16_nan = write_box16(
        &mut mem,
        bvh_base,
        12,
        [0x5004, 0x5014, 0x5024, 0x5034],
        [
            ([0x7E01, 0xBC00, 0x3C00], [0x3C00, 0x3C00, 0x4200]),
            ([0xBC00, 0x7C01, 0x3C00], [0x3C00, 0x3C00, 0x4200]),
            ([0xBC00, 0xBC00, 0x3C00], [0x3C00, 0x3C00, 0xFEAB]),
            f16_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
        ],
    );
    // Granule 13: f16 subnormals (+2^-24, -2^-24, max subnormal 0x03FF), [+0,-0], inverted.
    let b16_sub_zero = write_box16(
        &mut mem,
        bvh_base,
        13,
        [0x5104, 0x5114, 0x5124, 0x5134],
        [
            // min.x = +2^-24 (0x0001), min.y = -2^-24 (0x8001) -> ray at x=0 misses!
            (
                [0x0001, 0x8001, f32_to_f16(1.0)],
                [0x03FF, 0x03FF, f32_to_f16(3.0)],
            ),
            // min = [-2^-24, -2^-24, 2.0], max = [+2^-24, +2^-24, 4.0] -> ray at (0,0) hits!
            (
                [0x8001, 0x8001, f32_to_f16(2.0)],
                [0x0001, 0x0001, f32_to_f16(4.0)],
            ),
            // [+0.0, -0.0] zero-thickness plane at z = 3.0
            (
                [0x0000, 0x0000, f32_to_f16(3.0)],
                [0x8000, 0x8000, f32_to_f16(3.0)],
            ),
            // inverted [+Inf, -Inf] in f16
            ([0x7C00, 0xBC00, 0x3C00], [0xFC00, 0x3C00, 0x4200]),
        ],
    );
    // Granule 14: box16 infinities & empty child & tie-breaking.
    let b16_inf_tie = write_box16(
        &mut mem,
        bvh_base,
        14,
        [0x5204, u32::MAX, 0x5224, 0x5234],
        [
            (
                [0xFC00, 0xBC00, f32_to_f16(4.0)],
                [0x7C00, 0x3C00, f32_to_f16(6.0)],
            ),
            f16_aabb([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]),
            f16_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
        ],
    );

    // --- Triangle nodes (granules 16..24) ---
    // Granule 16: normal O(1) 4-triangle node (tags 0..=3) with varied I_SRC/J_SRC (including 3).
    let tri_norm = write_tri_node(
        &mut mem,
        bvh_base,
        16,
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
            [-2.0, 2.0, 2.0],
        ],
        0x0F_06_04_09,
    );
    // Granule 17: X-dominant and Y-dominant triangles (tests all 6 dominant-axis permutations).
    let tri_yz = write_tri_node(
        &mut mem,
        bvh_base,
        17,
        [
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 0.0],
            [0.0, 2.0, 2.0],
        ],
        0x09_09_09_09,
    );
    // Granule 18: triangle with -0.0 / NaN / Inf vertices on different tags.
    let tri_special = write_tri_node_bits(
        &mut mem,
        bvh_base,
        18,
        [
            [0x8000_0000, 0x8000_0000, 1.0f32.to_bits()],
            [2.0f32.to_bits(), 0x8000_0000, 1.0f32.to_bits()],
            [0x8000_0000, 2.0f32.to_bits(), 1.0f32.to_bits()],
            [0x7FC0_1234, 2.0f32.to_bits(), 1.0f32.to_bits()], // NaN on tag 1/2
            [0x7F80_0000, 2.0f32.to_bits(), 1.0f32.to_bits()], // +Inf on tag 2/3
        ],
        0x09_09_09_09,
    );
    // Granules 19..23: tiny triangles around and far below the 2^-30 (exp_m = 97) rescale boundary.
    // With orig = 0.25*s and v1/v2 at 2.0*s, max sheared |xy| = 1.75*s:
    // - s31 -> exp_m = 96 (exact upper boundary taking the rescale branch)
    // - s30 -> exp_m = 97 (exact lower boundary skipping the rescale branch)
    let s31 = f32::from_bits((127 - 31) << 23);
    let inv31 = f32::from_bits((127 + 31) << 23);
    let s30 = f32::from_bits((127 - 30) << 23);
    let inv30 = f32::from_bits((127 + 30) << 23);
    let s64 = f32::from_bits((127 - 64) << 23);
    let inv64 = f32::from_bits((127 + 64) << 23);
    let s113 = f32::from_bits((127 - 113) << 23);
    let inv113 = f32::from_bits((127 + 113) << 23);
    let s120 = f32::from_bits((127 - 120) << 23);
    let inv120 = f32::from_bits((127 + 120) << 23);
    let tri_s31 = write_tri_node(
        &mut mem,
        bvh_base,
        19,
        [
            [0.0, 0.0, s31],
            [2.0 * s31, 0.0, s31],
            [0.0, 2.0 * s31, s31],
            [2.0 * s31, 2.0 * s31, s31],
            [0.0; 3],
        ],
        0x09_09_09_09,
    );
    let tri_s30 = write_tri_node(
        &mut mem,
        bvh_base,
        20,
        [
            [0.0, 0.0, s30],
            [2.0 * s30, 0.0, s30],
            [0.0, 2.0 * s30, s30],
            [0.0; 3],
            [0.0; 3],
        ],
        0x09_09_09_09,
    );
    let tri_s64 = write_tri_node(
        &mut mem,
        bvh_base,
        21,
        [
            [0.0, 0.0, s64],
            [2.0 * s64, 0.0, s64],
            [0.0, 2.0 * s64, s64],
            [0.0; 3],
            [0.0; 3],
        ],
        0x09_09_09_09,
    );
    let tri_s113 = write_tri_node(
        &mut mem,
        bvh_base,
        22,
        [
            [0.0, 0.0, s113],
            [2.0 * s113, 0.0, s113],
            [0.0, 2.0 * s113, s113],
            [3.0 * s113, 3.0 * s113, s113],
            [0.0; 3],
        ],
        0x09_09_09_09,
    );
    let tri_s120 = write_tri_node(
        &mut mem,
        bvh_base,
        23,
        [
            [0.0, 0.0, s120],
            [2.0 * s120, 0.0, s120],
            [0.0, 2.0 * s120, s120],
            [0.0; 3],
            [0.0; 3],
        ],
        0x09_09_09_09,
    );

    let t_sort_g0 = make_bvh_tsharp_mode(bvh_base, 63, 0, true, false, 8);
    let t_unsort_g0 = make_bvh_tsharp_mode(bvh_base, 63, 0, false, false, 8);
    let t_sort_g255 = make_bvh_tsharp_mode(bvh_base, 63, 255, true, false, 8);
    let t_m0 = make_bvh_tsharp_mode(bvh_base, 63, 0, true, false, 8);
    let t_m1 = make_bvh_tsharp_mode(bvh_base, 63, 0, true, true, 8);

    // 1. Box32 & Box16 matrix across special rays, sort on/off, grow 0/255,
    //    and both Direct (128-bit vec4) and GuestVaHook (scalar fallback).
    let box_rays = [
        (
            "z_pos",
            TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "z_neg_origin",
            TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ),
        (
            "z_neg_far",
            TestRay::from_f32(100.0, [0.0, 0.0, 25.0], [0.0, 0.0, -1.0]),
        ),
        (
            "par_on_lo_face",
            TestRay::from_f32_with_inv(
                100.0,
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::NEG_INFINITY, 1.0],
            ),
        ),
        (
            "par_on_hi_face",
            TestRay::from_f32_with_inv(
                100.0,
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::INFINITY, 1.0],
            ),
        ),
        (
            "par_all_axes_zero_inv_inf",
            TestRay::from_f32_with_inv(
                10.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY],
            ),
        ),
        (
            "ext_pos_inf",
            TestRay::from_f32(f32::INFINITY, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "ext_neg_inf",
            TestRay::from_f32(f32::NEG_INFINITY, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "ext_pos_zero",
            TestRay::from_f32(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "ext_neg_zero",
            TestRay::from_f32(-0.0, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ),
        (
            "ext_subnorm",
            TestRay::from_f32(f32::from_bits(1), [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "ext_nan_payload",
            TestRay {
                extent: 0x7FC0_ABCD,
                orig: [0; 3],
                dir: [0, 0, 1.0f32.to_bits()],
                inv: [
                    f32::INFINITY.to_bits(),
                    f32::INFINITY.to_bits(),
                    1.0f32.to_bits(),
                ],
            },
        ),
        (
            "orig_inf",
            TestRay::from_f32(100.0, [f32::NEG_INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "inv_snan",
            TestRay {
                extent: 100.0f32.to_bits(),
                orig: [0; 3],
                dir: [0, 0, 1.0f32.to_bits()],
                inv: [0x7F80_0001, f32::INFINITY.to_bits(), 1.0f32.to_bits()],
            },
        ),
        (
            "inv_zero_with_inf_bounds",
            TestRay::from_f32_with_inv(
                100.0,
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, f32::INFINITY, 1.0],
            ),
        ),
    ];

    for (node_name, ptr) in [
        ("b32_nan", b32_nan),
        ("b32_inf", b32_inf),
        ("b32_zero_sub", b32_zero_sub),
        ("b32_ties", b32_ties),
        ("b32_tie_miss", b32_tie_miss),
        ("b32_pairs", b32_pairs),
        ("b16_nan", b16_nan),
        ("b16_sub_zero", b16_sub_zero),
        ("b16_inf_tie", b16_inf_tie),
    ] {
        for (ts_name, tsharp) in [
            ("sort_g0", t_sort_g0),
            ("unsort_g0", t_unsort_g0),
            ("sort_g255", t_sort_g255),
        ] {
            for &(ray_name, ray) in &box_rays {
                let (got_c, _, _) =
                    eval_software_module(&checked_a32, &mem, ptr, ray, tsharp, false, false);
                let (got_n, _, _) =
                    eval_software_module(&native_a32, &mem, ptr, ray, tsharp, false, false);
                let want_n = ref_box_intersect_native(spec, &mem, ptr, ray, tsharp);
                assert_eq!(
                    got_n, got_c,
                    "box direct {node_name}/{ts_name}/{ray_name}: NativeFloatPreserve != CheckedPortable"
                );
                assert_eq!(
                    got_n, want_n,
                    "box direct {node_name}/{ts_name}/{ray_name}: NativeFloatPreserve != oracle"
                );
            }
        }
        // Also verify GuestVaHook (scalar load fallback) agrees with Direct.
        let (got_hc, _, _) = eval_software_module(
            &checked_hook,
            &mem,
            ptr,
            box_rays[0].1,
            t_sort_g0,
            false,
            false,
        );
        let (got_hn, _, _) = eval_software_module(
            &native_hook,
            &mem,
            ptr,
            box_rays[0].1,
            t_sort_g0,
            false,
            false,
        );
        assert_eq!(got_hn, got_hc, "box hook {node_name}: mismatch");
    }

    // The one intended difference: an axis with two denormal bounds in the wrong order. The
    // interpreter keeps denormals, so the native mode rejects the child; the checked mode reads
    // both bounds as zero. Child 1 has the same bounds in order and is hit in both modes.
    {
        let mut denorm_mem = BTreeMap::new();
        let flat = |lo: u32, hi: u32| {
            (
                [lo, (-1.0f32).to_bits(), 1.0f32.to_bits()],
                [hi, 1.0f32.to_bits(), 3.0f32.to_bits()],
            )
        };
        let far = f32_aabb([5.0, 5.0, 5.0], [6.0, 6.0, 6.0]);
        let ptr = write_box32(
            &mut denorm_mem,
            bvh_base,
            0,
            [0xB005, 0xB015, 0xB025, 0xB035],
            [flat(2, 1), flat(1, 2), far, far],
        );
        let ray = TestRay::from_f32(100.0, [-2.0, 0.0, 0.0], [1.0, 0.0, 1.0]);
        let run = |words: &[u32]| {
            eval_software_module(words, &denorm_mem, ptr, ray, t_unsort_g0, false, false).0
        };
        let want = ref_box_intersect_native(spec, &denorm_mem, ptr, ray, t_unsort_g0);
        let miss = want[2];
        assert_eq!(want, [0xB005, 0xB015, miss, miss]);
        assert_eq!(run(&checked_a32), want);
        assert_eq!(run(&native_a32), [miss, 0xB015, miss, miss]);
        assert_eq!(run(&native_hook), [miss, 0xB015, miss, miss]);
    }

    // 2. Exhaustive 24-permutation sort verification (sort on and off).
    let dists = [1.0f32, 3.0, 5.0, 7.0];
    let child_ids = [0x8005u32, 0x8015, 0x8025, 0x8035];
    let perms: [[usize; 4]; 24] = [
        [0, 1, 2, 3],
        [0, 1, 3, 2],
        [0, 2, 1, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
        [0, 3, 2, 1],
        [1, 0, 2, 3],
        [1, 0, 3, 2],
        [1, 2, 0, 3],
        [1, 2, 3, 0],
        [1, 3, 0, 2],
        [1, 3, 2, 0],
        [2, 0, 1, 3],
        [2, 0, 3, 1],
        [2, 1, 0, 3],
        [2, 1, 3, 0],
        [2, 3, 0, 1],
        [2, 3, 1, 0],
        [3, 0, 1, 2],
        [3, 0, 2, 1],
        [3, 1, 0, 2],
        [3, 1, 2, 0],
        [3, 2, 0, 1],
        [3, 2, 1, 0],
    ];
    let z_ray = TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    for perm in perms {
        let mut pmem = BTreeMap::new();
        let children = perm.map(|i| child_ids[i]);
        let boxes = perm.map(|i| f32_aabb([-1.0, -1.0, dists[i]], [1.0, 1.0, dists[i] + 1.0]));
        let pptr = write_box32(&mut pmem, bvh_base, 0, children, boxes);
        for tsharp in [t_sort_g0, t_unsort_g0] {
            let (gc, _, _) =
                eval_software_module(&checked_a32, &pmem, pptr, z_ray, tsharp, false, false);
            let (gn, _, _) =
                eval_software_module(&native_a32, &pmem, pptr, z_ray, tsharp, false, false);
            assert_eq!(gn, gc, "perm {perm:?} sort={}", (tsharp[1] >> 31) != 0);
        }
    }

    // 3. Triangle matrix: modes 0 & 1, tags 0..=3, all 6 dominant-axis orientations + ties,
    //    front/back face, T1/T2/T3 special values, and tiny triangles across the 2^-30 branch.
    let tri_cases: Vec<(&str, u64, TestRay)> = vec![
        (
            "norm_tag0_front_z",
            tri_norm[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_tag0_back_z",
            tri_norm[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 4.0], [0.0, 0.0, -1.0]),
        ),
        (
            "norm_tag1_hit",
            tri_norm[1],
            TestRay::from_f32(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_tag2_hit",
            tri_norm[2],
            TestRay::from_f32(10.0, [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_tag3_hit",
            tri_norm[3],
            TestRay::from_f32(10.0, [-0.5, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_dir_tie_xy",
            tri_norm[0],
            TestRay::from_f32(10.0, [0.0, 0.0, 1.5], [1.0, 1.0, 1.0]),
        ),
        (
            "norm_dir_tie_neg",
            tri_norm[0],
            TestRay::from_f32(10.0, [1.0, 1.0, 2.5], [-1.0, -1.0, -1.0]),
        ),
        (
            "yz_x_dom_pos",
            tri_yz[0],
            TestRay::from_f32(10.0, [0.0, 0.5, 0.5], [1.0, 0.0, 0.0]),
        ),
        (
            "yz_x_dom_neg",
            tri_yz[0],
            TestRay::from_f32(10.0, [4.0, 0.5, 0.5], [-1.0, 0.0, 0.0]),
        ),
        (
            "yz_y_dom_pos",
            tri_yz[1],
            TestRay::from_f32(10.0, [1.0, 0.0, 0.5], [0.0, 1.0, 0.0]),
        ),
        (
            "yz_y_dom_neg",
            tri_yz[1],
            TestRay::from_f32(10.0, [1.0, 4.0, 0.5], [0.0, -1.0, 0.0]),
        ),
        (
            "norm_ext_inf",
            tri_norm[0],
            TestRay::from_f32(f32::INFINITY, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_ext_neg",
            tri_norm[0],
            TestRay::from_f32(-1.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_ext_neg_zero",
            tri_norm[0],
            TestRay::from_f32(-0.0, [0.5, 0.5, 2.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_t1_nan_ext",
            tri_norm[0],
            TestRay::from_f32(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "norm_t2_inf_dir",
            tri_norm[0],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, f32::INFINITY]),
        ),
        (
            "norm_t2_zero_dir",
            tri_norm[0],
            TestRay::from_f32_with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ),
        (
            "norm_t2_zero_inv",
            tri_norm[0],
            TestRay::from_f32_with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]),
        ),
        (
            "norm_t2_subnorm_dir",
            tri_norm[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5, 0.5, 0.0],
                [f32::from_bits(1), f32::from_bits(2), 0.0],
                [1.0, 1.0, 1.0],
            ),
        ),
        (
            "norm_nondom_nan_inv",
            tri_norm[0],
            TestRay {
                extent: 10.0f32.to_bits(),
                orig: [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
                dir: [0, 0, 1.0f32.to_bits()],
                inv: [0x7FC0_1234, 0x7F80_0001, 1.0f32.to_bits()],
            },
        ),
        (
            "special_neg_zero_verts",
            tri_special[0],
            TestRay::from_f32(10.0, [-0.0, -0.0, -0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "special_nan_vert",
            tri_special[1],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "special_inf_vert",
            tri_special[3],
            TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            "tiny_s31_hit",
            tri_s31[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.25 * s31, 0.25 * s31, 0.0],
                [0.0, 0.0, s31],
                [f32::INFINITY, f32::INFINITY, inv31],
            ),
        ),
        (
            "tiny_s31_back",
            tri_s31[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.25 * s31, 0.25 * s31, 2.0 * s31],
                [0.0, 0.0, -s31],
                [f32::INFINITY, f32::INFINITY, -inv31],
            ),
        ),
        (
            "tiny_s31_miss",
            tri_s31[0],
            TestRay::from_f32_with_inv(
                10.0,
                [3.0 * s31, 3.0 * s31, 0.0],
                [0.0, 0.0, s31],
                [f32::INFINITY, f32::INFINITY, inv31],
            ),
        ),
        (
            "tiny_s30_threshold_hit",
            tri_s30[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.25 * s30, 0.25 * s30, 0.0],
                [0.0, 0.0, s30],
                [f32::INFINITY, f32::INFINITY, inv30],
            ),
        ),
        (
            "tiny_s64_hit",
            tri_s64[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5 * s64, 0.5 * s64, 0.0],
                [0.0, 0.0, s64],
                [f32::INFINITY, f32::INFINITY, inv64],
            ),
        ),
        (
            "tiny_s113_hit",
            tri_s113[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5 * s113, 0.5 * s113, 0.0],
                [0.0, 0.0, s113],
                [f32::INFINITY, f32::INFINITY, inv113],
            ),
        ),
        (
            "tiny_s113_edge",
            tri_s113[1],
            TestRay::from_f32_with_inv(
                10.0,
                [1.0 * s113, 1.0 * s113, 0.0],
                [0.0, 0.0, s113],
                [f32::INFINITY, f32::INFINITY, inv113],
            ),
        ),
        (
            "tiny_s120_hit",
            tri_s120[0],
            TestRay::from_f32_with_inv(
                10.0,
                [0.5 * s120, 0.5 * s120, 0.0],
                [0.0, 0.0, s120],
                [f32::INFINITY, f32::INFINITY, inv120],
            ),
        ),
    ];
    for (name, ptr, ray) in tri_cases {
        for (mode_name, tsharp) in [("m0", t_m0), ("m1", t_m1)] {
            let (gc, _, _) =
                eval_software_module(&checked_a32, &mem, ptr, ray, tsharp, false, false);
            let (gn, _, _) =
                eval_software_module(&native_a32, &mem, ptr, ray, tsharp, false, false);
            let wn = ref_tri_intersect_native(spec, &mem, ptr, ray, tsharp);
            assert_eq!(
                gn, gc,
                "tri direct {name}/{mode_name}: NativeFloatPreserve != CheckedPortable"
            );
            assert_eq!(
                gn, wn,
                "tri direct {name}/{mode_name}: NativeFloatPreserve != oracle"
            );
        }
        let (ghc, _, _) = eval_software_module(&checked_hook, &mem, ptr, ray, t_m1, false, false);
        let (ghn, _, _) = eval_software_module(&native_hook, &mem, ptr, ray, t_m1, false, false);
        assert_eq!(ghn, ghc, "tri hook {name}/m1: mismatch");
    }

    // 4. Raw A16 half-float inputs (f16 subnormals, signed zeros, +/-Inf, quiet/signaling NaN payloads)
    //    on both 32-bit and 64-bit BVH forms across box16, box32, and triangle (both modes).
    let a16_cases: Vec<(&str, u64, [u32; 4], u32, [u32; 3], [u16; 3], [u16; 3])> = vec![
        (
            "a16_b32_normal",
            b32_ties,
            t_sort_g0,
            100.0f32.to_bits(),
            [0; 3],
            [0x0000, 0x0000, 0x3C00],
            [0x7C00, 0x7C00, 0x3C00],
        ),
        (
            "a16_b16_subnorm_inv",
            b16_sub_zero,
            t_sort_g0,
            100.0f32.to_bits(),
            [0; 3],
            [0x0001, 0x8001, 0x3C00],
            [0x03FF, 0x83FF, 0x3C00],
        ),
        (
            "a16_b16_nan_payload_inv",
            b16_sub_zero,
            t_sort_g0,
            100.0f32.to_bits(),
            [0; 3],
            [0x0000, 0x0000, 0x3C00],
            [0x7E01, 0x7C01, 0x3C00],
        ),
        (
            "a16_tri_subnorm_dir",
            tri_norm[0],
            t_m0,
            100.0f32.to_bits(),
            [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
            [0x0001, 0x8001, 0x3C00],
            [0x7C00, 0xFC00, 0x3C00],
        ),
        (
            "a16_tri_nan_payload_dir_m0",
            tri_norm[0],
            t_m0,
            100.0f32.to_bits(),
            [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
            [0x7E01, 0x0000, 0x3C00],
            [0x7C00, 0x7C00, 0x3C00],
        ),
        (
            "a16_tri_nan_payload_dir_m1",
            tri_norm[0],
            t_m1,
            100.0f32.to_bits(),
            [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
            [0xFEAB, 0x0000, 0x3C00],
            [0x7C00, 0x7C00, 0x3C00],
        ),
        (
            "a16_tri_nondom_snan_inv_m1",
            tri_norm[0],
            t_m1,
            100.0f32.to_bits(),
            [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
            [0x0000, 0x0000, 0x3C00],
            [0x7C01, 0xFEAB, 0x3C00],
        ),
        (
            "a16_tri_neg_zero",
            tri_norm[0],
            t_m0,
            100.0f32.to_bits(),
            [0.5f32.to_bits(), 0.5f32.to_bits(), 0],
            [0x8000, 0x8000, 0x3C00],
            [0xFC00, 0xFC00, 0x3C00],
        ),
    ];
    for (name, ptr, tsharp, ext, orig, d16, i16) in a16_cases {
        let gc32 = eval_a16_raw_module(&checked_a16, &mem, ptr, ext, orig, d16, i16, tsharp, false);
        let gn32 = eval_a16_raw_module(&native_a16, &mem, ptr, ext, orig, d16, i16, tsharp, false);
        assert_eq!(
            gn32, gc32,
            "bvh32 {name}: NativeFloatPreserve != CheckedPortable"
        );

        let gc64 = eval_a16_raw_module(
            &checked_64_a16,
            &mem,
            ptr,
            ext,
            orig,
            d16,
            i16,
            tsharp,
            true,
        );
        let gn64 =
            eval_a16_raw_module(&native_64_a16, &mem, ptr, ext, orig, d16, i16, tsharp, true);
        assert_eq!(
            gn64, gc64,
            "bvh64 {name}: NativeFloatPreserve != CheckedPortable"
        );
        assert_eq!(gn64, gn32, "bvh64 vs bvh32 {name}");
    }
}

#[test]
fn software_bvh_a16_nan_payload_stays_canonical_when_ray_sampling() {
    use crate::spirv::bvh_samples as layout;

    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let prog = build_single_bvh_shader(false, true, false, false);
    let telem_addr = 0x0000_0004_0000_0000u64;
    let sample_offset = 64u32;
    let region = telem_addr + u64::from(sample_offset);
    let sampling = BvhTelemetry::CountersAndRaySamplesAt {
        field: 1,
        lo_dword: 0,
        sample_offset,
        shader_tag: 0x1234_5678,
    };

    let emit = |mode: BvhFloatMode| {
        emit_compute_root_with(
            &prog,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            software_options(spec)
                .with_bvh_float_mode(mode)
                .with_bvh_telemetry(sampling),
        )
        .expect("emit a16 sampling")
    };
    let checked = emit(BvhFloatMode::CheckedPortable);
    let native = emit(BvhFloatMode::NativeFloatPreserve);
    validate_vulkan_spirv("bvh_fast_native_a16_samples", &native.words);

    // With ray sample recording enabled, A16 call site keeps half_to_f32 (so
    // only box16's 12 internal UnpackHalf2x16 calls appear, not +3 at caller).
    assert_eq!(count_glsl_ext_inst(&native.words, 62), 12);

    let bvh_base = 0x0000_0001_0000_0000u64;
    let mut base_mem = BTreeMap::new();
    let tri = write_tri_node(
        &mut base_mem,
        bvh_base,
        0,
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [0.0; 3],
            [0.0; 3],
        ],
        0x09,
    )[0];
    let tsharp = make_bvh_tsharp(bvh_base, 7, 0, true, 8);
    let header = layout::header(3, 1, 0).expect("header");
    for (i, word) in header.into_iter().enumerate() {
        base_mem.insert(region + 4 * i as u64, word);
    }

    let run_sample = |words: &[u32]| {
        let out_addr = 0x0000_0003_0000_0000u64;
        let mut push = vec![out_addr as u32, (out_addr >> 32) as u32, 0, 0];
        push.extend_from_slice(&tsharp);
        push.push(tri as u32);
        push.push(10.0f32.to_bits());
        push.extend_from_slice(&[0.5f32.to_bits(), 0.5f32.to_bits(), 0]);
        // Non-canonical f16 NaN payloads: quiet 0x7E01, signaling 0x7C01, neg 0xFEAB.
        let d16 = [0x7E01u16, 0x0000, 0x3C00];
        let i16 = [0x7C01u16, 0xFEAB, 0x3C00];
        push.push(u32::from(d16[0]) | (u32::from(d16[1]) << 16));
        push.push(u32::from(d16[2]) | (u32::from(i16[0]) << 16));
        push.push(u32::from(i16[1]) | (u32::from(i16[2]) << 16));
        push.resize(19, 0);
        push.extend([telem_addr as u32, (telem_addr >> 32) as u32]);
        let mut env = Env::new(push, [0, 0, 0], base_mem.clone());
        run_spirv(words, &mut env);
        let out: [u32; 4] = std::array::from_fn(|i| env.memory[&(out_addr + 4 * i as u64)]);
        let rec_off = layout::record_offset(0, 0).expect("record 0");
        let record: [u32; layout::RECORD_DWORDS] = std::array::from_fn(|k| {
            env.memory
                .get(&(region + u64::from(rec_off) + 4 * k as u64))
                .copied()
                .unwrap_or(0)
        });
        (out, record)
    };

    let (out_c, rec_c) = run_sample(&checked.words);
    let (out_n, rec_n) = run_sample(&native.words);
    assert_eq!(out_n, out_c);
    assert_eq!(
        rec_n, rec_c,
        "A16 NaN payload must stay canonical in recorded ray samples"
    );
    assert_eq!(rec_n[layout::word::DIRECTION], 0x7FC0_0000);
    assert_eq!(rec_n[layout::word::INVERSE_DIRECTION], 0x7FC0_0000);
    assert_eq!(rec_n[layout::word::INVERSE_DIRECTION + 1], 0xFFC0_0000);
}
