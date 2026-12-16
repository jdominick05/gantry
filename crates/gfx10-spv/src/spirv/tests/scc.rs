//! SCC after scalar arithmetic: the flag each scalar ALU opcode leaves, read
//! back bit for bit.
//!
//! Self-contained on purpose: the programs are hand-encoded word arrays, the
//! only crate API used is `ir::build`, `spirv::emit_compute` and `io::Io`, and
//! the emitted module is executed by the small SPIR-V interpreter below (one
//! invocation, physical stores recorded by address), so the file checks the
//! stored dwords rather than the shape of the lowering.
//!
//! The rules are the GFX10 ISA's, one per opcode:
//! - `s_add_u32`/`s_addc_u32`: unsigned carry out, `S0 + S1 (+ SCC) >= 2^32`;
//! - `s_sub_u32`/`s_subb_u32`: unsigned borrow, `S1 (+ SCC) > S0`;
//! - `s_add_i32`/`s_sub_i32`: signed overflow;
//! - `s_and/or/xor/not_b32`: the result is nonzero.

use crate::ShaderError;
use crate::io::Io;
use crate::spirv::{SpirvModule, emit_compute};
use std::collections::HashMap;

// SOP2 opcodes (`0b10 | op[29:23] | sdst[22:16] | ssrc1[15:8] | ssrc0[7:0]`).
const S_ADD_U32: u32 = 0x00;
const S_SUB_U32: u32 = 0x01;
const S_ADD_I32: u32 = 0x02;
const S_SUB_I32: u32 = 0x03;
const S_ADDC_U32: u32 = 0x04;
const S_SUBB_U32: u32 = 0x05;
const S_MIN_I32: u32 = 0x06;
const S_MAX_U32: u32 = 0x09;
const S_AND_B32: u32 = 0x0E;
const S_OR_B32: u32 = 0x10;
const S_XOR_B32: u32 = 0x12;
const S_LSHL_B32: u32 = 0x1E;
const S_BFE_U32: u32 = 0x27;
// SOP1 opcode (`0xBE80_0000 | sdst[22:16] | op[15:8] | ssrc0[7:0]`).
const S_NOT_B32: u32 = 0x07;

/// The push block's address dwords: s0 = 0x1000, s1 = 0x1, so the stores
/// land at 0x1_0000_1000 and the high dword takes part in the address.
const BASE: u64 = 0x0000_0001_0000_1000;

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

/// `global_store_dword v1, v0, s[0:1] offset:N` (v1 is 0).
const fn store(offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, 0x0000_0001]
}

fn build(words: &[u32]) -> crate::ir::Program {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ir::build(&code, false, 256).expect("decode")
}

fn no_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn emit(name: &str, words: &[u32], push_dwords: u32) -> SpirvModule {
    let module = emit_compute(&build(words), &no_io(), push_dwords, [1, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: emit: {error:?}"));
    dump(name, &module.words);
    module
}

/// Dump an accepted module for the local validator when `GANTRY_SPV_DIR`
/// is set, and run `spirv-val --target-env vulkan1.3` on it when the Vulkan
/// SDK is installed. CI has neither, so both are optional.
fn dump(name: &str, words: &[u32]) {
    // One dump name per emitted module in this process: writing the same
    // name with different words races the parallel test runner, so fail at
    // once and name the collision. Rewriting the same words under the same
    // name is the same module, already dumped and validated, and is skipped.
    enum Seen {
        Fresh,
        Same,
        Different,
    }
    let seen = {
        static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>> =
            std::sync::Mutex::new(std::collections::BTreeMap::new());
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
            "SPIR-V dump name `scc_{name}.spv` written twice with different modules in one process; \
             make the dump name unique per emitted module"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("scc_{name}.spv"));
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

// ---------------------------------------------------------------------------
// A small SPIR-V interpreter: one invocation, integers, booleans, composites,
// push constants, function-local variables and physical stores.

#[derive(Clone, Debug, PartialEq)]
enum Val {
    /// Integer (or float) bits, masked to the width.
    Int(u64, u32),
    Bool(bool),
    Comp(Vec<Val>),
    Ptr(Ptr),
}

#[derive(Clone, Debug, PartialEq)]
enum Ptr {
    Var(u32, Vec<u32>),
    Phys(u64),
}

#[derive(Clone, Debug)]
enum Type {
    Void,
    Bool,
    Int(u32),
    Vector(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32),
    Other,
}

fn mask(bits: u64, width: u32) -> u64 {
    if width >= 64 {
        bits
    } else {
        bits & ((1u64 << width) - 1)
    }
}

fn signed(bits: u64, width: u32) -> i64 {
    let shift = 64 - width;
    ((bits << shift) as i64) >> shift
}

struct Machine {
    insts: Vec<(u32, Vec<u32>)>,
    types: HashMap<u32, Type>,
    globals: HashMap<u32, Val>,
    vars: HashMap<u32, Val>,
    functions: HashMap<u32, usize>,
    entry: u32,
    memory: HashMap<u64, u32>,
    steps: usize,
}

impl Machine {
    fn new(words: &[u32], push: &[u32]) -> Self {
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic");
        let mut insts = Vec::new();
        let mut index = 5;
        while index < words.len() {
            let count = (words[index] >> 16) as usize;
            assert!(count >= 1, "zero-length instruction");
            insts.push((
                words[index] & 0xFFFF,
                words[index + 1..index + count].to_vec(),
            ));
            index += count;
        }
        let mut machine = Machine {
            insts,
            types: HashMap::new(),
            globals: HashMap::new(),
            vars: HashMap::new(),
            functions: HashMap::new(),
            entry: 0,
            memory: HashMap::new(),
            steps: 0,
        };
        let mut i = 0;
        while i < machine.insts.len() {
            let (op, a) = machine.insts[i].clone();
            match op {
                15 => machine.entry = a[1],
                19 => _ = machine.types.insert(a[0], Type::Void),
                20 => _ = machine.types.insert(a[0], Type::Bool),
                21 | 22 => _ = machine.types.insert(a[0], Type::Int(a[1])),
                23 => _ = machine.types.insert(a[0], Type::Vector(a[1], a[2])),
                28 => {
                    let Val::Int(length, _) = machine.globals[&a[2]] else {
                        panic!("array length");
                    };
                    machine.types.insert(a[0], Type::Array(a[1], length as u32));
                }
                30 => _ = machine.types.insert(a[0], Type::Struct(a[1..].to_vec())),
                32 => _ = machine.types.insert(a[0], Type::Pointer(a[2])),
                24..=27 | 29 | 33 | 39 => _ = machine.types.insert(a[0], Type::Other),
                41 => _ = machine.globals.insert(a[1], Val::Bool(true)),
                42 => _ = machine.globals.insert(a[1], Val::Bool(false)),
                43 => {
                    let Type::Int(width) = machine.types[&a[0]] else {
                        panic!("constant type");
                    };
                    let mut bits = u64::from(a[2]);
                    if width == 64 {
                        bits |= u64::from(a[3]) << 32;
                    }
                    machine.globals.insert(a[1], Val::Int(bits, width));
                }
                44 => {
                    let parts = a[2..]
                        .iter()
                        .map(|id| machine.globals[id].clone())
                        .collect();
                    machine.globals.insert(a[1], Val::Comp(parts));
                }
                1 | 46 => {
                    let value = machine.default(a[0]);
                    machine.globals.insert(a[1], value);
                }
                59 => {
                    let Type::Pointer(pointee) = machine.types[&a[0]] else {
                        panic!("variable type");
                    };
                    // Storage class 9 is PushConstant; every other global
                    // starts at zero (the one invocation is lane 0).
                    let value = if a[2] == 9 {
                        let mut next = 0;
                        machine.fill(pointee, push, &mut next)
                    } else {
                        machine.default(pointee)
                    };
                    machine.vars.insert(a[1], value);
                    machine
                        .globals
                        .insert(a[1], Val::Ptr(Ptr::Var(a[1], Vec::new())));
                }
                54 => {
                    machine.functions.insert(a[1], i);
                    while machine.insts[i].0 != 56 {
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        machine
    }

    fn default(&self, ty: u32) -> Val {
        match &self.types[&ty] {
            Type::Bool => Val::Bool(false),
            Type::Int(width) => Val::Int(0, *width),
            Type::Vector(element, count) | Type::Array(element, count) => {
                Val::Comp((0..*count).map(|_| self.default(*element)).collect())
            }
            Type::Struct(members) => {
                Val::Comp(members.iter().map(|member| self.default(*member)).collect())
            }
            Type::Pointer(_) => Val::Ptr(Ptr::Phys(0)),
            Type::Void | Type::Other => Val::Comp(Vec::new()),
        }
    }

    fn fill(&self, ty: u32, push: &[u32], next: &mut usize) -> Val {
        match &self.types[&ty] {
            Type::Int(32) => {
                let value = push.get(*next).copied().unwrap_or(0);
                *next += 1;
                Val::Int(u64::from(value), 32)
            }
            Type::Vector(element, count) | Type::Array(element, count) => Val::Comp(
                (0..*count)
                    .map(|_| self.fill(*element, push, next))
                    .collect(),
            ),
            Type::Struct(members) => Val::Comp(
                members
                    .iter()
                    .map(|member| self.fill(*member, push, next))
                    .collect(),
            ),
            other => panic!("push constant member {other:?}"),
        }
    }

    fn run(&mut self) {
        let entry = self.entry;
        self.call(entry, Vec::new());
    }

    fn call(&mut self, function: u32, args: Vec<Val>) -> Option<Val> {
        let start = self.functions[&function];
        let mut locals: HashMap<u32, Val> = HashMap::new();
        let mut labels: HashMap<u32, usize> = HashMap::new();
        let mut first = None;
        let mut params = args.into_iter();
        let mut i = start + 1;
        while self.insts[i].0 != 56 {
            let (op, a) = &self.insts[i];
            match op {
                55 => _ = locals.insert(a[1], params.next().expect("argument")),
                248 => {
                    labels.insert(a[0], i);
                    first.get_or_insert(a[0]);
                }
                _ => {}
            }
            i += 1;
        }
        let mut block = first.expect("function body");
        let mut previous = 0;
        loop {
            let mut i = labels[&block] + 1;
            // Phis read the values on entry, all at once.
            let mut incoming = Vec::new();
            while self.insts[i].0 == 245 {
                let a = &self.insts[i].1;
                let pair = a[2..]
                    .chunks(2)
                    .find(|pair| pair[1] == previous)
                    .expect("phi parent");
                incoming.push((a[1], self.get(&locals, pair[0])));
                i += 1;
            }
            locals.extend(incoming);
            loop {
                self.steps += 1;
                assert!(self.steps < 1_000_000, "interpreter step limit");
                let (op, a) = self.insts[i].clone();
                match op {
                    249 => {
                        previous = block;
                        block = a[0];
                        break;
                    }
                    250 => {
                        let Val::Bool(condition) = self.get(&locals, a[0]) else {
                            panic!("branch condition");
                        };
                        previous = block;
                        block = if condition { a[1] } else { a[2] };
                        break;
                    }
                    253 => return None,
                    254 => return Some(self.get(&locals, a[0])),
                    _ => self.step(op, &a, &mut locals),
                }
                i += 1;
            }
        }
    }

    fn get(&self, locals: &HashMap<u32, Val>, id: u32) -> Val {
        locals
            .get(&id)
            .or_else(|| self.globals.get(&id))
            .unwrap_or_else(|| panic!("id {id} has no value"))
            .clone()
    }

    fn int(&self, locals: &HashMap<u32, Val>, id: u32) -> (u64, u32) {
        match self.get(locals, id) {
            Val::Int(bits, width) => (bits, width),
            other => panic!("id {id} is not an integer: {other:?}"),
        }
    }

    fn boolean(&self, locals: &HashMap<u32, Val>, id: u32) -> bool {
        match self.get(locals, id) {
            Val::Bool(value) => value,
            other => panic!("id {id} is not a boolean: {other:?}"),
        }
    }

    fn width(&self, ty: u32) -> u32 {
        match self.types[&ty] {
            Type::Int(width) => width,
            ref other => panic!("not an integer type: {other:?}"),
        }
    }

    fn load(&self, pointer: &Ptr, ty: u32) -> Val {
        match pointer {
            Ptr::Var(var, path) => {
                let mut value = &self.vars[var];
                for &index in path {
                    let Val::Comp(parts) = value else {
                        panic!("access chain into a scalar");
                    };
                    value = &parts[index as usize];
                }
                value.clone()
            }
            Ptr::Phys(address) => {
                assert_eq!(address % 4, 0, "unaligned physical load");
                let width = self.width(ty);
                let low = u64::from(self.memory.get(address).copied().unwrap_or(0));
                if width == 64 {
                    let high = u64::from(self.memory.get(&(address + 4)).copied().unwrap_or(0));
                    Val::Int(low | high << 32, 64)
                } else {
                    Val::Int(low, width)
                }
            }
        }
    }

    fn store(&mut self, pointer: &Ptr, value: Val) {
        match pointer {
            Ptr::Var(var, path) => {
                let mut slot = self.vars.get_mut(var).expect("variable");
                for &index in path {
                    let Val::Comp(parts) = slot else {
                        panic!("access chain into a scalar");
                    };
                    slot = &mut parts[index as usize];
                }
                *slot = value;
            }
            Ptr::Phys(address) => {
                assert_eq!(address % 4, 0, "unaligned physical store");
                let Val::Int(bits, width) = value else {
                    panic!("physical store of {value:?}");
                };
                self.memory.insert(*address, bits as u32);
                if width == 64 {
                    self.memory.insert(address + 4, (bits >> 32) as u32);
                }
            }
        }
    }

    fn step(&mut self, op: u32, a: &[u32], locals: &mut HashMap<u32, Val>) {
        // Instructions without a result.
        match op {
            // OpSelectionMerge, OpLoopMerge, OpLine, OpNoLine.
            247 | 246 | 8 | 317 => return,
            62 => {
                let Val::Ptr(pointer) = self.get(locals, a[0]) else {
                    panic!("store pointer");
                };
                let value = self.get(locals, a[1]);
                self.store(&pointer, value);
                return;
            }
            _ => {}
        }
        let (ty, id) = (a[0], a[1]);
        let int2 = |machine: &Self| (machine.int(locals, a[2]), machine.int(locals, a[3]));
        let value = match op {
            1 => self.default(ty),
            83 => self.get(locals, a[2]),
            59 => {
                let Type::Pointer(pointee) = self.types[&ty] else {
                    panic!("variable type");
                };
                let initial = match a.get(3) {
                    Some(&init) => self.get(locals, init),
                    None => self.default(pointee),
                };
                self.vars.insert(id, initial);
                Val::Ptr(Ptr::Var(id, Vec::new()))
            }
            61 => {
                let Val::Ptr(pointer) = self.get(locals, a[2]) else {
                    panic!("load pointer");
                };
                self.load(&pointer, ty)
            }
            65 | 66 => {
                let Val::Ptr(Ptr::Var(var, mut path)) = self.get(locals, a[2]) else {
                    panic!("access chain base");
                };
                for &index in &a[3..] {
                    path.push(self.int(locals, index).0 as u32);
                }
                Val::Ptr(Ptr::Var(var, path))
            }
            57 => {
                let args = a[3..].iter().map(|&arg| self.get(locals, arg)).collect();
                self.call(a[2], args)
                    .unwrap_or_else(|| Val::Comp(Vec::new()))
            }
            80 => Val::Comp(a[2..].iter().map(|&part| self.get(locals, part)).collect()),
            81 => {
                let mut value = self.get(locals, a[2]);
                for &index in &a[3..] {
                    let Val::Comp(parts) = value else {
                        panic!("extract from a scalar");
                    };
                    value = parts[index as usize].clone();
                }
                value
            }
            120 => Val::Ptr(Ptr::Phys(self.int(locals, a[2]).0)),
            117 => {
                let Val::Ptr(Ptr::Phys(address)) = self.get(locals, a[2]) else {
                    panic!("pointer to integer");
                };
                Val::Int(mask(address, self.width(ty)), self.width(ty))
            }
            124 => match self.types[&ty] {
                Type::Pointer(_) => Val::Ptr(Ptr::Phys(self.int(locals, a[2]).0)),
                _ => {
                    let width = self.width(ty);
                    match self.get(locals, a[2]) {
                        Val::Int(bits, _) => Val::Int(mask(bits, width), width),
                        Val::Ptr(Ptr::Phys(address)) => Val::Int(mask(address, width), width),
                        other => panic!("bitcast of {other:?}"),
                    }
                }
            },
            113 => {
                let width = self.width(ty);
                Val::Int(mask(self.int(locals, a[2]).0, width), width)
            }
            114 => {
                let width = self.width(ty);
                let (bits, from) = self.int(locals, a[2]);
                Val::Int(mask(signed(bits, from) as u64, width), width)
            }
            126 => {
                let (bits, width) = self.int(locals, a[2]);
                Val::Int(mask(bits.wrapping_neg(), width), width)
            }
            200 => {
                let (bits, width) = self.int(locals, a[2]);
                Val::Int(mask(!bits, width), width)
            }
            204 => {
                let (bits, width) = self.int(locals, a[2]);
                Val::Int(mask(bits.reverse_bits() >> (64 - width), width), width)
            }
            205 => {
                let width = self.width(ty);
                Val::Int(u64::from(self.int(locals, a[2]).0.count_ones()), width)
            }
            128 | 130 | 132 | 134 | 137 | 194 | 195 | 196 | 197 | 198 | 199 => {
                let ((x, width), (y, _)) = int2(self);
                let bits = match op {
                    128 => x.wrapping_add(y),
                    130 => x.wrapping_sub(y),
                    132 => x.wrapping_mul(y),
                    134 => x / y,
                    137 => x % y,
                    194 => {
                        assert!(y < u64::from(width), "shift by {y}");
                        x >> y
                    }
                    195 => {
                        assert!(y < u64::from(width), "shift by {y}");
                        (signed(x, width) >> y) as u64
                    }
                    196 => {
                        assert!(y < u64::from(width), "shift by {y}");
                        x << y
                    }
                    197 => x | y,
                    198 => x ^ y,
                    _ => x & y,
                };
                Val::Int(mask(bits, width), width)
            }
            // OpIAddCarry / OpISubBorrow: a struct of the result and the
            // carry or borrow.
            149 | 150 => {
                let ((x, width), (y, _)) = int2(self);
                let (bits, flag) = if op == 149 {
                    let sum = u128::from(x) + u128::from(y);
                    (sum as u64, sum >> width != 0)
                } else {
                    (x.wrapping_sub(y), y > x)
                };
                Val::Comp(vec![
                    Val::Int(mask(bits, width), width),
                    Val::Int(u64::from(flag), width),
                ])
            }
            170..=179 => {
                let ((x, width), (y, _)) = int2(self);
                let (sx, sy) = (signed(x, width), signed(y, width));
                Val::Bool(match op {
                    170 => x == y,
                    171 => x != y,
                    172 => x > y,
                    173 => sx > sy,
                    174 => x >= y,
                    175 => sx >= sy,
                    176 => x < y,
                    177 => sx < sy,
                    178 => x <= y,
                    _ => sx <= sy,
                })
            }
            164..=167 => {
                let (x, y) = (self.boolean(locals, a[2]), self.boolean(locals, a[3]));
                Val::Bool(match op {
                    164 => x == y,
                    165 => x != y,
                    166 => x || y,
                    _ => x && y,
                })
            }
            168 => Val::Bool(!self.boolean(locals, a[2])),
            169 => {
                if self.boolean(locals, a[2]) {
                    self.get(locals, a[3])
                } else {
                    self.get(locals, a[4])
                }
            }
            // GLSL.std.450 integer min/max/abs.
            12 => {
                let width = self.width(ty);
                let (x, _) = self.int(locals, a[4]);
                let bits = match a[3] {
                    5 => signed(x, width).unsigned_abs(),
                    73 => {
                        let u = mask(x, width) as u32;
                        u64::from(if u == 0 { u32::MAX } else { u.trailing_zeros() })
                    }
                    74 => {
                        let u = mask(x, width) as u32;
                        u64::from(if u == 0 || u == u32::MAX {
                            u32::MAX
                        } else {
                            let top = if (u as i32) < 0 { !u } else { u };
                            31 - top.leading_zeros()
                        })
                    }
                    75 => {
                        let u = mask(x, width) as u32;
                        u64::from(if u == 0 {
                            u32::MAX
                        } else {
                            31 - u.leading_zeros()
                        })
                    }
                    38 | 39 | 41 | 42 => {
                        let (y, _) = self.int(locals, a[5]);
                        let (sx, sy) = (signed(x, width), signed(y, width));
                        match a[3] {
                            38 => x.min(y),
                            39 => sx.min(sy) as u64,
                            41 => x.max(y),
                            _ => sx.max(sy) as u64,
                        }
                    }
                    other => panic!("GLSL.std.450 instruction {other}"),
                };
                Val::Int(mask(bits, width), width)
            }
            other => panic!("interpreter: unsupported opcode {other}"),
        };
        locals.insert(id, value);
    }
}

/// Run the module once with these push-constant dwords and return the
/// dwords stored at `BASE + 4 * i`. A missing store is a failure.
fn run(module: &SpirvModule, push: &[u32], count: usize) -> Vec<u32> {
    let mut machine = Machine::new(&module.words, push);
    machine.run();
    let stored = machine.memory.len();
    assert_eq!(stored, count, "stored {stored} dwords, expected {count}");
    (0..count as u64)
        .map(|i| {
            *machine
                .memory
                .get(&(BASE + 4 * i))
                .unwrap_or_else(|| panic!("no store at offset {}", 4 * i))
        })
        .collect()
}

/// Push dwords: the address, then the operands from s2 on.
fn push(operands: &[u32]) -> Vec<u32> {
    let mut push = vec![BASE as u32, (BASE >> 32) as u32];
    push.extend(operands);
    push
}

// ---------------------------------------------------------------------------
// The reference: the GFX10 ISA's result and SCC, written with Rust's own
// widening and overflowing arithmetic.

fn reference(name: &str, a: u32, b: u32, carry: bool) -> (u32, bool) {
    let c = u32::from(carry);
    match name {
        "s_add_u32" => a.overflowing_add(b),
        "s_sub_u32" => (a.wrapping_sub(b), b > a),
        "s_add_i32" => {
            let (result, overflow) = (a as i32).overflowing_add(b as i32);
            (result as u32, overflow)
        }
        "s_sub_i32" => {
            let (result, overflow) = (a as i32).overflowing_sub(b as i32);
            (result as u32, overflow)
        }
        "s_addc_u32" => {
            let sum = u64::from(a) + u64::from(b) + u64::from(c);
            (sum as u32, sum >= 1 << 32)
        }
        "s_subb_u32" => (
            a.wrapping_sub(b).wrapping_sub(c),
            u64::from(b) + u64::from(c) > u64::from(a),
        ),
        "s_and_b32" => (a & b, a & b != 0),
        "s_or_b32" => (a | b, a | b != 0),
        "s_xor_b32" => (a ^ b, a ^ b != 0),
        "s_not_b32" => (!a, !a != 0),
        _ => panic!("no reference for {name}"),
    }
}

/// `<name> s5, s2, s3` (or `s_not_b32 s5, s2`).
fn op_word(name: &str) -> u32 {
    match name {
        "s_add_u32" => sop2(S_ADD_U32, 5, 2, 3),
        "s_sub_u32" => sop2(S_SUB_U32, 5, 2, 3),
        "s_add_i32" => sop2(S_ADD_I32, 5, 2, 3),
        "s_sub_i32" => sop2(S_SUB_I32, 5, 2, 3),
        "s_addc_u32" => sop2(S_ADDC_U32, 5, 2, 3),
        "s_subb_u32" => sop2(S_SUBB_U32, 5, 2, 3),
        "s_and_b32" => sop2(S_AND_B32, 5, 2, 3),
        "s_or_b32" => sop2(S_OR_B32, 5, 2, 3),
        "s_xor_b32" => sop2(S_XOR_B32, 5, 2, 3),
        "s_not_b32" => sop1(S_NOT_B32, 5, 2),
        _ => panic!("no encoding for {name}"),
    }
}

const OPS: [&str; 10] = [
    "s_add_u32",
    "s_sub_u32",
    "s_add_i32",
    "s_sub_i32",
    "s_addc_u32",
    "s_subb_u32",
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_not_b32",
];

/// Operands that reach every carry, borrow and overflow boundary.
const EDGES: [u32; 12] = [
    0,
    1,
    2,
    0x0000_FFFF,
    0x3FFF_FFFF,
    0x4000_0000,
    0x7FFF_FFFF,
    0x8000_0000,
    0x8000_0001,
    0xC000_0000,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
];

/// SCC from `s4 != 0`, then the op, then `s_cselect_b32` on its SCC:
///   s_cmp_lg_u32 s4, 0 ; <op> s5, s2, s3 ; s_cselect_b32 s6, 1, 0 ;
///   store s5 at +0, s6 at +4
fn select_program(op: u32) -> Vec<u32> {
    let mut words = vec![
        0xBF07_8004,               // s_cmp_lg_u32 s4, 0
        op,                        // <op> s5, s2, s3
        sop2(0x0A, 6, 0x81, 0x80), // s_cselect_b32 s6, 1, 0
        0x7E02_0280,               // v_mov_b32 v1, 0
        0x7E00_0205,               // v_mov_b32 v0, s5
    ];
    words.extend(store(0));
    words.push(0x7E00_0206); // v_mov_b32 v0, s6
    words.extend(store(4));
    words.push(0xBF81_0000); // s_endpgm
    words
}

/// Run `name` on (a, b) with the incoming SCC `carry`; returns (D, SCC).
fn flag(module: &SpirvModule, a: u32, b: u32, carry: bool) -> (u32, bool) {
    let got = run(module, &push(&[a, b, u32::from(carry)]), 2);
    assert!(got[1] <= 1, "s_cselect_b32 stored {:#x}", got[1]);
    (got[0], got[1] == 1)
}

#[test]
fn scc_matches_the_isa_for_every_edge_operand() {
    for name in OPS {
        let module = emit(name, &select_program(op_word(name)), 5);
        for a in EDGES {
            for b in EDGES {
                for carry in [false, true] {
                    assert_eq!(
                        flag(&module, a, b, carry),
                        reference(name, a, b, carry),
                        "{name} {a:#x}, {b:#x}, scc in {carry}"
                    );
                }
            }
        }
    }
}

#[test]
fn unsigned_add_carries_out_of_bit_31() {
    let module = emit("add_u32", &select_program(op_word("s_add_u32")), 5);
    assert_eq!(flag(&module, 0xFFFF_FFFF, 1, false), (0, true));
    assert_eq!(flag(&module, 0x8000_0000, 0x8000_0000, false), (0, true));
    assert_eq!(flag(&module, 0x7FFF_FFFF, 1, false), (0x8000_0000, false));
    assert_eq!(flag(&module, 0xFFFF_FFFE, 1, false), (0xFFFF_FFFF, false));
    // The incoming SCC is not an operand of s_add_u32.
    assert_eq!(flag(&module, 0xFFFF_FFFE, 1, true), (0xFFFF_FFFF, false));
}

#[test]
fn signed_overflow_differs_from_the_unsigned_carry() {
    let add_u = emit("add_u32_vs_i32", &select_program(op_word("s_add_u32")), 5);
    let add_i = emit("add_i32", &select_program(op_word("s_add_i32")), 5);
    let sub_u = emit("sub_u32_vs_i32", &select_program(op_word("s_sub_u32")), 5);
    let sub_i = emit("sub_i32", &select_program(op_word("s_sub_i32")), 5);
    // INT_MAX + 1 overflows but carries nothing.
    assert_eq!(flag(&add_i, 0x7FFF_FFFF, 1, false), (0x8000_0000, true));
    assert_eq!(flag(&add_u, 0x7FFF_FFFF, 1, false), (0x8000_0000, false));
    // -1 + 1 carries but does not overflow.
    assert_eq!(flag(&add_i, 0xFFFF_FFFF, 1, false), (0, false));
    assert_eq!(flag(&add_u, 0xFFFF_FFFF, 1, false), (0, true));
    // INT_MIN + INT_MIN does both.
    assert_eq!(flag(&add_i, 0x8000_0000, 0x8000_0000, false), (0, true));
    // INT_MIN - 1 overflows but borrows nothing.
    assert_eq!(flag(&sub_i, 0x8000_0000, 1, false), (0x7FFF_FFFF, true));
    assert_eq!(flag(&sub_u, 0x8000_0000, 1, false), (0x7FFF_FFFF, false));
    // 0 - 1 borrows but does not overflow.
    assert_eq!(flag(&sub_i, 0, 1, false), (0xFFFF_FFFF, false));
    assert_eq!(flag(&sub_u, 0, 1, false), (0xFFFF_FFFF, true));
    // INT_MAX - (-1) overflows and borrows.
    assert_eq!(
        flag(&sub_i, 0x7FFF_FFFF, 0xFFFF_FFFF, false),
        (0x8000_0000, true)
    );
    assert_eq!(
        flag(&sub_u, 0x7FFF_FFFF, 0xFFFF_FFFF, false),
        (0x8000_0000, true)
    );
}

#[test]
fn unsigned_sub_borrows() {
    let module = emit("sub_u32", &select_program(op_word("s_sub_u32")), 5);
    assert_eq!(flag(&module, 0, 1, false), (0xFFFF_FFFF, true));
    assert_eq!(flag(&module, 1, 2, false), (0xFFFF_FFFF, true));
    assert_eq!(flag(&module, 2, 1, false), (1, false));
    assert_eq!(flag(&module, 5, 5, false), (0, false));
}

#[test]
fn addc_and_subb_consume_the_incoming_scc() {
    let addc = emit("addc_u32", &select_program(op_word("s_addc_u32")), 5);
    let subb = emit("subb_u32", &select_program(op_word("s_subb_u32")), 5);
    // SCC 0: a plain add/sub.
    assert_eq!(flag(&addc, 0xFFFF_FFFE, 1, false), (0xFFFF_FFFF, false));
    assert_eq!(flag(&addc, 0xFFFF_FFFF, 1, false), (0, true));
    assert_eq!(flag(&subb, 5, 5, false), (0, false));
    assert_eq!(flag(&subb, 0, 1, false), (0xFFFF_FFFF, true));
    // SCC 1: the carry-in alone carries out of 0xFFFFFFFF + 0.
    assert_eq!(flag(&addc, 0xFFFF_FFFF, 0, true), (0, true));
    assert_eq!(flag(&addc, 0xFFFF_FFFE, 1, true), (0, true));
    assert_eq!(flag(&addc, 0xFFFF_FFFE, 0, true), (0xFFFF_FFFF, false));
    assert_eq!(
        flag(&addc, 0xFFFF_FFFF, 0xFFFF_FFFF, true),
        (0xFFFF_FFFF, true)
    );
    // SCC 1: the borrow-in alone borrows out of 0 - 0.
    assert_eq!(flag(&subb, 0, 0, true), (0xFFFF_FFFF, true));
    assert_eq!(flag(&subb, 5, 5, true), (0xFFFF_FFFF, true));
    assert_eq!(flag(&subb, 6, 5, true), (0, false));
    assert_eq!(flag(&subb, 0, 0xFFFF_FFFF, true), (0, true));
}

#[test]
fn logical_ops_test_the_result_for_zero() {
    let and = emit("and_b32", &select_program(op_word("s_and_b32")), 5);
    let or = emit("or_b32", &select_program(op_word("s_or_b32")), 5);
    let xor = emit("xor_b32", &select_program(op_word("s_xor_b32")), 5);
    let not = emit("not_b32", &select_program(op_word("s_not_b32")), 5);
    // The incoming SCC is 1 in each zero case, so a kept flag would show.
    assert_eq!(flag(&and, 0xF0F0_F0F0, 0x0F0F_0F0F, true), (0, false));
    assert_eq!(
        flag(&and, 0xF0F0_F0F0, 0x1000_0000, false),
        (0x1000_0000, true)
    );
    assert_eq!(flag(&or, 0, 0, true), (0, false));
    assert_eq!(flag(&or, 0, 0x8000_0000, false), (0x8000_0000, true));
    assert_eq!(flag(&xor, 0x1234_5678, 0x1234_5678, true), (0, false));
    assert_eq!(flag(&xor, 0x1234_5678, 0x1234_5679, false), (1, true));
    assert_eq!(flag(&not, 0xFFFF_FFFF, 0, true), (0, false));
    assert_eq!(flag(&not, 0, 0, false), (0xFFFF_FFFF, true));
}

/// A 96-bit add or subtract as a carry chain:
///   s_add_u32 s8, s2, s5 ; s_addc_u32 s9, s3, s6 ; s_addc_u32 s10, s4, s7 ;
///   s_cselect_b32 s11, 1, 0 ; store s8, s9, s10, s11
/// (`s_sub_u32`/`s_subb_u32` for the subtract).
fn chain_program(first: u32, rest: u32) -> Vec<u32> {
    let mut words = vec![
        sop2(first, 8, 2, 5),       // s_add_u32/s_sub_u32 s8, s2, s5
        sop2(rest, 9, 3, 6),        // s_addc_u32/s_subb_u32 s9, s3, s6
        sop2(rest, 10, 4, 7),       // s_addc_u32/s_subb_u32 s10, s4, s7
        sop2(0x0A, 11, 0x81, 0x80), // s_cselect_b32 s11, 1, 0
        0x7E02_0280,                // v_mov_b32 v1, 0
    ];
    for (i, sgpr) in [8u32, 9, 10, 11].into_iter().enumerate() {
        words.push(0x7E00_0200 | sgpr); // v_mov_b32 v0, s<sgpr>
        words.extend(store(4 * i as u32));
    }
    words.push(0xBF81_0000); // s_endpgm
    words
}

fn wide(dwords: [u32; 3]) -> u128 {
    u128::from(dwords[0]) | u128::from(dwords[1]) << 32 | u128::from(dwords[2]) << 64
}

fn chain(module: &SpirvModule, a: [u32; 3], b: [u32; 3]) -> (u128, bool) {
    let mut operands = a.to_vec();
    operands.extend(b);
    let got = run(module, &push(&operands), 4);
    assert!(got[3] <= 1, "s_cselect_b32 stored {:#x}", got[3]);
    (wide([got[0], got[1], got[2]]), got[3] == 1)
}

const LIMIT: u128 = 1 << 96;

#[test]
fn a_carry_chain_adds_96_bits() {
    let module = emit("add_chain", &chain_program(S_ADD_U32, S_ADDC_U32), 8);
    let max = [0xFFFF_FFFF; 3];
    assert_eq!(
        chain(&module, [0xFFFF_FFFF, 0xFFFF_FFFF, 0], [1, 0, 0]),
        (1 << 64, false),
        "the carry crosses both steps"
    );
    assert_eq!(chain(&module, max, [1, 0, 0]), (0, true), "out of the top");
    assert_eq!(chain(&module, max, max), (LIMIT - 2, true));
    assert_eq!(
        chain(&module, [0, 0xFFFF_FFFF, 0], [0, 1, 0]),
        (1 << 64, false),
        "a carry from the middle step"
    );
    for a in [
        [0, 0, 0],
        [0xFFFF_FFFF, 0, 0x8000_0000],
        max,
        [1, 0xFFFF_FFFF, 7],
    ] {
        for b in [
            [1, 0, 0],
            [0xFFFF_FFFF, 0xFFFF_FFFF, 0],
            max,
            [0, 1, 0x8000_0000],
        ] {
            let sum = wide(a) + wide(b);
            assert_eq!(
                chain(&module, a, b),
                (sum % LIMIT, sum >= LIMIT),
                "{a:x?} + {b:x?}"
            );
        }
    }
}

#[test]
fn a_borrow_chain_subtracts_96_bits() {
    let module = emit("sub_chain", &chain_program(S_SUB_U32, S_SUBB_U32), 8);
    assert_eq!(
        chain(&module, [0, 0, 1], [1, 0, 0]),
        ((1 << 64) - 1, false),
        "the borrow crosses both steps"
    );
    assert_eq!(chain(&module, [0, 0, 0], [1, 0, 0]), (LIMIT - 1, true));
    assert_eq!(chain(&module, [5, 6, 7], [5, 6, 7]), (0, false));
    assert_eq!(chain(&module, [5, 6, 7], [6, 6, 7]), (LIMIT - 1, true));
    for a in [
        [0, 0, 0],
        [0xFFFF_FFFF, 0, 0x8000_0000],
        [0, 1, 0],
        [1, 0xFFFF_FFFF, 7],
    ] {
        for b in [
            [1, 0, 0],
            [0xFFFF_FFFF, 0xFFFF_FFFF, 0],
            [0, 1, 0],
            [0, 0, 0x8000_0000],
        ] {
            let (a_wide, b_wide) = (wide(a), wide(b));
            let difference = (a_wide + LIMIT - b_wide) % LIMIT;
            assert_eq!(
                chain(&module, a, b),
                (difference, b_wide > a_wide),
                "{a:x?} - {b:x?}"
            );
        }
    }
}

/// `<op> s5, s2, s3 ; s_cbranch_scc0/1 -> T ; s6 = 15 ; s_branch J ;
/// T: s6 = 42 ; J: store s6`.
fn branch_program(op: u32, on_one: bool) -> Vec<u32> {
    let mut words = vec![
        0xBF07_8004, // 0: s_cmp_lg_u32 s4, 0
        op,          // 4: <op> s5, s2, s3
        if on_one {
            0xBF85_0002 // 8: s_cbranch_scc1 -> 20
        } else {
            0xBF84_0002 // 8: s_cbranch_scc0 -> 20
        },
        0xBE86_038F, // 12: s_mov_b32 s6, 15
        0xBF82_0001, // 16: s_branch -> 24
        0xBE86_03AA, // 20: s_mov_b32 s6, 42
        0x7E02_0280, // 24: v_mov_b32 v1, 0
        0x7E00_0206, // v_mov_b32 v0, s6
    ];
    words.extend(store(0));
    words.push(0xBF81_0000); // s_endpgm
    words
}

#[test]
fn scc_branches_take_the_arm_of_the_computed_flag() {
    for name in OPS {
        for on_one in [true, false] {
            let module = emit(
                &format!("branch_{}_{}", name, u8::from(on_one)),
                &branch_program(op_word(name), on_one),
                5,
            );
            for (a, b, carry) in [
                (0xFFFF_FFFF, 1, false),
                (0x7FFF_FFFF, 1, true),
                (0, 1, false),
                (0x8000_0000, 1, true),
                (5, 5, true),
                (0, 0, false),
                (0xF0F0_F0F0, 0x0F0F_0F0F, true),
            ] {
                let (_, scc) = reference(name, a, b, carry);
                let taken = scc == on_one;
                let got = run(&module, &push(&[a, b, u32::from(carry)]), 1);
                assert_eq!(
                    got[0],
                    if taken { 42 } else { 15 },
                    "{name} {a:#x}, {b:#x}, scc in {carry}, branch on {}",
                    u8::from(on_one)
                );
            }
        }
    }
}

#[test]
fn scc_from_two_arms_merges_at_the_join() {
    // if (s4 == 0) s5 = s2 - s3 (borrow) else s5 = s2 + s3 (carry);
    // s6 = scc ? 1 : 0 at the join.
    let mut words = vec![
        0xBF06_8004,               // 0: s_cmp_eq_u32 s4, 0
        0xBF85_0002,               // 4: s_cbranch_scc1 -> 16
        sop2(S_ADD_U32, 5, 2, 3),  // 8: s_add_u32 s5, s2, s3
        0xBF82_0001,               // 12: s_branch -> 20
        sop2(S_SUB_U32, 5, 2, 3),  // 16: s_sub_u32 s5, s2, s3
        sop2(0x0A, 6, 0x81, 0x80), // 20: s_cselect_b32 s6, 1, 0
        0x7E02_0280,               // v_mov_b32 v1, 0
        0x7E00_0205,               // v_mov_b32 v0, s5
    ];
    words.extend(store(0));
    words.push(0x7E00_0206); // v_mov_b32 v0, s6
    words.extend(store(4));
    words.push(0xBF81_0000); // s_endpgm
    let module = emit("join", &words, 5);
    for (a, b, sub) in [
        (0xFFFF_FFFF, 1, false),
        (1, 2, false),
        (0xFFFF_FFFF, 1, true),
        (1, 2, true),
    ] {
        let name = if sub { "s_sub_u32" } else { "s_add_u32" };
        let (result, scc) = reference(name, a, b, false);
        let got = run(&module, &push(&[a, b, u32::from(!sub)]), 2);
        assert_eq!(got, [result, u32::from(scc)], "{name} {a:#x}, {b:#x}");
    }
}

fn refused(words: &[u32]) -> &'static str {
    match emit_compute(&build(words), &no_io(), 5, [1, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn scc_from_an_unsupported_scalar_op_still_refuses() {
    for (name, op) in [
        ("s_lshl_b32", sop2(S_LSHL_B32, 5, 2, 3)),
        ("s_min_i32", sop2(S_MIN_I32, 5, 2, 3)),
        ("s_lshr_b32", sop2(0x20, 5, 2, 3)),
        ("s_ashr_i32", sop2(0x22, 5, 2, 3)),
    ] {
        for (shape, words) in [
            ("cselect", select_program(op)),
            ("branch", branch_program(op, true)),
        ] {
            let what = refused(&words);
            assert!(
                what == "scc after arithmetic" || what == name,
                "{name} ({shape}): refused with {what:?}"
            );
        }
    }
}

#[test]
fn an_unsupported_op_with_a_dead_scc_is_not_refused_for_its_flag() {
    // s_lshl_b32's SCC is overwritten by s_cmp before anything reads it.
    let mut words = vec![
        sop2(S_LSHL_B32, 5, 2, 3), // s_lshl_b32 s5, s2, s3
        0xBF07_8004,               // s_cmp_lg_u32 s4, 0
        sop2(0x0A, 6, 0x81, 0x80), // s_cselect_b32 s6, 1, 0
        0x7E02_0280,               // v_mov_b32 v1, 0
        0x7E00_0205,               // v_mov_b32 v0, s5
    ];
    words.extend(store(0));
    words.push(0x7E00_0206); // v_mov_b32 v0, s6
    words.extend(store(4));
    words.push(0xBF81_0000); // s_endpgm
    let module = emit("dead_lshl", &words, 5);
    assert_eq!(run(&module, &push(&[3, 33, 0]), 2), [6, 0]);
    assert_eq!(run(&module, &push(&[3, 1, 7]), 2), [6, 1]);
}

#[test]
fn addc_without_an_incoming_scc_is_refused() {
    // Nothing writes SCC before s_addc_u32 reads it.
    let mut words = vec![
        sop2(S_ADDC_U32, 5, 2, 3), // s_addc_u32 s5, s2, s3
        0x7E02_0280,               // v_mov_b32 v1, 0
        0x7E00_0205,               // v_mov_b32 v0, s5
    ];
    words.extend(store(0));
    words.push(0xBF81_0000); // s_endpgm
    assert!(emit_compute(&build(&words), &no_io(), 5, [1, 1, 1]).is_err());
}

/// The exact words of `gantry-host`'s `bin/scc.rs`; change both. The
/// demo runs them on a device; here they run in the interpreter against the
/// same readback.
const DEMO_WORDS: &[u32] = &[
    0x7E02_0280, // v_mov_b32 v1, 0
    // Unsigned carry, signed overflow, borrow.
    0x8008_81C1, // s_add_u32 s8, -1, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8000, // global_store_dword v1, v0, s[0:1] offset:0
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00000)
    0x5CC0_0000,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10000), s21
    0x5CC1_0000,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8004, // global_store_dword v1, v0, s[0:1] offset:4
    0x0000_0001,
    0xBE82_03FF, // s_mov_b32 s2, lit(0x7fffffff)
    0x7FFF_FFFF,
    0x8008_8102, // s_add_u32 s8, s2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8008, // global_store_dword v1, v0, s[0:1] offset:8
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00001)
    0x5CC0_0001,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10001), s21
    0x5CC1_0001,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_800C, // global_store_dword v1, v0, s[0:1] offset:12
    0x0000_0001,
    0x8108_8102, // s_add_i32 s8, s2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8010, // global_store_dword v1, v0, s[0:1] offset:16
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00002)
    0x5CC0_0002,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10002), s21
    0x5CC1_0002,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8014, // global_store_dword v1, v0, s[0:1] offset:20
    0x0000_0001,
    0x8108_81C1, // s_add_i32 s8, -1, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8018, // global_store_dword v1, v0, s[0:1] offset:24
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00003)
    0x5CC0_0003,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10003), s21
    0x5CC1_0003,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_801C, // global_store_dword v1, v0, s[0:1] offset:28
    0x0000_0001,
    0xBE83_03FF, // s_mov_b32 s3, lit(0x80000000)
    0x8000_0000,
    0x8188_8103, // s_sub_i32 s8, s3, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8020, // global_store_dword v1, v0, s[0:1] offset:32
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00004)
    0x5CC0_0004,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10004), s21
    0x5CC1_0004,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8024, // global_store_dword v1, v0, s[0:1] offset:36
    0x0000_0001,
    0x8088_8103, // s_sub_u32 s8, s3, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8028, // global_store_dword v1, v0, s[0:1] offset:40
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00005)
    0x5CC0_0005,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10005), s21
    0x5CC1_0005,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_802C, // global_store_dword v1, v0, s[0:1] offset:44
    0x0000_0001,
    0x8088_8180, // s_sub_u32 s8, 0, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8030, // global_store_dword v1, v0, s[0:1] offset:48
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00006)
    0x5CC0_0006,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10006), s21
    0x5CC1_0006,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8034, // global_store_dword v1, v0, s[0:1] offset:52
    0x0000_0001,
    0x8088_8281, // s_sub_u32 s8, 1, 2
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8038, // global_store_dword v1, v0, s[0:1] offset:56
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00007)
    0x5CC0_0007,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10007), s21
    0x5CC1_0007,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_803C, // global_store_dword v1, v0, s[0:1] offset:60
    0x0000_0001,
    0x8088_8182, // s_sub_u32 s8, 2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8040, // global_store_dword v1, v0, s[0:1] offset:64
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00008)
    0x5CC0_0008,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10008), s21
    0x5CC1_0008,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8044, // global_store_dword v1, v0, s[0:1] offset:68
    0x0000_0001,
    // s_addc/s_subb with SCC 0 (left by 2 - 1).
    0x8208_80C1, // s_addc_u32 s8, -1, 0
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8048, // global_store_dword v1, v0, s[0:1] offset:72
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00009)
    0x5CC0_0009,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10009), s21
    0x5CC1_0009,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_804C, // global_store_dword v1, v0, s[0:1] offset:76
    0x0000_0001,
    0x8288_8080, // s_subb_u32 s8, 0, 0
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8050, // global_store_dword v1, v0, s[0:1] offset:80
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000a)
    0x5CC0_000A,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000a), s21
    0x5CC1_000A,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8054, // global_store_dword v1, v0, s[0:1] offset:84
    0x0000_0001,
    // 96-bit carry and borrow chains.
    0x8009_81C1, // s_add_u32 s9, -1, 1
    0x820A_80C1, // s_addc_u32 s10, -1, 0
    0x820B_8085, // s_addc_u32 s11, 5, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8058, // global_store_dword v1, v0, s[0:1] offset:88
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_805C, // global_store_dword v1, v0, s[0:1] offset:92
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8060, // global_store_dword v1, v0, s[0:1] offset:96
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000b)
    0x5CC0_000B,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000b), s21
    0x5CC1_000B,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8064, // global_store_dword v1, v0, s[0:1] offset:100
    0x0000_0001,
    0x8009_81C1, // s_add_u32 s9, -1, 1
    0x820A_80C1, // s_addc_u32 s10, -1, 0
    0x820B_80C1, // s_addc_u32 s11, -1, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8068, // global_store_dword v1, v0, s[0:1] offset:104
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_806C, // global_store_dword v1, v0, s[0:1] offset:108
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8070, // global_store_dword v1, v0, s[0:1] offset:112
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000c)
    0x5CC0_000C,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000c), s21
    0x5CC1_000C,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8074, // global_store_dword v1, v0, s[0:1] offset:116
    0x0000_0001,
    0x8089_8180, // s_sub_u32 s9, 0, 1
    0x828A_8080, // s_subb_u32 s10, 0, 0
    0x828B_8081, // s_subb_u32 s11, 1, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8078, // global_store_dword v1, v0, s[0:1] offset:120
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_807C, // global_store_dword v1, v0, s[0:1] offset:124
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8080, // global_store_dword v1, v0, s[0:1] offset:128
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000d)
    0x5CC0_000D,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000d), s21
    0x5CC1_000D,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8084, // global_store_dword v1, v0, s[0:1] offset:132
    0x0000_0001,
    0x8089_8180, // s_sub_u32 s9, 0, 1
    0x828A_8080, // s_subb_u32 s10, 0, 0
    0x828B_8080, // s_subb_u32 s11, 0, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8088, // global_store_dword v1, v0, s[0:1] offset:136
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_808C, // global_store_dword v1, v0, s[0:1] offset:140
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8090, // global_store_dword v1, v0, s[0:1] offset:144
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000e)
    0x5CC0_000E,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000e), s21
    0x5CC1_000E,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8094, // global_store_dword v1, v0, s[0:1] offset:148
    0x0000_0001,
    // Logical zero/nonzero; each zero case follows SCC 1.
    0xBE84_03FF, // s_mov_b32 s4, lit(0xf0f0f0f0)
    0xF0F0_F0F0,
    0xBE85_03FF, // s_mov_b32 s5, lit(0x0f0f0f0f)
    0x0F0F_0F0F,
    0x8808_0504, // s_or_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8098, // global_store_dword v1, v0, s[0:1] offset:152
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000f)
    0x5CC0_000F,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000f), s21
    0x5CC1_000F,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_809C, // global_store_dword v1, v0, s[0:1] offset:156
    0x0000_0001,
    0x8908_0404, // s_xor_b32 s8, s4, s4
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80A0, // global_store_dword v1, v0, s[0:1] offset:160
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00010)
    0x5CC0_0010,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10010), s21
    0x5CC1_0010,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80A4, // global_store_dword v1, v0, s[0:1] offset:164
    0x0000_0001,
    0x8908_0504, // s_xor_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80A8, // global_store_dword v1, v0, s[0:1] offset:168
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00011)
    0x5CC0_0011,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10011), s21
    0x5CC1_0011,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80AC, // global_store_dword v1, v0, s[0:1] offset:172
    0x0000_0001,
    0xBE88_07C1, // s_not_b32 s8, -1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80B0, // global_store_dword v1, v0, s[0:1] offset:176
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00012)
    0x5CC0_0012,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10012), s21
    0x5CC1_0012,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80B4, // global_store_dword v1, v0, s[0:1] offset:180
    0x0000_0001,
    0xBE88_0705, // s_not_b32 s8, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80B8, // global_store_dword v1, v0, s[0:1] offset:184
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00013)
    0x5CC0_0013,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10013), s21
    0x5CC1_0013,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80BC, // global_store_dword v1, v0, s[0:1] offset:188
    0x0000_0001,
    0x8708_0504, // s_and_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80C0, // global_store_dword v1, v0, s[0:1] offset:192
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00014)
    0x5CC0_0014,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10014), s21
    0x5CC1_0014,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80C4, // global_store_dword v1, v0, s[0:1] offset:196
    0x0000_0001,
    // SCC branches: each takes its arm on the computed flag.
    0x8088_8182, // s_sub_u32 s8, 2, 1
    0xBF84_0003, // s_cbranch_scc0 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0010)   (fall-through arm)
    0x5CCB_0010,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0011)   (taken arm)
    0x5CCB_0011,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80C8, // global_store_dword v1, v0, s[0:1] offset:200
    0x0000_0001,
    0x8108_8102, // s_add_i32 s8, s2, 1
    0xBF85_0003, // s_cbranch_scc1 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0020)   (fall-through arm)
    0x5CCB_0020,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0021)   (taken arm)
    0x5CCB_0021,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80CC, // global_store_dword v1, v0, s[0:1] offset:204
    0x0000_0001,
    // s_addk_i32 signed overflow SCC (positive, negative, non-overflow) +
    // s_movk_i32 / s_mulk_i32 leaving SCC untouched into s_cbranch_scc1.
    0xBE88_0302, // s_mov_b32 s8, s2 (0x7fffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (signed overflow -> 0x80000000, SCC = 1)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80D0, // global_store_dword v1, v0, s[0:1] offset:208
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00015)
    0x5CC0_0015,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10015), s21
    0x5CC1_0015,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80D4, // global_store_dword v1, v0, s[0:1] offset:212
    0x0000_0001,
    0xBE88_0303, // s_mov_b32 s8, s3 (0x80000000)
    0xB788_FFFF, // s_addk_i32 s8, -1 (signed overflow -> 0x7fffffff, SCC = 1)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80D8, // global_store_dword v1, v0, s[0:1] offset:216
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00016)
    0x5CC0_0016,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10016), s21
    0x5CC1_0016,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80DC, // global_store_dword v1, v0, s[0:1] offset:220
    0x0000_0001,
    0xB008_FFFF, // s_movk_i32 s8, -1 (0xffffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (unsigned carry only -> 0, SCC = 0)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80E0, // global_store_dword v1, v0, s[0:1] offset:224
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00017)
    0x5CC0_0017,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10017), s21
    0x5CC1_0017,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80E4, // global_store_dword v1, v0, s[0:1] offset:228
    0x0000_0001,
    0xBE88_0302, // s_mov_b32 s8, s2 (0x7fffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (sets SCC = 1)
    0xB009_FFFB, // s_movk_i32 s9, -5 (must not touch SCC)
    0xB809_FFFD, // s_mulk_i32 s9, -3 (15, must not touch SCC)
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_80E8, // global_store_dword v1, v0, s[0:1] offset:232
    0x0000_0001,
    0xBF85_0003, // s_cbranch_scc1 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0030)   (fall-through arm)
    0x5CCB_0030,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0031)   (taken arm)
    0x5CCB_0031,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80EC, // global_store_dword v1, v0, s[0:1] offset:236
    0x0000_0001,
    // #358: s_xor_b64 over integer pairs and its SCC (D != 0), then
    // s_cselect_b64 on integer pairs (SCC preserved) and on -1.
    0xBE8A_03FF, // s_mov_b32 s10, lit(0x12345678)
    0x1234_5678,
    0xBE8B_03FF, // s_mov_b32 s11, lit(0x9abcdef0)
    0x9ABC_DEF0,
    0xBE8C_03FF, // s_mov_b32 s12, lit(0xffff0000)
    0xFFFF_0000,
    0xBE8D_03FF, // s_mov_b32 s13, lit(0x0f0f0f0f)
    0x0F0F_0F0F,
    0x898E_0C0A, // s_xor_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_80F0, // global_store_dword v1, v0, s[0:1] offset:240
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_80F4, // global_store_dword v1, v0, s[0:1] offset:244
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00018)
    0x5CC0_0018,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10018), s21
    0x5CC1_0018,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80F8, // global_store_dword v1, v0, s[0:1] offset:248
    0x0000_0001,
    0x898E_0A0A, // s_xor_b64 s[14:15], s[10:11], s[10:11] -> 0, SCC = 0
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_80FC, // global_store_dword v1, v0, s[0:1] offset:252
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8100, // global_store_dword v1, v0, s[0:1] offset:256
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00019)
    0x5CC0_0019,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10019), s21
    0x5CC1_0019,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8104, // global_store_dword v1, v0, s[0:1] offset:260
    0x0000_0001,
    0xBE8A_03FF, // s_mov_b32 s10, lit(0x11111111)
    0x1111_1111,
    0xBE8B_03FF, // s_mov_b32 s11, lit(0x22222222)
    0x2222_2222,
    0xBE8C_03FF, // s_mov_b32 s12, lit(0x33333333)
    0x3333_3333,
    0xBE8D_03FF, // s_mov_b32 s13, lit(0x44444444)
    0x4444_4444,
    0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
    0x858E_0C0A, // s_cselect_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8108, // global_store_dword v1, v0, s[0:1] offset:264
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_810C, // global_store_dword v1, v0, s[0:1] offset:268
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0001a)
    0x5CC0_001A,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1001a), s21 (SCC preserved)
    0x5CC1_001A,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8110, // global_store_dword v1, v0, s[0:1] offset:272
    0x0000_0001,
    0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
    0x858E_0C0A, // s_cselect_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8114, // global_store_dword v1, v0, s[0:1] offset:276
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8118, // global_store_dword v1, v0, s[0:1] offset:280
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0001b)
    0x5CC0_001B,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1001b), s21 (SCC preserved)
    0x5CC1_001B,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_811C, // global_store_dword v1, v0, s[0:1] offset:284
    0x0000_0001,
    0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
    0x858E_0CC1, // s_cselect_b64 s[14:15], -1, s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8120, // global_store_dword v1, v0, s[0:1] offset:288
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8124, // global_store_dword v1, v0, s[0:1] offset:292
    0x0000_0001,
    0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
    0x858E_0CC1, // s_cselect_b64 s[14:15], -1, s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8128, // global_store_dword v1, v0, s[0:1] offset:296
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_812C, // global_store_dword v1, v0, s[0:1] offset:300
    0x0000_0001,
    0xBF81_0000, // s_endpgm
];

const DEMO_EXPECTED: [(&str, u32); 76] = [
    ("s_add_u32 -1 + 1", 0x0000_0000),
    ("s_add_u32 -1 + 1 scc", 0x5CC1_0000),
    ("s_add_u32 0x7fffffff + 1", 0x8000_0000),
    ("s_add_u32 0x7fffffff + 1 scc", 0x5CC0_0001),
    ("s_add_i32 0x7fffffff + 1", 0x8000_0000),
    ("s_add_i32 0x7fffffff + 1 scc", 0x5CC1_0002),
    ("s_add_i32 -1 + 1", 0x0000_0000),
    ("s_add_i32 -1 + 1 scc", 0x5CC0_0003),
    ("s_sub_i32 0x80000000 - 1", 0x7FFF_FFFF),
    ("s_sub_i32 0x80000000 - 1 scc", 0x5CC1_0004),
    ("s_sub_u32 0x80000000 - 1", 0x7FFF_FFFF),
    ("s_sub_u32 0x80000000 - 1 scc", 0x5CC0_0005),
    ("s_sub_u32 0 - 1", 0xFFFF_FFFF),
    ("s_sub_u32 0 - 1 scc", 0x5CC1_0006),
    ("s_sub_u32 1 - 2", 0xFFFF_FFFF),
    ("s_sub_u32 1 - 2 scc", 0x5CC1_0007),
    ("s_sub_u32 2 - 1", 0x0000_0001),
    ("s_sub_u32 2 - 1 scc", 0x5CC0_0008),
    ("s_addc_u32 -1 + 0 + 0", 0xFFFF_FFFF),
    ("s_addc_u32 -1 + 0 + 0 scc", 0x5CC0_0009),
    ("s_subb_u32 0 - 0 - 0", 0x0000_0000),
    ("s_subb_u32 0 - 0 - 0 scc", 0x5CC0_000A),
    ("add (-1, -1, 5) + 1 dword 0", 0x0000_0000),
    ("add (-1, -1, 5) + 1 dword 1", 0x0000_0000),
    ("add (-1, -1, 5) + 1 dword 2", 0x0000_0006),
    ("add (-1, -1, 5) + 1 scc", 0x5CC0_000B),
    ("add (-1, -1, -1) + 1 dword 0", 0x0000_0000),
    ("add (-1, -1, -1) + 1 dword 1", 0x0000_0000),
    ("add (-1, -1, -1) + 1 dword 2", 0x0000_0000),
    ("add (-1, -1, -1) + 1 scc", 0x5CC1_000C),
    ("sub (0, 0, 1) - 1 dword 0", 0xFFFF_FFFF),
    ("sub (0, 0, 1) - 1 dword 1", 0xFFFF_FFFF),
    ("sub (0, 0, 1) - 1 dword 2", 0x0000_0000),
    ("sub (0, 0, 1) - 1 scc", 0x5CC0_000D),
    ("sub (0, 0, 0) - 1 dword 0", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 dword 1", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 dword 2", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 scc", 0x5CC1_000E),
    ("s_or_b32", 0xFFFF_FFFF),
    ("s_or_b32 scc", 0x5CC1_000F),
    ("s_xor_b32 s4, s4", 0x0000_0000),
    ("s_xor_b32 s4, s4 scc", 0x5CC0_0010),
    ("s_xor_b32 s4, s5", 0xFFFF_FFFF),
    ("s_xor_b32 s4, s5 scc", 0x5CC1_0011),
    ("s_not_b32 -1", 0x0000_0000),
    ("s_not_b32 -1 scc", 0x5CC0_0012),
    ("s_not_b32 s5", 0xF0F0_F0F0),
    ("s_not_b32 s5 scc", 0x5CC1_0013),
    ("s_and_b32", 0x0000_0000),
    ("s_and_b32 scc", 0x5CC0_0014),
    ("s_cbranch_scc0 after s_sub_u32 2 - 1", 0x5CCB_0011),
    ("s_cbranch_scc1 after s_add_i32 0x7fffffff + 1", 0x5CCB_0021),
    ("s_addk_i32 0x7fffffff + 1", 0x8000_0000),
    ("s_addk_i32 0x7fffffff + 1 scc", 0x5CC1_0015),
    ("s_addk_i32 0x80000000 + (-1)", 0x7FFF_FFFF),
    ("s_addk_i32 0x80000000 + (-1) scc", 0x5CC1_0016),
    ("s_addk_i32 -1 + 1", 0x0000_0000),
    ("s_addk_i32 -1 + 1 scc", 0x5CC0_0017),
    ("s_mulk_i32 -5 * -3", 15),
    ("s_cbranch_scc1 after s_addk_i32 + movk/mulk", 0x5CCB_0031),
    ("s_xor_b64 int lo", 0xEDCB_5678),
    ("s_xor_b64 int hi", 0x95B3_D1FF),
    ("s_xor_b64 int scc", 0x5CC1_0018),
    ("s_xor_b64 equal lo", 0x0000_0000),
    ("s_xor_b64 equal hi", 0x0000_0000),
    ("s_xor_b64 equal scc", 0x5CC0_0019),
    ("s_cselect_b64 SCC1 lo", 0x1111_1111),
    ("s_cselect_b64 SCC1 hi", 0x2222_2222),
    ("s_cselect_b64 SCC1 preserved", 0x5CC1_001A),
    ("s_cselect_b64 SCC0 lo", 0x3333_3333),
    ("s_cselect_b64 SCC0 hi", 0x4444_4444),
    ("s_cselect_b64 SCC0 preserved", 0x5CC0_001B),
    ("s_cselect_b64 -1 lo", 0xFFFF_FFFF),
    ("s_cselect_b64 -1 hi", 0xFFFF_FFFF),
    ("s_cselect_b64 -1 SCC0 lo", 0x3333_3333),
    ("s_cselect_b64 -1 SCC0 hi", 0x4444_4444),
];

#[test]
fn the_scc_demo_program_reads_back_its_sentinels() {
    let module = emit("demo", DEMO_WORDS, 2);
    let got = run(&module, &push(&[]), DEMO_EXPECTED.len());
    for ((name, want), got) in DEMO_EXPECTED.iter().zip(got) {
        assert_eq!(got, *want, "{name}: got {got:#010x}, expected {want:#010x}");
    }
}

#[test]
fn s_addk_i32_sets_signed_overflow_scc_for_cselect_and_cbranch() {
    const fn s_addk_i32(sdst: u32, imm: i16) -> u32 {
        0xB780_0000 | (sdst << 16) | (imm as u16 as u32)
    }

    // s[0:1] = BASE, s2 = input value.
    // Case 0: s8 = s2; s_addk_i32 s8, 1 -> cselect + cbranch_scc1
    // Case 1: s9 = s2; s_addk_i32 s9, -1 -> cselect + cbranch_scc0
    // Case 2: s10 = s2; s_addk_i32 s10, -32768 -> cselect
    let mut words = vec![
        0x7E02_0280, // v1 = 0
        0xBE88_0302, // s8 = s2
        s_addk_i32(8, 1),
        0x7E00_0208,
    ];
    words.extend(store(0));
    words.extend([
        0x8516_8081, // s_cselect_b32 s22, 1, 0
        0x7E00_0216,
    ]);
    words.extend(store(4));
    words.extend([
        0xBF85_0002, // s_cbranch_scc1 +2
        0xBE96_0380, // s22 = 0 (fallthrough)
        0xBF82_0001, // s_branch +1
        0xBE96_0381, // s22 = 1 (taken)
        0x7E00_0216,
    ]);
    words.extend(store(8));

    words.extend([
        0xBE89_0302, // s9 = s2
        s_addk_i32(9, -1),
        0x7E00_0209,
    ]);
    words.extend(store(12));
    words.extend([
        0x8516_8081, // s_cselect_b32 s22, 1, 0
        0x7E00_0216,
    ]);
    words.extend(store(16));
    words.extend([
        0xBF84_0002, // s_cbranch_scc0 +2
        0xBE96_0381, // s22 = 1 (fallthrough: SCC==1)
        0xBF82_0001, // s_branch +1
        0xBE96_0380, // s22 = 0 (taken: SCC==0)
        0x7E00_0216,
    ]);
    words.extend(store(20));

    words.extend([
        0xBE8A_0302, // s10 = s2
        s_addk_i32(10, i16::MIN),
        0x7E00_020A,
    ]);
    words.extend(store(24));
    words.extend([
        0x8516_8081, // s_cselect_b32 s22, 1, 0
        0x7E00_0216,
    ]);
    words.extend(store(28));
    words.push(0xBF81_0000);

    let module = emit("addk_i32_scc", &words, 3);

    // 0x7FFF_FFFF: +1 overflows (SCC=1); -1 does not (SCC=0); -32768 does not (SCC=0).
    assert_eq!(
        run(&module, &push(&[0x7FFF_FFFF]), 8),
        vec![0x8000_0000, 1, 1, 0x7FFF_FFFE, 0, 0, 0x7FFF_7FFF, 0]
    );
    // 0x8000_0000: +1 does not (SCC=0); -1 overflows (SCC=1); -32768 overflows (SCC=1).
    assert_eq!(
        run(&module, &push(&[0x8000_0000]), 8),
        vec![0x8000_0001, 0, 0, 0x7FFF_FFFF, 1, 1, 0x7FFF_8000, 1]
    );
    // -1: +1 = 0 (SCC=0, unsigned carry only, NOT signed overflow!); -1 = -2 (SCC=0); -32768 = -32769 (SCC=0).
    assert_eq!(
        run(&module, &push(&[u32::MAX]), 8),
        vec![0, 0, 0, (-2i32) as u32, 0, 0, (-32769i32) as u32, 0]
    );
}

#[test]
fn s_cmpk_and_bitcmp_set_scc() {
    let sopk = |op: u32, src0: u32, imm: i16| -> u32 {
        (0b1011 << 28) | (op << 23) | (src0 << 16) | (u16::from_le_bytes(imm.to_le_bytes()) as u32)
    };
    let sopc = |op: u32, src0: u32, src1: u32| -> u32 {
        (0b1011_1111_0 << 23) | (op << 16) | (src1 << 8) | src0
    };
    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0 (store offset)
    let push_scc = |words: &mut Vec<u32>, inst: u32, idx: u32| {
        words.push(inst);
        words.extend([
            0x8516_8081, // s_cselect_b32 s22, 1, 0
            0x7E00_0216, // v_mov_b32 v0, s22
        ]);
        words.extend(store(4 * idx));
    };
    // Test all 6 i32 s_cmpk (imm = -1 = 0xFFFF) vs all 6 u32 s_cmpk (imm = 65535 = 0xFFFF) on s2.
    for (idx, op) in (0x03..=0x0E).enumerate() {
        push_scc(&mut words, sopk(op, 2, -1), idx as u32);
    }
    // 12: s_bitcmp0_b32 s2, s3 (SOPC 0x0C)
    push_scc(&mut words, sopc(0x0C, 2, 3), 12);
    // 13: s_bitcmp1_b32 s2, s3 (SOPC 0x0D)
    push_scc(&mut words, sopc(0x0D, 2, 3), 13);
    // 14: s_bitcmp1_b32 followed by s_cbranch_scc0
    words.extend([
        sopc(0x0D, 2, 3),
        0xBF84_0002, // s_cbranch_scc0 +2
        0xBE96_0381, // s22 = 1
        0xBF82_0001, // s_branch +1
        0xBE96_0380, // s22 = 0
        0x7E00_0216, // v0 = s22
    ]);
    words.extend(store(4 * 14));
    words.push(0xBF81_0000);

    let module = emit("s_cmpk_bitcmp", &words, 4);

    // s2 = -1 (u32::MAX), s3 = 31 -> i32 cmp with -1: eq=1,lg=0,gt=0,ge=1,lt=0,le=1;
    // u32 cmp with 65535: eq=0,lg=1,gt=1,ge=1,lt=0,le=0; bit 31 is 1 -> bitcmp0=0, bitcmp1=1.
    assert_eq!(
        run(&module, &push(&[u32::MAX, 31]), 15),
        vec![1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]
    );
    // s2 = 65535, s3 = 32 (masks to bit 0 -> 1); vs 65535: i32 gt=1, ge=1, lg=1; u32 eq=1, ge=1, le=1.
    assert_eq!(
        run(&module, &push(&[65535, 32]), 15),
        vec![0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1]
    );
    // s2 = -2 (0xFFFF_FFFE), s3 = 32 (masks to bit 0 -> 0): bitcmp0=1, bitcmp1=0.
    assert_eq!(
        run(&module, &push(&[(-2i32) as u32, 32]), 15),
        vec![0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0]
    );
}

#[test]
fn rdna2_scalar_alu_sweep_and_scc() {
    let sop1 = |op: u32, sdst: u32, src0: u32| -> u32 {
        (0b1011_1110_1 << 23) | (sdst << 16) | (op << 8) | src0
    };
    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0 (store offset)
    let push_val_scc = |words: &mut Vec<u32>, inst: u32, idx: u32| {
        words.push(inst);
        words.push(0x7E00_0208); // v0 = s8
        words.extend(store(4 * idx));
        words.extend([
            0x8516_8081, // s_cselect_b32 s22, 1, 0
            0x7E00_0216, // v0 = s22
        ]);
        words.extend(store(4 * (idx + 1)));
    };
    let push_val_only = |words: &mut Vec<u32>, inst: u32, idx: u32| {
        words.push(inst);
        words.push(0x7E00_0208); // v0 = s8
        words.extend(store(4 * idx));
    };

    // 0,1: s_andn2_b32 (0x14)
    push_val_scc(&mut words, sop2(0x14, 8, 2, 3), 0);
    // 2,3: s_orn2_b32 (0x16)
    push_val_scc(&mut words, sop2(0x16, 8, 2, 3), 2);
    // 4,5: s_nand_b32 (0x18)
    push_val_scc(&mut words, sop2(0x18, 8, 2, 3), 4);
    // 6,7: s_nor_b32 (0x1A)
    push_val_scc(&mut words, sop2(0x1A, 8, 2, 3), 6);
    // 8,9: s_xnor_b32 (0x1C)
    push_val_scc(&mut words, sop2(0x1C, 8, 2, 3), 8);
    // 10,11: s_min_u32 (0x07)
    push_val_scc(&mut words, sop2(0x07, 8, 2, 3), 10);
    // 12,13: s_max_u32 (0x09)
    push_val_scc(&mut words, sop2(0x09, 8, 2, 3), 12);
    // 14,15: s_bfe_u32 (0x27)
    push_val_scc(&mut words, sop2(0x27, 8, 2, 3), 14);
    // 16,17: s_bfe_i32 (0x28)
    push_val_scc(&mut words, sop2(0x28, 8, 2, 3), 16);
    // 18,19: s_bcnt1_i32_b32 (SOP1 0x0F)
    push_val_scc(&mut words, sop1(0x0F, 8, 2), 18);
    // 20,21..26,27: s_lshl1..4_add_u32 (0x2E..0x31)
    push_val_scc(&mut words, sop2(0x2E, 8, 2, 3), 20);
    push_val_scc(&mut words, sop2(0x2F, 8, 2, 3), 22);
    push_val_scc(&mut words, sop2(0x30, 8, 2, 3), 24);
    push_val_scc(&mut words, sop2(0x31, 8, 2, 3), 26);
    // 28: s_bfm_b32 (0x24)
    push_val_only(&mut words, sop2(0x24, 8, 2, 3), 28);
    // 29: s_brev_b32 (SOP1 0x0B)
    push_val_only(&mut words, sop1(0x0B, 8, 2), 29);
    // 30: s_flbit_i32_b32 (SOP1 0x15)
    push_val_only(&mut words, sop1(0x15, 8, 2), 30);
    // 31: s_ff1_i32_b32 (SOP1 0x13)
    push_val_only(&mut words, sop1(0x13, 8, 2), 31);
    // 32: s_mul_hi_u32 (0x35)
    push_val_only(&mut words, sop2(0x35, 8, 2, 3), 32);
    // 33: s_mul_hi_i32 (0x36)
    push_val_only(&mut words, sop2(0x36, 8, 2, 3), 33);
    // 34: s_bitset0_b32 s8, s3 (SOP1 0x1B) after s_mov_b32 s8, s2
    words.push(0xBE88_0302);
    push_val_only(&mut words, sop1(0x1B, 8, 3), 34);
    // 35: s_bitset1_b32 s8, s3 (SOP1 0x1D) after s_mov_b32 s8, s2
    words.push(0xBE88_0302);
    push_val_only(&mut words, sop1(0x1D, 8, 3), 35);
    words.push(0xBF81_0000);

    let module = emit("rdna2_scalar_sweep", &words, 4);

    // Case 1: s2 = 0x8000_000F, s3 = 0x0004_001F ->
    // bfe offset=31, width=4: u32 gives 1 (SCC=1), i32 gives -1 (SCC=1);
    // bitset0/1 touch bit 31!
    let a = 0x8000_000Fu32;
    let b = 0x0004_001Fu32;
    assert_eq!(
        run(&module, &push(&[a, b]), 36),
        vec![
            a & !b,
            1,
            a | !b,
            1,
            !(a & b),
            1,
            !(a | b),
            1,
            !(a ^ b),
            1,
            b,
            0, // min_u32(a, b) = b, scc = (a < b) = 0
            a,
            1, // max_u32(a, b) = a, scc = (a > b) = 1
            1,
            1, // bfe_u32
            u32::MAX,
            1, // bfe_i32
            a.count_ones(),
            1,
            ((u64::from(a) << 1) + u64::from(b)) as u32,
            1, // shift overflows -> scc=1
            ((u64::from(a) << 2) + u64::from(b)) as u32,
            1,
            ((u64::from(a) << 3) + u64::from(b)) as u32,
            1,
            ((u64::from(a) << 4) + u64::from(b)) as u32,
            1,
            ((1u32 << (a & 31)) - 1) << (b & 31),
            a.reverse_bits(),
            0, // flbit_i32_b32(0x8000_000F) = 0
            0, // ff1_i32_b32(0x8000_000F) = 0
            ((u64::from(a) * u64::from(b)) >> 32) as u32,
            ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
            a & !(1u32 << (b & 31)),
            a | (1u32 << (b & 31)),
        ]
    );

    // Case 2: equal operands & zero results & bfe width=0 & lshl_add without vs with wrap.
    let c = 0x2000_0000u32;
    assert_eq!(
        run(&module, &push(&[c, c]), 36),
        vec![
            0,
            0, // andn2(c, c) == 0 -> scc=0
            u32::MAX,
            1, // orn2(c, c) == -1 -> scc=1
            !c,
            1, // nand(c, c)
            !c,
            1, // nor(c, c)
            u32::MAX,
            1, // xnor(c, c)
            c,
            0, // min_u32(c, c) equal -> scc=0
            c,
            0, // max_u32(c, c) equal -> scc=0
            0,
            0, // bfe_u32 width=0 -> 0, scc=0
            0,
            0, // bfe_i32 width=0 -> 0, scc=0
            1,
            1, // bcnt1(0x2000_0000) == 1, scc=1
            (c << 1).wrapping_add(c),
            0, // 0x4000_0000 + 0x2000_0000 = 0x6000_0000 -> scc=0
            (c << 2).wrapping_add(c),
            0, // 0x8000_0000 + 0x2000_0000 = 0xA000_0000 -> scc=0
            (c << 3).wrapping_add(c),
            1, // c<<3 overflows -> scc=1
            (c << 4).wrapping_add(c),
            1, // c<<4 overflows -> scc=1
            0, // bfm width=0 -> 0
            c.reverse_bits(),
            2,  // flbit(0x2000_0000) = 2
            29, // ff1(0x2000_0000) = 29
            ((u64::from(c) * u64::from(c)) >> 32) as u32,
            ((i64::from(c as i32) * i64::from(c as i32)) >> 32) as u32,
            c & !1,
            c | 1,
        ]
    );
}

#[test]
fn scc_sweep_demo_program_emits_and_matches() {
    // Mirrors the RDNA2 scalar sweep dispatch in `crates/gantry-host/src/bin/scc.rs`.
    let sop1 = |op: u32, sdst: u32, src0: u32| -> u32 {
        (0b1011_1110_1 << 23) | (sdst << 16) | (op << 8) | src0
    };
    let sopk = |op: u32, src0: u32, imm: i16| -> u32 {
        (0b1011 << 28) | (op << 23) | (src0 << 16) | (u16::from_le_bytes(imm.to_le_bytes()) as u32)
    };
    let sopc = |op: u32, src0: u32, src1: u32| -> u32 {
        (0b1011_1111_0 << 23) | (op << 16) | (src1 << 8) | src0
    };
    let mov_lit = |w: &mut Vec<u32>, sreg: u32, lit: u32| {
        w.extend([(0b1011_1110_1 << 23) | (sreg << 16) | (3 << 8) | 0xFF, lit]);
    };
    let store_s = |w: &mut Vec<u32>, sreg: u32, idx: u32| {
        w.extend([
            0x7E00_0200 | sreg,
            0x7E02_02FF,
            4 * idx,
            0xDC70_8000,
            0x0000_0001,
        ]);
    };
    let store_scc = |w: &mut Vec<u32>, idx: u32| {
        w.push(0x8516_8081);
        store_s(w, 22, idx);
    };

    let mut w = Vec::new();
    let a = 0x8000_000Fu32;
    let b = 0x0004_001Fu32;
    mov_lit(&mut w, 2, a);
    mov_lit(&mut w, 3, b);

    mov_lit(&mut w, 4, u32::MAX);
    mov_lit(&mut w, 5, 31);
    for (idx, op) in (0x03..=0x0E).enumerate() {
        w.push(sopk(op, 4, -1));
        store_scc(&mut w, idx as u32);
    }
    w.push(sopc(0x0C, 4, 5));
    store_scc(&mut w, 12);
    w.push(sopc(0x0D, 4, 5));
    store_scc(&mut w, 13);

    let mut next_idx = 14u32;
    for op in [0x14u32, 0x16, 0x18, 0x1A, 0x1C, 0x07, 0x09, 0x27, 0x28] {
        w.push(sop2(op, 8, 2, 3));
        store_s(&mut w, 8, next_idx);
        store_scc(&mut w, next_idx + 1);
        next_idx += 2;
    }
    w.push(sop1(0x0F, 8, 2));
    store_s(&mut w, 8, next_idx);
    store_scc(&mut w, next_idx + 1);
    next_idx += 2;
    for op in 0x2Eu32..=0x31 {
        w.push(sop2(op, 8, 2, 3));
        store_s(&mut w, 8, next_idx);
        store_scc(&mut w, next_idx + 1);
        next_idx += 2;
    }
    w.push(sop2(0x24, 8, 2, 3));
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    for op in [0x0Bu32, 0x15, 0x13] {
        w.push(sop1(op, 8, 2));
        store_s(&mut w, 8, next_idx);
        next_idx += 1;
    }
    w.push(sop2(0x35, 8, 2, 3));
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(sop2(0x36, 8, 2, 3));
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(0xBE88_0302);
    w.push(sop1(0x1B, 8, 3));
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(0xBE88_0302);
    w.push(sop1(0x1D, 8, 3));
    store_s(&mut w, 8, next_idx);
    w.push(0xBF81_0000);

    let module = emit("scc_sweep", &w, 2);
    assert_eq!(
        run(&module, &push(&[]), 50),
        vec![
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            1,
            1,
            1,
            0,
            0,
            0,
            1,
            a & !b,
            1,
            a | !b,
            1,
            !(a & b),
            1,
            !(a | b),
            1,
            !(a ^ b),
            1,
            b,
            0,
            a,
            1,
            1,
            1,
            u32::MAX,
            1,
            a.count_ones(),
            1,
            ((u64::from(a) << 1) + u64::from(b)) as u32,
            1,
            ((u64::from(a) << 2) + u64::from(b)) as u32,
            1,
            ((u64::from(a) << 3) + u64::from(b)) as u32,
            1,
            ((u64::from(a) << 4) + u64::from(b)) as u32,
            1,
            ((1u32 << (a & 31)) - 1) << (b & 31),
            a.reverse_bits(),
            0,
            0,
            ((u64::from(a) * u64::from(b)) >> 32) as u32,
            ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
            a & !(1u32 << (b & 31)),
            a | (1u32 << (b & 31)),
        ]
    );
}

/// Mirror of `gantry-host`'s `bin/scc.rs::run_exec_int` (#491); change both.
#[test]
fn demo_exec_int_scc_matches_hardware() {
    const EXEC_LO: u32 = 126;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | vdst << 17 | op << 9 | src0;
    let mut w = vec![
        vop1(1, 2, 256),            // bind v0 as input
        vop1(1, 1, 128),            // v1 = 0
        sop1(0x03, 15, EXEC_LO),    // s15 = full wave exec_lo
        sop1(0x03, 4, 255),         // s4 = 0x7FFF_FFFF
        0x7FFF_FFFF,
        sop1(0x03, 5, 255),         // s5 = 0x8000_0000
        0x8000_0000,
    ];
    let ops = [
        sop2(0x18, EXEC_LO, 193, 193),      // s_nand_b32(-1, -1) -> 0
        sop2(0x18, EXEC_LO, 194, 193),      // s_nand_b32(-2, -1) -> 1
        sop2(0x1A, EXEC_LO, 128, 129),      // s_nor_b32(0, 1) -> !=0
        sop2(0x1A, EXEC_LO, 193, 128),      // s_nor_b32(-1, 0) -> 0
        sop2(0x1C, EXEC_LO, 133, 198),      // s_xnor_b32(5, -6) -> 0
        sop2(0x1C, EXEC_LO, 133, 133),      // s_xnor_b32(5, 5) -> -1
        sop2(0x1E, EXEC_LO, 130, 128 + 31), // s_lshl_b32(2, 31) -> 0
        sop2(0x1E, EXEC_LO, 129, 128 + 31), // s_lshl_b32(1, 31) -> !=0
        sop2(0x20, EXEC_LO, 129, 129),      // s_lshr_b32(1, 1) -> 0
        sop2(0x20, EXEC_LO, 130, 129),      // s_lshr_b32(2, 1) -> 1
        sop2(0x22, EXEC_LO, 4, 128 + 31),   // s_ashr_i32(0x7FFF_FFFF, 31) -> 0
        sop2(0x22, EXEC_LO, 5, 128 + 31),   // s_ashr_i32(0x8000_0000, 31) -> -1
    ];
    let mut next_idx = 0u32;
    let push_scc = |w: &mut Vec<u32>, idx: u32| {
        w.push(sop2(0x0A, 7, 129, 128));
        w.push(sop1(0x03, EXEC_LO, 15));
        w.push(vop1(1, 0, 7));
        w.extend(store(4 * idx));
    };
    for op in ops {
        w.push(op);
        push_scc(&mut w, next_idx);
        next_idx += 1;
    }
    for (op, arg) in [(0x46u32, 129u32), (0x46, 130), (0x47, 131)] {
        w.push(sop1(0x03, EXEC_LO, 129));
        w.push(sop1(op, 6, arg));
        push_scc(&mut w, next_idx);
        next_idx += 1;
    }
    w.push(0xBF81_0000);

    let prog = build(&w);
    let m = emit_compute(&prog, &super::thread_id_io(&prog), 2, [32, 1, 1]).expect("scc_exec_int");
    super::dump_module("scc_demo_exec_int", &m.words);
    assert_eq!(m.required_subgroup_size, Some(32));
    let mut mem = std::collections::BTreeMap::new();
    super::eval_spirv_wave(&m.words, &push(&[]), 32, &mut mem);
    let expected: [u32; 15] = [0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1];
    let got: Vec<u32> = (0..expected.len())
        .map(|i| mem[&(BASE + 4 * i as u64)])
        .collect();
    assert_eq!(got, expected);
}
