//! RFC 0008 `RootBlock`, `SgprBinding`, and `emit_compute_root` tests.

use super::*;
use std::collections::HashMap;

pub(super) const fn s_mov_const(sdst: u32, code: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | code
}

pub(super) const fn s_mov_sgpr(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | ssrc
}

pub(super) const fn s_mov_lit(sdst: u32, lit: u32) -> [u32; 2] {
    [0xBE80_03FF | (sdst << 16), lit]
}

pub(super) const fn s_load(op: u32, sdata: u32, sbase: u32, offset: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        ((crate::gfx10::NULL as u32) << 25) | ((offset as u32) & 0x001F_FFFF),
    ]
}

pub(super) const fn s_load_soffset(op: u32, sdata: u32, sbase: u32, soffset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        soffset << 25,
    ]
}

const fn s_buffer_load(op: u32, sdata: u32, sbase: u32, offset: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        ((crate::gfx10::NULL as u32) << 25) | ((offset as u32) & 0x001F_FFFF),
    ]
}

pub(super) const fn v_mov_sgpr(vdst: u32, ssrc: u32) -> u32 {
    0x7E00_0200 | (vdst << 17) | ssrc
}

pub(super) const fn v_mov_const(vdst: u32, code: u32) -> u32 {
    0x7E00_0200 | (vdst << 17) | code
}

pub(super) const fn global_store(vaddr: u32, vdata: u32, saddr: u32, offset: u32) -> [u32; 2] {
    [
        0xDC70_8000 | (offset & 0xFFF),
        (saddr << 16) | (vdata << 8) | vaddr,
    ]
}

fn input_reg(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, value)| *value)
        .unwrap_or_else(|| panic!("missing input {reg:?}"))
}

pub(super) fn root_refusal(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
) -> &'static str {
    match emit_compute_root(program, io, root, bindings, [1, 1, 1], 0) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected Unsupported refusal, got {other:?}"),
        Ok(_) => panic!("expected refusal, got module"),
    }
}

/// Minimal SPIR-V interpreter supporting RFC 0008 typed `PushConstant`
/// structs (`u32`, `uvec2`, `uvec4` with `OpMemberDecorate Offset`), physical
/// storage loads/stores, `WorkgroupId`/`LocalInvocationId`, and RFC 0005 image
/// fetch/sample/store.
pub(super) mod root_interp {
    use std::collections::HashMap;

    #[derive(Clone, Debug)]
    enum Val {
        Bits(u64, u32),
        Bool(bool),
        Comp(Vec<Val>),
        Ptr(Ptr),
        Image(u32, u32),
        Sampler(u32),
        SampledImage(u32, u32),
    }

    impl Val {
        fn u32(&self) -> u32 {
            match *self {
                Val::Bits(v, 32) => v as u32,
                _ => panic!("expected u32, got {self:?}"),
            }
        }

        fn u64(&self) -> u64 {
            match *self {
                Val::Bits(v, 64) => v,
                _ => panic!("expected u64, got {self:?}"),
            }
        }

        fn f32(&self) -> f32 {
            match *self {
                Val::Bits(v, 32) => f32::from_bits(v as u32),
                _ => panic!("expected f32, got {self:?}"),
            }
        }

        fn bool(&self) -> bool {
            match *self {
                Val::Bool(b) => b,
                _ => panic!("expected bool, got {self:?}"),
            }
        }
    }

    #[derive(Clone, Debug)]
    enum Ptr {
        Push(Vec<u32>),
        Input(u32),
        Phys(u64),
        ImageElem(u32, u32),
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
        Image(u32, u32),
        Sampler,
        SampledImage(u32),
        RuntimeArray(u32),
        Other,
    }

    #[derive(Default)]
    pub struct Env {
        /// Flat push-constant dwords indexed by `Offset / 4`.
        pub push: Vec<u32>,
        pub local_id: [u32; 3],
        pub group_id: [u32; 3],
        pub memory: HashMap<u64, u32>,
        pub sampled_2d: HashMap<u32, (u32, u32, Vec<[u32; 4]>)>,
        pub sampled_3d: HashMap<u32, (u32, u32, u32, Vec<[u32; 4]>)>,
        pub writes_2d: Vec<(u32, u32, u32, [u32; 4])>,
        pub writes_3d: Vec<(u32, u32, u32, u32, [u32; 4])>,
        pub sampled_reads: Vec<(u32, u32, u32, u32)>,
        /// Every physical address an `OpLoad` dereferenced, in order.
        pub loads: Vec<u64>,
    }

    pub fn run(words: &[u32], env: &mut Env) {
        assert_eq!(words[0], 0x0723_0203);
        let mut insts = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            insts.push((words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
            at += count;
        }

        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut globals: HashMap<u32, Val> = HashMap::new();
        let mut builtins: HashMap<u32, u32> = HashMap::new();
        let mut bindings: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
        let mut functions: HashMap<u32, usize> = HashMap::new();
        let mut push_struct: Option<u32> = None;
        let mut entry = 0u32;

        for (idx, (op, a)) in insts.iter().enumerate() {
            match *op {
                15 => entry = a[1],
                19 => _ = types.insert(a[0], Type::Void),
                20 => _ = types.insert(a[0], Type::Bool),
                21 => _ = types.insert(a[0], Type::Int(a[1])),
                22 => _ = types.insert(a[0], Type::Float),
                23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
                25 => _ = types.insert(a[0], Type::Image(a[2], a[6])),
                26 => _ = types.insert(a[0], Type::Sampler),
                27 => _ = types.insert(a[0], Type::SampledImage(a[1])),
                29 => _ = types.insert(a[0], Type::RuntimeArray(a[1])),
                30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
                32 => _ = types.insert(a[0], Type::Pointer(a[1], a[2])),
                33 => _ = types.insert(a[0], Type::Other),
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
                    let elems: Vec<Val> = a[2..].iter().map(|id| globals[id].clone()).collect();
                    globals.insert(a[1], Val::Comp(elems));
                }
                71 => match a[1] {
                    11 => _ = builtins.insert(a[0], a[2]),
                    33 => _ = bindings.entry(a[0]).or_default().1 = a[2],
                    34 => _ = bindings.entry(a[0]).or_default().0 = a[2],
                    _ => {}
                },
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
                        0 => Val::Ptr(Ptr::ImageElem(bindings[&a[1]].1, u32::MAX)),
                        _ => panic!("unsupported storage class {}", a[2]),
                    };
                    globals.insert(a[1], val);
                }
                54 => _ = functions.insert(a[1], idx),
                _ => {}
            }
        }

        let push_struct = push_struct.expect("push struct");
        exec_fn(
            entry,
            &[],
            &insts,
            &types,
            &globals,
            &builtins,
            &member_offsets,
            push_struct,
            &functions,
            env,
        );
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
        // `OpExecutionMode DenormFlushToZero 32`: float instructions read a
        // denormal as zero, and `OpFMul` also flushes its result.
        let ftz = insts.iter().any(|(op, a)| *op == 16 && a[1] == 4460);
        let flush = |v: f32| {
            if ftz && v.abs() < f32::MIN_POSITIVE {
                0.0f32.copysign(v)
            } else {
                v
            }
        };
        let mut regs = globals.clone();
        let mut pc = start + 1;
        let mut arg_idx = 0;
        while insts[pc].0 == 55 {
            regs.insert(insts[pc].1[1], args[arg_idx].clone());
            arg_idx += 1;
            pc += 1;
        }
        let mut blocks: HashMap<u32, usize> = HashMap::new();
        let mut scan = pc;
        while insts[scan].0 != 56 {
            if insts[scan].0 == 248 {
                blocks.insert(insts[scan].1[0], scan);
            }
            scan += 1;
        }

        let mut prev_block = 0u32;
        let mut cur_block = insts[pc].1[0];
        pc += 1;

        loop {
            let (op, a) = &insts[pc];
            match *op {
                1 => _ = regs.insert(a[1], default_val(&types[&a[0]], types)),
                12 => match a[3] {
                    4 => {
                        let v = regs[&a[4]].u32() & 0x7FFF_FFFF;
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                    38 => {
                        let v = regs[&a[4]].u32().min(regs[&a[5]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                    50 => {
                        let x = flush(regs[&a[4]].f32());
                        let y = flush(regs[&a[5]].f32());
                        let z = flush(regs[&a[6]].f32());
                        let fma = flush(x.mul_add(y, z));
                        regs.insert(a[1], Val::Bits(u64::from(fma.to_bits()), 32));
                    }
                    other => panic!("unsupported GLSL ext inst {other}"),
                },
                57 => {
                    let call_args: Vec<Val> = a[3..].iter().map(|id| regs[id].clone()).collect();
                    let ret = exec_fn(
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
                    );
                    if let Some(v) = ret {
                        regs.insert(a[1], v);
                    }
                }
                61 => {
                    let ptr = match &regs[&a[2]] {
                        Val::Ptr(p) => p.clone(),
                        other => panic!("OpLoad non-pointer {other:?}"),
                    };
                    let val = match ptr {
                        Ptr::Push(path) => {
                            assert_eq!(path.len(), 1);
                            let member = path[0];
                            let byte_offset = member_offsets[&(push_struct, member)];
                            assert_eq!(byte_offset % 4, 0);
                            let dword = (byte_offset / 4) as usize;
                            let Type::Struct(ref members) = types[&push_struct] else {
                                panic!("push struct");
                            };
                            match types[&members[member as usize]] {
                                Type::Int(32) => Val::Bits(u64::from(env.push[dword]), 32),
                                Type::Vector(_, count) => Val::Comp(
                                    (0..count as usize)
                                        .map(|i| Val::Bits(u64::from(env.push[dword + i]), 32))
                                        .collect(),
                                ),
                                ref other => panic!("unexpected push member type {other:?}"),
                            }
                        }
                        Ptr::Input(var) => {
                            let arr = match builtins[&var] {
                                26 => env.group_id,
                                27 => env.local_id,
                                b => panic!("unsupported builtin {b}"),
                            };
                            Val::Comp(arr.iter().map(|&c| Val::Bits(u64::from(c), 32)).collect())
                        }
                        Ptr::Phys(addr) => match types[&a[0]] {
                            Type::Vector(_, count) => Val::Comp(
                                (0..count as usize)
                                    .map(|i| {
                                        let at = addr + 4 * i as u64;
                                        env.loads.push(at);
                                        Val::Bits(u64::from(*env.memory.get(&at).unwrap_or(&0)), 32)
                                    })
                                    .collect(),
                            ),
                            _ => {
                                env.loads.push(addr);
                                Val::Bits(u64::from(*env.memory.get(&addr).unwrap_or(&0)), 32)
                            }
                        },
                        Ptr::ImageElem(binding, slot) => match binding {
                            0 => Val::Image(binding, slot),
                            1 => Val::Sampler(slot),
                            2 => {
                                assert_ne!(slot, 0, "storage slot 0 must never be loaded!");
                                Val::Image(binding, slot)
                            }
                            other => panic!("unexpected binding {other}"),
                        },
                    };
                    regs.insert(a[1], val);
                }
                62 => {
                    let Val::Ptr(Ptr::Phys(addr)) = regs[&a[0]] else {
                        panic!("OpStore non-phys");
                    };
                    env.memory.insert(addr, regs[&a[1]].u32());
                }
                65 => {
                    let base = match &regs[&a[2]] {
                        Val::Ptr(p) => p.clone(),
                        other => panic!("OpAccessChain non-ptr {other:?}"),
                    };
                    let idx = regs[&a[3]].u32();
                    let ptr = match base {
                        Ptr::Push(mut path) => {
                            path.push(idx);
                            Ptr::Push(path)
                        }
                        Ptr::ImageElem(binding, _) => {
                            if binding == 2 {
                                assert_ne!(idx, 0, "storage slot 0 must never be indexed!");
                            }
                            Ptr::ImageElem(binding, idx)
                        }
                        _ => panic!("unsupported OpAccessChain base {base:?}"),
                    };
                    regs.insert(a[1], Val::Ptr(ptr));
                }
                80 => {
                    let comps: Vec<Val> = a[2..].iter().map(|id| regs[id].clone()).collect();
                    regs.insert(a[1], Val::Comp(comps));
                }
                81 => {
                    let Val::Comp(ref comps) = regs[&a[2]] else {
                        panic!("OpCompositeExtract non-comp");
                    };
                    regs.insert(a[1], comps[a[3] as usize].clone());
                }
                83 => _ = regs.insert(a[1], regs[&a[2]].clone()),
                86 => {
                    let Val::Image(_, img_slot) = regs[&a[2]] else {
                        panic!("OpSampledImage image");
                    };
                    let Val::Sampler(samp_slot) = regs[&a[3]] else {
                        panic!("OpSampledImage sampler");
                    };
                    regs.insert(a[1], Val::SampledImage(img_slot, samp_slot));
                }
                88 => {
                    let Val::SampledImage(img_slot, samp_slot) = regs[&a[2]] else {
                        panic!("OpImageSampleExplicitLod sampled image");
                    };
                    let Val::Comp(ref coords) = regs[&a[3]] else {
                        panic!("OpImageSampleExplicitLod coord");
                    };
                    let t = match coords.len() {
                        2 => {
                            let (w, h, texels) = &env.sampled_2d[&img_slot];
                            let u = coords[0].f32();
                            let v = coords[1].f32();
                            let x = ((u * *w as f32).floor() as i32).clamp(0, *w as i32 - 1) as u32;
                            let y = ((v * *h as f32).floor() as i32).clamp(0, *h as i32 - 1) as u32;
                            env.sampled_reads.push((img_slot, samp_slot, x, y));
                            texels[(y * w + x) as usize]
                        }
                        3 => {
                            let (w, h, d, texels) = &env.sampled_3d[&img_slot];
                            let u = coords[0].f32();
                            let v = coords[1].f32();
                            let w_coord = coords[2].f32();
                            let x = ((u * *w as f32).floor() as i32).clamp(0, *w as i32 - 1) as u32;
                            let y = ((v * *h as f32).floor() as i32).clamp(0, *h as i32 - 1) as u32;
                            let z = ((w_coord * *d as f32).floor() as i32).clamp(0, *d as i32 - 1)
                                as u32;
                            env.sampled_reads.push((img_slot, samp_slot, x, y));
                            texels[((z * h + y) * w + x) as usize]
                        }
                        n => panic!("unexpected OpImageSampleExplicitLod coord len {n}"),
                    };
                    regs.insert(
                        a[1],
                        Val::Comp(t.iter().map(|&b| Val::Bits(u64::from(b), 32)).collect()),
                    );
                }
                95 => {
                    let Val::Image(binding, slot) = regs[&a[2]] else {
                        panic!("OpImageFetch non-image");
                    };
                    assert_eq!(binding, 0);
                    let Val::Comp(ref coords) = regs[&a[3]] else {
                        panic!("OpImageFetch non-vec coord");
                    };
                    let x = coords[0].u32();
                    let y = coords[1].u32();
                    let (w, h, texels) = &env.sampled_2d[&slot];
                    assert!(x < *w && y < *h);
                    let t = texels[(y * w + x) as usize];
                    regs.insert(
                        a[1],
                        Val::Comp(t.iter().map(|&b| Val::Bits(u64::from(b), 32)).collect()),
                    );
                }
                99 => {
                    let Val::Image(binding, slot) = regs[&a[0]] else {
                        panic!("OpImageWrite non-image");
                    };
                    assert_eq!(binding, 2);
                    assert_ne!(slot, 0, "OpImageWrite must never execute on slot 0!");
                    let Val::Comp(ref coords) = regs[&a[1]] else {
                        panic!("OpImageWrite non-vec coord");
                    };
                    let Val::Comp(ref texel) = regs[&a[2]] else {
                        panic!("OpImageWrite non-vec texel");
                    };
                    let data = [
                        texel[0].u32(),
                        texel[1].u32(),
                        texel[2].u32(),
                        texel[3].u32(),
                    ];
                    match coords.len() {
                        2 => env
                            .writes_2d
                            .push((slot, coords[0].u32(), coords[1].u32(), data)),
                        3 => env.writes_3d.push((
                            slot,
                            coords[0].u32(),
                            coords[1].u32(),
                            coords[2].u32(),
                            data,
                        )),
                        n => panic!("unexpected coord len {n}"),
                    }
                }
                112 => {
                    let f = regs[&a[2]].u32() as f32;
                    regs.insert(a[1], Val::Bits(u64::from(f.to_bits()), 32));
                }
                113 => {
                    let Val::Bits(v, _) = regs[&a[2]] else {
                        panic!("OpUConvert non-int");
                    };
                    let width = match types[&a[0]] {
                        Type::Int(w) => w,
                        _ => panic!("OpUConvert dst"),
                    };
                    let masked = if width == 32 { v & 0xFFFF_FFFF } else { v };
                    regs.insert(a[1], Val::Bits(masked, width));
                }
                120 => _ = regs.insert(a[1], Val::Ptr(Ptr::Phys(regs[&a[2]].u64()))),
                124 => match &regs[&a[2]] {
                    Val::Bits(bits, _) => {
                        let width = match types[&a[0]] {
                            Type::Int(w) => w,
                            _ => 32,
                        };
                        regs.insert(a[1], Val::Bits(*bits, width));
                    }
                    Val::Comp(parts) => {
                        regs.insert(a[1], Val::Comp(parts.clone()));
                    }
                    other => panic!("OpBitcast {other:?}"),
                },
                128 => match types[&a[0]] {
                    Type::Int(64) => {
                        let sum = regs[&a[2]].u64().wrapping_add(regs[&a[3]].u64());
                        regs.insert(a[1], Val::Bits(sum, 64));
                    }
                    _ => {
                        let sum = regs[&a[2]].u32().wrapping_add(regs[&a[3]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(sum), 32));
                    }
                },
                129 => {
                    let sum = regs[&a[2]].f32() + regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bits(u64::from(sum.to_bits()), 32));
                }
                130 => match types[&a[0]] {
                    Type::Int(64) => {
                        let diff = regs[&a[2]].u64().wrapping_sub(regs[&a[3]].u64());
                        regs.insert(a[1], Val::Bits(diff, 64));
                    }
                    _ => {
                        let diff = regs[&a[2]].u32().wrapping_sub(regs[&a[3]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(diff), 32));
                    }
                },
                132 => match types[&a[0]] {
                    Type::Int(64) => {
                        let prod = regs[&a[2]].u64().wrapping_mul(regs[&a[3]].u64());
                        regs.insert(a[1], Val::Bits(prod, 64));
                    }
                    _ => {
                        let prod = regs[&a[2]].u32().wrapping_mul(regs[&a[3]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(prod), 32));
                    }
                },
                133 => {
                    let prod = flush(flush(regs[&a[2]].f32()) * flush(regs[&a[3]].f32()));
                    regs.insert(a[1], Val::Bits(u64::from(prod.to_bits()), 32));
                }
                166 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() || regs[&a[3]].bool())),
                167 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() && regs[&a[3]].bool())),
                168 => _ = regs.insert(a[1], Val::Bool(!regs[&a[2]].bool())),
                169 => {
                    let chosen = if regs[&a[2]].bool() {
                        regs[&a[3]].clone()
                    } else {
                        regs[&a[4]].clone()
                    };
                    regs.insert(a[1], chosen);
                }
                170 => {
                    let r = match regs[&a[2]] {
                        Val::Bits(v, 64) => v == regs[&a[3]].u64(),
                        Val::Bits(v, 32) => (v as u32) == regs[&a[3]].u32(),
                        _ => panic!(),
                    };
                    regs.insert(a[1], Val::Bool(r));
                }
                171 => {
                    let r = match regs[&a[2]] {
                        Val::Bits(v, 64) => v != regs[&a[3]].u64(),
                        Val::Bits(v, 32) => (v as u32) != regs[&a[3]].u32(),
                        _ => panic!(),
                    };
                    regs.insert(a[1], Val::Bool(r));
                }
                172 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].u32() > regs[&a[3]].u32())),
                174 => {
                    let r = match regs[&a[2]] {
                        Val::Bits(v, 64) => v >= regs[&a[3]].u64(),
                        Val::Bits(v, 32) => (v as u32) >= regs[&a[3]].u32(),
                        _ => panic!(),
                    };
                    regs.insert(a[1], Val::Bool(r));
                }
                176 => {
                    let r = match regs[&a[2]] {
                        Val::Bits(v, 64) => v < regs[&a[3]].u64(),
                        Val::Bits(v, 32) => (v as u32) < regs[&a[3]].u32(),
                        _ => panic!(),
                    };
                    regs.insert(a[1], Val::Bool(r));
                }
                178 => {
                    let r = match regs[&a[2]] {
                        Val::Bits(v, 64) => v <= regs[&a[3]].u64(),
                        Val::Bits(v, 32) => (v as u32) <= regs[&a[3]].u32(),
                        _ => panic!(),
                    };
                    regs.insert(a[1], Val::Bool(r));
                }
                180 => {
                    let r = flush(regs[&a[2]].f32()) == flush(regs[&a[3]].f32());
                    regs.insert(a[1], Val::Bool(r));
                }
                184 => {
                    let r = regs[&a[2]].f32() < regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(r));
                }
                194 => {
                    let v = regs[&a[2]].u32() >> regs[&a[3]].u32();
                    regs.insert(a[1], Val::Bits(u64::from(v), 32));
                }
                195 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = (regs[&a[2]].u64() as i64).wrapping_shr(regs[&a[3]].u32()) as u64;
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = (regs[&a[2]].u32() as i32).wrapping_shr(regs[&a[3]].u32()) as u32;
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                196 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() << regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() << regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                197 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() | regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() | regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                198 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() ^ regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() ^ regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                199 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() & regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() & regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                245 => {
                    let chosen = a[2..]
                        .chunks_exact(2)
                        .find(|pair| pair[1] == prev_block)
                        .map(|pair| regs[&pair[0]].clone())
                        .expect("phi incoming");
                    regs.insert(a[1], chosen);
                }
                246 | 247 => {}
                248 => {
                    prev_block = cur_block;
                    cur_block = a[0];
                }
                249 => {
                    prev_block = cur_block;
                    cur_block = a[0];
                    pc = blocks[&cur_block];
                }
                250 => {
                    let target = if regs[&a[0]].bool() { a[1] } else { a[2] };
                    prev_block = cur_block;
                    cur_block = target;
                    pc = blocks[&cur_block];
                }
                253 => return None,
                254 => return Some(regs[&a[0]].clone()),
                other => panic!("root_interp: unsupported SPIR-V opcode {other}"),
            }
            pc += 1;
        }
    }
}

#[test]
fn root_block_layout_and_members_match_rfc_0008() {
    let empty = RootBlock::layout(&[], false).expect("empty");
    assert_eq!(empty.fields, Vec::new());
    assert_eq!(empty.sampler_table, None);
    assert_eq!(empty.dwords, 0);
    assert_eq!(empty.members(), vec![(0, RootMember::U32)]);

    let worked = RootBlock::layout(
        &[
            RootShape::Constants(3),
            RootShape::Descriptor,
            RootShape::Table(2),
        ],
        true,
    )
    .expect("worked example");
    assert_eq!(
        worked.fields,
        vec![
            RootField::Constants { at: 0, count: 3 },
            RootField::Descriptor { at: 4 },
            RootField::Table { at: 8, ranges: 2 },
        ]
    );
    assert_eq!(worked.sampler_table, Some(12));
    assert_eq!(worked.dwords, 14);
    assert_eq!(
        worked.members(),
        vec![
            (0, RootMember::U32),
            (4, RootMember::U32),
            (8, RootMember::U32),
            (16, RootMember::UVec4),
            (32, RootMember::UVec2),
            (40, RootMember::UVec2),
            (48, RootMember::UVec2),
        ]
    );

    let padded_table = RootBlock::layout(
        &[
            RootShape::Constants(1),
            RootShape::Table(1),
            RootShape::Constants(1),
            RootShape::Descriptor,
            RootShape::Constants(1),
        ],
        true,
    )
    .expect("padded");
    assert_eq!(
        padded_table.fields,
        vec![
            RootField::Constants { at: 0, count: 1 },
            RootField::Table { at: 2, ranges: 1 },
            RootField::Constants { at: 4, count: 1 },
            RootField::Descriptor { at: 8 },
            RootField::Constants { at: 12, count: 1 },
        ]
    );
    assert_eq!(padded_table.sampler_table, Some(14));
    assert_eq!(padded_table.dwords, 16);
    assert_eq!(
        padded_table.members(),
        vec![
            (0, RootMember::U32),
            (8, RootMember::UVec2),
            (16, RootMember::U32),
            (32, RootMember::UVec4),
            (48, RootMember::U32),
            (56, RootMember::UVec2),
        ]
    );

    assert_eq!(
        RootBlock::layout(&[RootShape::Constants(0)], false),
        Err(ShaderError::Unsupported {
            offset: 0,
            what: "root constants size",
        })
    );
    assert_eq!(
        RootBlock::layout(&[RootShape::Table(0)], false),
        Err(ShaderError::Unsupported {
            offset: 0,
            what: "empty descriptor table",
        })
    );
}

#[test]
fn emit_compute_root_constants_descriptor_and_table_pair() {
    // s0: Constant(field=0, dword=0)
    // s1: Constant(field=0, dword=1)
    // s[4:7]: Descriptor(field=1, dword=0..3) -> s_buffer_load_dwordx4 s[8:11], s[4:7], 0
    // s[2:3]: TableLo/TableHi(field=2, range=0) -> s_load_dwordx4 s[12:15], s[2:3], 0
    // s[16:17]: TableLo/TableHi(field=2, range=1) -> global_store_dword out buffer
    let words = [
        s_buffer_load(0x0A, 8, 4, 0)[0],
        s_buffer_load(0x0A, 8, 4, 0)[1],
        s_load(0x02, 12, 2, 0)[0],
        s_load(0x02, 12, 2, 0)[1],
        v_mov_const(0, 128), // v0 = 0
        v_mov_sgpr(1, 0),    // c0
        global_store(0, 1, 16, 0)[0],
        global_store(0, 1, 16, 0)[1],
        v_mov_sgpr(1, 1), // c1
        global_store(0, 1, 16, 4)[0],
        global_store(0, 1, 16, 4)[1],
        v_mov_sgpr(1, 8), // cbv[0]
        global_store(0, 1, 16, 8)[0],
        global_store(0, 1, 16, 8)[1],
        v_mov_sgpr(1, 12), // table0[0]
        global_store(0, 1, 16, 12)[0],
        global_store(0, 1, 16, 12)[1],
        v_mov_sgpr(1, 15), // table0[3]
        global_store(0, 1, 16, 16)[0],
        global_store(0, 1, 16, 16)[1],
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let root = RootBlock::layout(
        &[
            RootShape::Constants(2),
            RootShape::Descriptor,
            RootShape::Table(2),
        ],
        false,
    )
    .unwrap();
    let compute_root = ComputeRoot {
        block: &root,
        bindings: &[
            (0, SgprBinding::Constant { field: 0, dword: 0 }),
            (1, SgprBinding::Constant { field: 0, dword: 1 }),
            (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, SgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, SgprBinding::Descriptor { field: 1, dword: 3 }),
            (2, SgprBinding::TableLo { field: 2, range: 0 }),
            (3, SgprBinding::TableHi { field: 2, range: 0 }),
            (16, SgprBinding::TableLo { field: 2, range: 1 }),
            (17, SgprBinding::TableHi { field: 2, range: 1 }),
            // Bound-but-unused SGPR must be accepted cleanly.
            (18, SgprBinding::Constant { field: 0, dword: 0 }),
        ],
    };
    let module = emit_compute_root(
        &program,
        &no_io(),
        compute_root.block,
        compute_root.bindings,
        [1, 1, 1],
        0,
    )
    .expect("emit");
    dump_module("root_const_desc_table_pair", &module.words);

    let mut memory = HashMap::new();
    // Root descriptor V# points at 0x2000, size 16 bytes.
    memory.insert(0x2000, 0xCAFE_0001);
    // Table range 0 points at 0x3000.
    memory.insert(0x3000, 0xBEEF_1000);
    memory.insert(0x300C, 0xBEEF_1003);
    // Push layout:
    // dwords 0..2: constants (0x11, 0x22)
    // dwords 2..4: padding
    // dwords 4..8: V# (0x2000, 0, 16, 0)
    // dwords 8..10: table range 0 (0x3000, 0)
    // dwords 10..12: table range 1 (0x4000, 0) -> output buffer
    let mut env = root_interp::Env {
        push: vec![0x11, 0x22, 0, 0, 0x2000, 0, 16, 0, 0x3000, 0, 0x4000, 0],
        memory,
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x4000], 0x11);
    assert_eq!(env.memory[&0x4004], 0x22);
    assert_eq!(env.memory[&0x4008], 0xCAFE_0001);
    assert_eq!(env.memory[&0x400C], 0xBEEF_1000);
    assert_eq!(env.memory[&0x4010], 0xBEEF_1003);
}

#[test]
fn emit_compute_root_table_ptr32_loads_and_stores_textures() {
    // s0: Constant(field=0, dword=0) -> 2D write value multiplier / tag
    // s1: TablePtr32(field=1, range=0) -> SRV & UAV T# table (odd SGPR, copied to s10)
    // s2: TablePtr32(field=1, range=1) -> CBV V# table (copied to s12 with nonzero high word 0x1234_5678)
    // s[3..5]: GroupId(0..2)
    // v[0..2]: ThreadIdInGroup(0..2)
    //
    // Shader:
    //   s_mov_b32 s10, s1
    //   s_mov_b32 s11, 0
    //   s_load_dwordx8 s[16:23], s[10:11], null       ; 2D SRV T#
    //   s_load_dwordx8 s[24:31], s[10:11], 32         ; 2D UAV T#
    //   s_load_dwordx8 s[32:39], s[10:11], 64         ; 3D UAV T#
    //   s_mov_b32 s12, s2
    //   s_mov_b32 s13, 0x1234_5678                    ; nonzero constant high word (ignored!)
    //   s_load_dwordx4 s[40:43], s[12:13], null       ; CBV V#
    //   s_buffer_load_dwordx16 s[48:63], s[40:43], null
    //   pack a16 coords (y << 16) | x in v6, z in v7
    //   image_load v[8:11], v6, s[16:23] dmask:0xf dim:2D unorm:1 a16:1
    //   v_add_f32 v11, v11, s48                       ; add cbv[0]
    //   v_add_f32 v11, v11, s0                        ; add push constant c0
    //   image_store v[8:11], v[3:4], s[24:31] dmask:0xf dim:2D unorm:1
    //   image_store v[8:11], v[6:7], s[32:39] dmask:0xf dim:3D unorm:1 a16:1
    //   s_endpgm
    let lit_hi = s_mov_lit(13, 0x1234_5678);
    let words = [
        s_mov_sgpr(10, 1),
        s_mov_const(11, 128),
        s_load(0x03, 16, 10, 0)[0],
        s_load(0x03, 16, 10, 0)[1],
        s_load(0x03, 24, 10, 32)[0],
        s_load(0x03, 24, 10, 32)[1],
        s_load(0x03, 32, 10, 64)[0],
        s_load(0x03, 32, 10, 64)[1],
        s_mov_sgpr(12, 2),
        lit_hi[0],
        lit_hi[1],
        s_load(0x02, 40, 12, 0)[0],
        s_load(0x02, 40, 12, 0)[1],
        s_buffer_load(0x0C, 48, 40, 0)[0],
        s_buffer_load(0x0C, 48, 40, 0)[1],
        // x = (s3 << 1) | v0 -> v3; y = (s4 << 1) | v1 -> v4; z = (s5 << 1) | v2 -> v5
        0x7E06_0203, // v_mov_b32 v3, s3
        0x3406_0681, // v_lshlrev_b32 v3, 1, v3
        0x3806_0103, // v_or_b32 v3, v3, v0
        0x7E08_0204, // v_mov_b32 v4, s4
        0x3408_0881, // v_lshlrev_b32 v4, 1, v4
        0x3808_0304, // v_or_b32 v4, v4, v1
        0x7E0A_0205, // v_mov_b32 v5, s5
        0x340A_0A81, // v_lshlrev_b32 v5, 1, v5
        0x380A_0505, // v_or_b32 v5, v5, v2
        0x340C_0890, // v_lshlrev_b32 v6, 16, v4
        0x380C_0706, // v_or_b32 v6, v6, v3
        0x7E0E_0305, // v_mov_b32 v7, v5
        0xF000_1F08, // image_load v[8:11], v6, s[16:23] dmask:0xf dim:2D unorm:1 a16:1
        0x4004_0806,
        0x0616_1630, // v_add_f32 v11, s48, v11
        0x0616_1600, // v_add_f32 v11, s0, v11
        0x0614_143F, // v_add_f32 v10, s63, v10 (reads 16th dword of s_buffer_load_dwordx16!)
        0xF020_1F08, // image_store v[8:11], v[3:4], s[24:31] dmask:0xf dim:2D unorm:1
        0x0006_0803,
        0xF020_1F10, // image_store v[8:11], v[6:7], s[32:39] dmask:0xf dim:3D unorm:1 a16:1
        0x4008_0806,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_reg(&program, Reg::V(0)),
                crate::io::Input::ThreadIdInGroup(0),
            ),
            (
                input_reg(&program, Reg::V(1)),
                crate::io::Input::ThreadIdInGroup(1),
            ),
            (
                input_reg(&program, Reg::V(2)),
                crate::io::Input::ThreadIdInGroup(2),
            ),
            (input_reg(&program, Reg::S(3)), crate::io::Input::GroupId(0)),
            (input_reg(&program, Reg::S(4)), crate::io::Input::GroupId(1)),
            (input_reg(&program, Reg::S(5)), crate::io::Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1), RootShape::Table(2)], false).unwrap();
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (2, SgprBinding::TablePtr32 { field: 1, range: 1 }),
    ];
    let module = emit_compute_root(&program, &io, &root, &bindings, [2, 2, 2], 0).expect("emit");
    dump_module("root_table_ptr32_textures", &module.words);

    let mut memory = HashMap::new();
    // Table 0 at 0x1_0000_1000 (high word 1, proving constant 0 in s11 is ignored!).
    let t0 = 0x0000_0001_0000_1000u64;
    memory.insert(t0, 1);
    memory.insert(t0 + 4, 3 << 30);
    memory.insert(t0 + 8, 3 << 14);
    memory.insert(t0 + 12, 0x9000_0FAC);
    memory.insert(t0 + 32, 2);
    memory.insert(t0 + 44, 0x9000_0FAC);
    memory.insert(t0 + 64, 3);
    memory.insert(t0 + 76, 0xA000_0FAC);
    // Table 1 at 0x0000_0002_0000_2000 (high word 2, proving 0x1234_5678 in s13 is ignored!).
    let t1 = 0x0000_0002_0000_2000u64;
    let cbv_addr = 0x0000_0003_0000_3000u64;
    memory.insert(t1, cbv_addr as u32);
    memory.insert(t1 + 4, (cbv_addr >> 32) as u32);
    memory.insert(t1 + 8, 64);
    memory.insert(t1 + 12, 0);
    memory.insert(cbv_addr, 0.25f32.to_bits());
    memory.insert(cbv_addr + 60, 0.5f32.to_bits());

    let mut texels = Vec::new();
    for y in 0..4u32 {
        for x in 0..4u32 {
            texels.push([
                (x as f32).to_bits(),
                (y as f32).to_bits(),
                0.125f32.to_bits(),
                1.0f32.to_bits(),
            ]);
        }
    }
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (4, 4, texels));

    let mut env = root_interp::Env {
        // Push: c0 = 0.5 at dword 0, pad at 1, table0 at 2..3, table1 at 4..5
        push: vec![
            0.5f32.to_bits(),
            0,
            t0 as u32,
            (t0 >> 32) as u32,
            t1 as u32,
            (t1 >> 32) as u32,
        ],
        local_id: [1, 0, 1],
        group_id: [1, 1, 0], // x=3, y=2, z=1
        memory,
        sampled_2d,
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.writes_2d.len(), 1);
    assert_eq!(
        env.writes_2d[0],
        (
            2,
            3,
            2,
            [
                3.0f32.to_bits(),
                2.0f32.to_bits(),
                0.625f32.to_bits(),
                1.75f32.to_bits()
            ]
        )
    );
    assert_eq!(env.writes_3d.len(), 1);
    assert_eq!(
        env.writes_3d[0],
        (
            3,
            3,
            2,
            1,
            [
                3.0f32.to_bits(),
                2.0f32.to_bits(),
                0.625f32.to_bits(),
                1.75f32.to_bits()
            ]
        )
    );
}

#[test]
fn emit_compute_root_sampler_table_and_all_s_load_widths() {
    // Test SamplerTablePtr32 + SamplerTableLo/Hi + s_load_dword (x1) & s_load_dwordx16.
    // s0: SamplerTablePtr32 -> s_mov_b32 s4, s0; s_mov_b32 s5, 0 -> s_load_dwordx4 s[16:19], s[4:5], 0
    // s1: TablePtr32(0, 0) -> s_mov_b32 s6, s1; s_mov_b32 s7, 0 -> s_load_dwordx8 s[8:15], s[6:7], 0
    //                       and s_load_dword s20, s[6:7], 32
    //                       and s_load_dwordx16 s[32:47], s[6:7], 64
    // s[2:3]: TableLo/Hi(0, 1) -> output buffer
    let words = [
        s_mov_sgpr(4, 0),
        s_mov_const(5, 128),
        s_load(0x02, 16, 4, 0)[0], // s_load_dwordx4 s[16:19], s[4:5], null (S#)
        s_load(0x02, 16, 4, 0)[1],
        s_mov_sgpr(6, 1),
        s_mov_const(7, 128),
        s_load(0x03, 8, 6, 0)[0], // s_load_dwordx8 s[8:15], s[6:7], null (T#)
        s_load(0x03, 8, 6, 0)[1],
        s_load(0x00, 20, 6, 32)[0], // s_load_dword s20, s[6:7], 32
        s_load(0x00, 20, 6, 32)[1],
        s_load(0x04, 32, 6, 64)[0], // s_load_dwordx16 s[32:47], s[6:7], 64
        s_load(0x04, 32, 6, 64)[1],
        0x7E00_02F0, // v_mov_b32 v0, 0.5
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF080_0F08, // image_sample v[4:7], v[0:1], s[8:15], s[16:19] dim:2D
        0x0082_0400,
        v_mov_const(0, 128),
        global_store(0, 4, 2, 0)[0], // sampled R
        global_store(0, 4, 2, 0)[1],
        v_mov_sgpr(1, 20),
        global_store(0, 1, 2, 4)[0], // s_load_dword
        global_store(0, 1, 2, 4)[1],
        v_mov_sgpr(1, 47),
        global_store(0, 1, 2, 8)[0], // s_load_dwordx16[15]
        global_store(0, 1, 2, 8)[1],
        v_mov_sgpr(1, 22),
        global_store(0, 1, 2, 12)[0], // SamplerTableLo
        global_store(0, 1, 2, 12)[1],
        v_mov_sgpr(1, 23),
        global_store(0, 1, 2, 16)[0], // SamplerTableHi
        global_store(0, 1, 2, 16)[1],
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Table(2)], true).unwrap();
    let bindings = [
        (0, SgprBinding::SamplerTablePtr32),
        (1, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (2, SgprBinding::TableLo { field: 0, range: 1 }),
        (3, SgprBinding::TableHi { field: 0, range: 1 }),
        (22, SgprBinding::SamplerTableLo),
        (23, SgprBinding::SamplerTableHi),
    ];
    let module =
        emit_compute_root(&program, &no_io(), &root, &bindings, [1, 1, 1], 0).expect("emit");
    dump_module("root_sampler_table_and_sloads", &module.words);

    let mut memory = HashMap::new();
    let sampler_table_addr = 0x0000_0005_0000_5000u64;
    memory.insert(sampler_table_addr, 7); // sampler slot 7
    let t0 = 0x0000_0004_0000_4000u64;
    memory.insert(t0, 3); // image slot 3
    memory.insert(t0 + 12, 0x9000_0FAC);
    memory.insert(t0 + 32, 0xAAAA_0001);
    memory.insert(t0 + 64 + 60, 0xBBBB_0015);
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(3, (2, 2, vec![[0x1111_2222, 0, 0, 0]; 4]));

    let mut env = root_interp::Env {
        push: vec![
            t0 as u32,
            (t0 >> 32) as u32,
            0x6000,
            0,
            sampler_table_addr as u32,
            (sampler_table_addr >> 32) as u32,
        ],
        memory,
        sampled_2d,
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.sampled_reads, vec![(3, 7, 1, 1)]);
    assert_eq!(env.memory[&0x6000], 0x1111_2222);
    assert_eq!(env.memory[&0x6004], 0xAAAA_0001);
    assert_eq!(env.memory[&0x6008], 0xBBBB_0015);
    assert_eq!(env.memory[&0x600C], sampler_table_addr as u32);
    assert_eq!(env.memory[&0x6010], (sampler_table_addr >> 32) as u32);
}

#[test]
fn emit_compute_root_refuses_invalid_bindings_and_pointer_escapes() {
    let end = build(&[0xBF81_0000], false);
    let root = RootBlock::layout(
        &[
            RootShape::Constants(2),
            RootShape::Descriptor,
            RootShape::Table(2),
        ],
        false,
    )
    .unwrap();
    let root_with_sampler = RootBlock::layout(&[RootShape::Table(1)], true).unwrap();

    // Binding validation refusals.
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[
                (0, SgprBinding::Constant { field: 0, dword: 0 }),
                (0, SgprBinding::Constant { field: 0, dword: 1 }),
            ],
        ),
        "duplicate sgpr binding"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(106, SgprBinding::Constant { field: 0, dword: 0 })],
        ),
        "sgpr binding"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::Constant { field: 9, dword: 0 })],
        ),
        "root field"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::Constant { field: 0, dword: 2 })],
        ),
        "root field dword"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::Descriptor { field: 1, dword: 4 })],
        ),
        "root field dword"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::TablePtr32 { field: 2, range: 2 })],
        ),
        "root field range"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::Constant { field: 2, dword: 0 })],
        ),
        "root field kind"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::Descriptor { field: 0, dword: 0 })],
        ),
        "root field kind"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::TableLo { field: 1, range: 0 })],
        ),
        "root field kind"
    );
    assert_eq!(
        root_refusal(&end, &no_io(), &root, &[(0, SgprBinding::SamplerTableLo)]),
        "sampler table"
    );
    assert_eq!(
        root_refusal(&end, &no_io(), &root, &[(0, SgprBinding::SamplerTableHi)]),
        "sampler table"
    );
    assert_eq!(
        root_refusal(
            &end,
            &no_io(),
            &root,
            &[(0, SgprBinding::SamplerTablePtr32)]
        ),
        "sampler table"
    );

    // GroupId collision.
    let gid_prog = build(&[v_mov_sgpr(0, 2), 0xBF81_0000], false);
    let gid_io = Io {
        inputs: vec![(
            input_reg(&gid_prog, Reg::S(2)),
            crate::io::Input::GroupId(0),
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert_eq!(
        root_refusal(
            &gid_prog,
            &gid_io,
            &root,
            &[(2, SgprBinding::Constant { field: 0, dword: 0 })],
        ),
        "group id sgpr conflict"
    );

    // Unbound SGPR read is refused cleanly.
    let unbound = build(&[v_mov_sgpr(0, 9), 0xBF81_0000], false);
    assert_eq!(
        root_refusal(
            &unbound,
            &no_io(),
            &root,
            &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        ),
        "move source is not defined"
    );

    // TablePtr32 / SamplerTablePtr32 escape refusals.
    for (label, words, use_sampler) in [
        (
            "scalar arithmetic",
            vec![0x8002_8400, 0xBF81_0000], // s_add_u32 s2, s0, 4
            false,
        ),
        (
            "vector arithmetic",
            vec![0x4A00_0200, 0xBF81_0000], // v_add_nc_u32 v0, s0, v1
            false,
        ),
        (
            "scalar compare",
            vec![0xBF00_8000, 0xBF81_0000], // s_cmp_eq_u32 s0, 0
            false,
        ),
        ("vgpr copy", vec![v_mov_sgpr(0, 0), 0xBF81_0000], true),
        (
            "m0 copy",
            vec![s_mov_sgpr(crate::ir::M0 as u32, 0), 0xBF81_0000],
            false,
        ),
        (
            "vcc copy",
            vec![s_mov_sgpr(crate::ir::VCC as u32, 0), 0xBF81_0000],
            false,
        ),
        (
            "s[base+1] with normal base",
            vec![
                s_mov_sgpr(3, 0),
                s_mov_const(2, 128),
                s_load(0x01, 4, 2, 0)[0],
                s_load(0x01, 4, 2, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
        (
            "s[base+1] with TablePtr32 base",
            vec![
                s_mov_sgpr(2, 0),
                s_mov_sgpr(3, 0),
                s_load(0x01, 4, 2, 0)[0],
                s_load(0x01, 4, 2, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
        (
            "s_buffer_load using TablePtr32",
            vec![
                s_mov_sgpr(4, 0),
                s_mov_const(5, 128),
                s_mov_const(6, 144),
                s_mov_const(7, 128),
                s_buffer_load(0x0A, 8, 4, 0)[0],
                s_buffer_load(0x0A, 8, 4, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
        (
            "soffset using TablePtr32",
            vec![
                s_mov_const(2, 128),
                s_mov_const(3, 128),
                s_load_soffset(0x01, 4, 2, 0)[0],
                s_load_soffset(0x01, 4, 2, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
        (
            "non-constant high word from push constant",
            vec![
                s_mov_sgpr(2, 0),
                s_mov_sgpr(3, 1),
                s_load(0x02, 4, 2, 0)[0],
                s_load(0x02, 4, 2, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
        (
            "non-constant high word from s_add_u32",
            vec![
                s_mov_sgpr(2, 0),
                0x8003_8180, // s_add_u32 s3, 0, 1
                s_load(0x02, 4, 2, 0)[0],
                s_load(0x02, 4, 2, 0)[1],
                0xBF81_0000,
            ],
            false,
        ),
    ] {
        let prog = build(&words, false);
        let (r, bindings): (&RootBlock, Vec<(u8, SgprBinding)>) = if use_sampler {
            (
                &root_with_sampler,
                vec![(0, SgprBinding::SamplerTablePtr32)],
            )
        } else {
            (
                &root,
                vec![
                    (0, SgprBinding::TablePtr32 { field: 2, range: 0 }),
                    (1, SgprBinding::Constant { field: 0, dword: 0 }),
                ],
            )
        };
        let expected = match label {
            "scalar arithmetic"
            | "vector arithmetic"
            | "scalar compare"
            | "soffset using TablePtr32" => "table pointer arithmetic",
            "non-constant high word from push constant"
            | "non-constant high word from s_add_u32" => "table pointer high word",
            _ => "table pointer read as data",
        };
        assert_eq!(
            root_refusal(&prog, &no_io(), r, &bindings),
            expected,
            "{label}"
        );
    }
}

#[test]
fn emit_compute_root_empty_block_and_table_ptr32_phi_and_negative_offset() {
    // 1. Empty RootBlock declares a single fallback u32 at offset 0 and validates.
    let empty_root = RootBlock::layout(&[], false).unwrap();
    let end = build(&[0xBF81_0000], false);
    let empty_mod =
        emit_compute_root(&end, &no_io(), &empty_root, &[], [1, 1, 1], 0).expect("emit");
    dump_module("root_empty", &empty_mod.words);

    // 2. Uniform TablePtr32 Phi across a selection + negative signed offset (-8).
    // 0x00: s_cmp_eq_u32 s1, 0           ; BF00_8001
    // 0x04: s_cbranch_scc0 +2            ; BF84_0002 -> 0x10
    // 0x08: s_mov_b32 s2, s0             ; BE82_0300
    // 0x0C: s_branch +1                  ; BF82_0001 -> 0x14
    // 0x10: s_mov_b32 s2, s0             ; BE82_0300
    // 0x14: s_mov_b32 s3, 0              ; BE83_0380
    // 0x18: s_load_dwordx2 s[4:5], s[2:3], null offset:-8
    // 0x20: v_mov_b32 v0, 0
    // 0x24: v_mov_b32 v1, s4
    // 0x28: global_store_dword v0, v1, s[6:7]
    // 0x30: v_mov_b32 v1, s5
    // 0x34: global_store_dword v0, v1, s[6:7] offset:4
    // 0x3C: s_endpgm
    let phi_ok_words = [
        0xBF00_8001,
        0xBF84_0002,
        s_mov_sgpr(2, 0),
        0xBF82_0001,
        s_mov_sgpr(2, 0),
        s_mov_const(3, 128),
        s_load(0x01, 4, 2, -8)[0],
        s_load(0x01, 4, 2, -8)[1],
        v_mov_const(0, 128),
        v_mov_sgpr(1, 4),
        global_store(0, 1, 6, 0)[0],
        global_store(0, 1, 6, 0)[1],
        v_mov_sgpr(1, 5),
        global_store(0, 1, 6, 4)[0],
        global_store(0, 1, 6, 4)[1],
        0xBF81_0000,
    ];
    let root = RootBlock::layout(&[RootShape::Constants(1), RootShape::Table(2)], false).unwrap();
    let bindings = [
        (0, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 0 }),
        (6, SgprBinding::TableLo { field: 1, range: 1 }),
        (7, SgprBinding::TableHi { field: 1, range: 1 }),
    ];
    let ok_prog = build(&phi_ok_words, false);
    let ok_mod =
        emit_compute_root(&ok_prog, &no_io(), &root, &bindings, [1, 1, 1], 0).expect("emit");
    dump_module("root_table_ptr32_phi_neg", &ok_mod.words);

    let table_addr = 0x0000_0002_0000_0004u64;
    let mut memory = HashMap::new();
    // table_addr - 8 = 0x0000_0001_FFFF_FFFC (borrows across the 32-bit boundary!).
    memory.insert(table_addr - 8, 0xDEAD_0001);
    memory.insert(table_addr - 4, 0xDEAD_0002);
    let mut env = root_interp::Env {
        push: vec![
            1,
            0,
            table_addr as u32,
            (table_addr >> 32) as u32,
            0x8000,
            0,
        ],
        memory,
        ..Default::default()
    };
    root_interp::run(&ok_mod.words, &mut env);
    assert_eq!(env.memory[&0x8000], 0xDEAD_0001);
    assert_eq!(env.memory[&0x8004], 0xDEAD_0002);

    // 3. Mixed TablePtr32 + Constant across a selection phi must be refused.
    let mut phi_bad_words = phi_ok_words;
    phi_bad_words[4] = s_mov_sgpr(2, 1); // s1 is Constant, not TablePtr32
    let bad_prog = build(&phi_bad_words, false);
    assert_eq!(
        root_refusal(&bad_prog, &no_io(), &root, &bindings),
        "table pointer read as data"
    );

    // 4. Malformed manual RootBlock inputs are refused cleanly.
    let overlapping = RootBlock {
        fields: vec![
            RootField::Constants { at: 0, count: 2 },
            RootField::Table { at: 0, ranges: 1 },
        ],
        sampler_table: None,
        dwords: 4,
    };
    assert_eq!(
        emit_compute_root(&end, &no_io(), &overlapping, &[], [1, 1, 1], 0).unwrap_err(),
        ShaderError::Malformed("overlapping root block fields")
    );
}

#[test]
fn emit_compute_root_table_ptr32_across_non_dominated_merges() {
    // B0: s2 = s0 (TablePtr32) ; s3 = 0 ; if (s1 == 0) goto B1 else goto Y
    // B1: s2 = s0 (TablePtr32) ; if (s8 == 0) goto X else goto Y
    // X:  s4 = s_load_dword s[2:3], null offset:0 ; goto M
    // Y:  (phi s2 = [B0, B1]) s4 = s_load_dword s[2:3], null offset:4 ; goto M
    // M:  (phi s4 = [X, Y]) global_store_dword v0, s4, s[6:7] ; s_endpgm
    let ok_words = [
        s_mov_sgpr(2, 0),            // 0: B0: s2 = s0
        s_mov_const(3, 128),         // 1: s3 = 0
        0xBF06_8001,                 // 2: s_cmp_eq_u32 s1, 0
        0xBF84_0006,                 // 3: s_cbranch_scc0 -> Y (word 10)
        s_mov_sgpr(2, 0),            // 4: B1: s2 = s0
        0xBF06_8008,                 // 5: s_cmp_eq_u32 s8, 0
        0xBF84_0003,                 // 6: s_cbranch_scc0 -> Y (word 10)
        s_load(0x00, 4, 2, 0)[0],    // 7: X: s_load_dword s4, s[2:3], null offset:0
        s_load(0x00, 4, 2, 0)[1],    // 8
        0xBF82_0003,                 // 9: s_branch -> M (word 13)
        s_load(0x00, 4, 2, 4)[0],    // 10: Y: s_load_dword s4, s[2:3], null offset:4
        s_load(0x00, 4, 2, 4)[1],    // 11
        0xBF82_0000,                 // 12: s_branch -> M (word 13)
        v_mov_const(0, 128),         // 13: M: v0 = 0
        v_mov_sgpr(1, 4),            // 14: v1 = s4
        global_store(0, 1, 6, 0)[0], // 15: global_store_dword v0, v1, s[6:7]
        global_store(0, 1, 6, 0)[1], // 16
        0xBF81_0000,                 // 17: s_endpgm
    ];
    let root = RootBlock::layout(&[RootShape::Constants(2), RootShape::Table(2)], false).unwrap();
    let bindings = [
        (0, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 0 }),
        (8, SgprBinding::Constant { field: 0, dword: 1 }),
        (6, SgprBinding::TableLo { field: 1, range: 1 }),
        (7, SgprBinding::TableHi { field: 1, range: 1 }),
    ];
    let prog = build(&ok_words, false);
    let plan = crate::cfg::plan(&prog).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0).expect("emit");
    dump_module("root_table_ptr32_non_dominated", &module.words);

    let table_addr = 0x0000_0002_0000_0004u64;
    for (s1, s8, expected) in [
        (0, 0, 0xAAAA_1111u32), // B0 -> B1 -> X -> M
        (0, 1, 0xBBBB_2222u32), // B0 -> B1 -> Y -> M
        (1, 0, 0xBBBB_2222u32), // B0 -> Y -> M
        (1, 1, 0xBBBB_2222u32), // B0 -> Y -> M
    ] {
        let mut memory = HashMap::new();
        memory.insert(table_addr, 0xAAAA_1111);
        memory.insert(table_addr + 4, 0xBBBB_2222);
        let mut env = root_interp::Env {
            push: vec![
                s1,
                s8,
                table_addr as u32,
                (table_addr >> 32) as u32,
                0x8000,
                0,
            ],
            memory,
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        assert_eq!(
            env.memory.get(&0x8000).copied(),
            Some(expected),
            "s1={s1}, s8={s8}"
        );
    }

    // Mixed TablePtr32 + Constant across the non-dominated merge phi at Y must be refused.
    let mut bad_words = ok_words;
    bad_words[4] = s_mov_sgpr(2, 1); // B1 sets s2 = s1 (Constant, not TablePtr32)
    let bad_prog = build(&bad_words, false);
    assert_eq!(
        root_refusal(&bad_prog, &no_io(), &root, &bindings),
        "table pointer read as data"
    );
}

#[test]
fn root_block_overflow_is_refused_without_wrapping() {
    assert_eq!(
        RootBlock::layout(&[RootShape::Constants(1 << 30)], false).unwrap_err(),
        ShaderError::Unsupported {
            offset: 0,
            what: "root block size",
        }
    );
    assert_eq!(
        RootBlock::layout(&[RootShape::Constants((1 << 30) - 1)], true).unwrap_err(),
        ShaderError::Unsupported {
            offset: 0,
            what: "root block size",
        }
    );
    let max_ok =
        RootBlock::layout(&[RootShape::Constants((1 << 30) - 1)], false).expect("max dwords");
    assert_eq!(max_ok.dwords, (1 << 30) - 1);

    let end = build(&[0xBF81_0000], false);
    for bad in [
        RootBlock {
            fields: vec![RootField::Descriptor { at: 1 << 30 }],
            sampler_table: None,
            dwords: (1 << 30) + 4,
        },
        RootBlock {
            fields: vec![RootField::Constants {
                at: 1 << 30,
                count: 4,
            }],
            sampler_table: None,
            dwords: (1 << 30) + 4,
        },
        RootBlock {
            fields: vec![RootField::Table {
                at: 1 << 30,
                ranges: 2,
            }],
            sampler_table: None,
            dwords: (1 << 30) + 4,
        },
        RootBlock {
            fields: Vec::new(),
            sampler_table: Some(1 << 30),
            dwords: (1 << 30) + 2,
        },
    ] {
        let _ = bad.members();
        assert_eq!(
            emit_compute_root(&end, &no_io(), &bad, &[], [1, 1, 1], 0).unwrap_err(),
            ShaderError::Unsupported {
                offset: 0,
                what: "root block size",
            }
        );
    }
}

#[test]
fn emit_compute_root_loop_carried_table_ptr32_via_s_mov() {
    // s4 = s0 ; s5 = 0 ; s9 = 0 ;
    // do { s8 = s4 ; s[10:11] = s_load_dwordx2 s[8:9], 0 ; s12 = s4 ; s5 += 1 ; s4 = s12 } while (s5 != 2) ;
    // global_store s[10:11] via s[6:7]
    let words = [
        s_mov_sgpr(4, 0),            // 0: s4 = s0 (TablePtr32)
        s_mov_const(5, 0x80),        // 4: s5 = 0
        s_mov_const(9, 0x80),        // 8: s9 = 0 (const high word)
        s_mov_sgpr(8, 4),            // 12: loop header: s8 = s4 (phi)
        s_load(1, 10, 8, 0)[0],      // 16: s_load_dwordx2 s[10:11], s[8:9], 0
        s_load(1, 10, 8, 0)[1],      // 20
        s_mov_sgpr(12, 4),           // 24: copy s4 -> s12
        0x8005_8105,                 // 28: s_add_u32 s5, s5, 1
        s_mov_sgpr(4, 12),           // 32: copy s12 -> s4 across back edge
        0xBF07_8205,                 // 36: s_cmp_lg_u32 s5, 2
        0xBF85_FFF8,                 // 40: s_cbranch_scc1 -> 12
        v_mov_sgpr(0, 10),           // 44: v0 = s10
        v_mov_sgpr(1, 11),           // 48: v1 = s11
        v_mov_const(2, 0x80),        // 52: v2 = 0
        global_store(2, 0, 6, 0)[0], // 56
        global_store(2, 0, 6, 0)[1], // 60
        global_store(2, 1, 6, 4)[0], // 64
        global_store(2, 1, 6, 4)[1], // 68
        0xBF81_0000,                 // 72: s_endpgm
    ];
    let root = RootBlock::layout(&[RootShape::Table(2)], false).unwrap();
    let bindings = [
        (0, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (6, SgprBinding::TableLo { field: 0, range: 1 }),
        (7, SgprBinding::TableHi { field: 0, range: 1 }),
    ];
    let prog = build(&words, false);
    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0).expect("emit");
    dump_module("root_table_ptr32_loop_s_mov", &module.words);

    let table_addr = 0x0000_0003_0000_1000u64;
    let mut memory = HashMap::new();
    memory.insert(table_addr, 0xABCD_0001);
    memory.insert(table_addr + 4, 0xABCD_0002);
    let mut env = root_interp::Env {
        push: vec![table_addr as u32, (table_addr >> 32) as u32, 0x9000, 0],
        memory,
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x9000], 0xABCD_0001);
    assert_eq!(env.memory[&0x9004], 0xABCD_0002);
}

#[test]
fn emit_compute_root_entry_preheader_undef_table_ptr32_is_refused() {
    // Construct an entry-header loop (plan.entry_preheader == true) where s4
    // has NO program input (so its entry edge supplies OpUndef) while the
    // back edge feeds a TablePtr32 copy from s0. The optimistic lattice must
    // leave s4 at Bottom and refuse it rather than promoting OpUndef.
    let words = [
        s_mov_sgpr(4, 0),            // 0: s4 = s0 (stripped entry pre-block)
        s_mov_sgpr(8, 4),            // 4: loop header: s8 = s4 (phi)
        s_mov_const(9, 0x80),        // 8: s9 = 0
        s_load(1, 10, 8, 0)[0],      // 12: s_load_dwordx2 s[10:11], s[8:9], 0
        s_load(1, 10, 8, 0)[1],      // 16
        0x8005_8105,                 // 20: s_add_u32 s5, s5, 1
        0xBF07_8205,                 // 24: s_cmp_lg_u32 s5, 2
        0xBF85_0005,                 // 28: s_cbranch_scc1 -> 52
        v_mov_sgpr(0, 10),           // 32: exit: v0 = s10
        v_mov_const(2, 0x80),        // 36: v2 = 0
        global_store(2, 0, 6, 0)[0], // 40
        global_store(2, 0, 6, 0)[1], // 44
        0xBF81_0000,                 // 48: s_endpgm
        s_mov_sgpr(4, 0),            // 52: latch: s4 = s0 (TablePtr32)
        0xBF82_FFF2,                 // 56: s_branch -> 4
    ];
    let mut program = build(&words, false);
    let mut header = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 4)
            .expect("header"),
    );
    let mut exit = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 32)
            .expect("exit"),
    );
    let mut latch = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 52)
            .expect("latch"),
    );
    let s4_back = latch.insts[0].writes[0].1;
    let s5_add = header
        .insts
        .iter()
        .find(|inst| inst.name() == "s_add_u32")
        .expect("s_add_u32")
        .writes[0]
        .1;
    for phi in &mut header.phis {
        match phi.reg {
            Reg::S(4) => phi.args = vec![s4_back],
            Reg::S(5) => phi.args = vec![s5_add],
            other => panic!("unexpected header phi {other:?}"),
        }
    }
    header.exit = Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    header.preds = vec![2];
    exit.preds = vec![0];
    latch.exit = Exit::Jump(0);
    latch.preds = vec![0];
    program.blocks = vec![header, exit, latch];
    program.inputs.retain(|(reg, _)| *reg != Reg::S(4));

    let root = RootBlock::layout(&[RootShape::Constants(1), RootShape::Table(2)], false).unwrap();
    let bindings = [
        (0, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (5, SgprBinding::Constant { field: 0, dword: 0 }),
        (6, SgprBinding::TableLo { field: 1, range: 1 }),
        (7, SgprBinding::TableHi { field: 1, range: 1 }),
    ];
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &bindings),
        "table pointer read as data"
    );
}

/// `bin/texstore.rs`'s `GFX10_ROOT_PROGRAM`, duplicated here so the unit suite
/// validates its emitted SPIR-V with `spirv-val` and executes it against
/// RFC 0008 push-constant members and `TablePtr32` descriptor loads. Change
/// both together.
const TEXSTORE_GFX10_ROOT_WORDS: [u32; 58] = [
    0xBE8A_0303,
    0xBE8B_0380,
    0xF40C_0405,
    0xFA00_0000,
    0xBE8C_0304,
    0xBE8D_0381,
    0xF40C_0606,
    0xFA00_0000,
    0xF40C_0806,
    0xFA00_0020,
    0xBE8E_0305,
    0xBE8F_0380,
    0xF408_0A07,
    0xFA00_0000,
    0xF428_0B14,
    0xFA00_0000,
    0x7E06_0206,
    0x3406_0681,
    0x3806_0103,
    0x7E08_0207,
    0x3408_0881,
    0x3808_0304,
    0x7E0A_0208,
    0x340A_0A81,
    0x380A_0505,
    0x340C_0890,
    0x380C_0706,
    0x7E0E_0305,
    0xF000_1F08,
    0x4004_0806,
    0x7D84_0A80,
    0xBEB0_246A,
    0x4A18_0903,
    0x7D88_1886,
    0xBEB2_246A,
    0xF020_1F08,
    0x0006_0803,
    0xBEFE_0430,
    0x7DA8_0A83,
    0x4A18_0903,
    0x4A18_0B0C,
    0x7DA8_1888,
    0x7E1C_0D03,
    0x101C_1C01,
    0x061C_1C02,
    0x7E1E_0D04,
    0x101E_1E2D,
    0x061E_1E2E,
    0x7E20_0D05,
    0x1020_202C,
    0x0620_2002,
    0x7E22_0D05,
    0x1022_2201,
    0x0622_230B,
    0x0622_222F,
    0xF020_1F10,
    0x4008_0E06,
    0xBF81_0000,
];

#[test]
fn texstore_gfx10_root_program_emits_and_runs() {
    let program = build(&TEXSTORE_GFX10_ROOT_WORDS, false);
    let io = Io {
        inputs: vec![
            (input_reg(&program, Reg::S(6)), crate::io::Input::GroupId(0)),
            (input_reg(&program, Reg::S(7)), crate::io::Input::GroupId(1)),
            (input_reg(&program, Reg::S(8)), crate::io::Input::GroupId(2)),
            (
                input_reg(&program, Reg::V(0)),
                crate::io::Input::ThreadIdInGroup(0),
            ),
            (
                input_reg(&program, Reg::V(1)),
                crate::io::Input::ThreadIdInGroup(1),
            ),
            (
                input_reg(&program, Reg::V(2)),
                crate::io::Input::ThreadIdInGroup(2),
            ),
        ],
        ..no_io()
    };
    let root = RootBlock::layout(&[RootShape::Constants(3), RootShape::Table(3)], true).unwrap();
    assert_eq!(
        root.members(),
        vec![
            (0, RootMember::U32),
            (4, RootMember::U32),
            (8, RootMember::U32),
            (16, RootMember::UVec2),
            (24, RootMember::UVec2),
            (32, RootMember::UVec2),
            (40, RootMember::UVec2),
        ]
    );
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
        (3, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 1 }),
        (5, SgprBinding::TablePtr32 { field: 1, range: 2 }),
    ];
    let module = emit_compute_root(&program, &io, &root, &bindings, [2, 2, 2], 0).expect("emit");
    dump_module("texstore_root_program", &module.words);

    let srv_table = 0x0000_0001_0000_1000u64;
    let uav_table = 0x0000_0002_0000_2000u64;
    let cbv_table = 0x0000_0003_0000_3000u64;
    let cbv_data = 0x0000_0004_0000_4000u64;
    let mut memory = HashMap::new();
    // SRV slot 1 (4x4 2D texture)
    memory.insert(srv_table, 1);
    memory.insert(srv_table + 4, 3 << 30);
    memory.insert(srv_table + 8, 3 << 14);
    memory.insert(srv_table + 12, 0x9000_0FAC);
    // UAV slot 2 (2D) at offset 0 and UAV slot 3 (3D) at offset 32
    memory.insert(uav_table, 2);
    memory.insert(uav_table + 12, 0x9000_0FAC);
    memory.insert(uav_table + 32, 3);
    memory.insert(uav_table + 44, 0xA000_0FAC);
    // CBV V# at cbv_table -> 16-byte buffer at cbv_data
    memory.insert(cbv_table, cbv_data as u32);
    memory.insert(cbv_table + 4, (cbv_data >> 32) as u32);
    memory.insert(cbv_table + 8, 16);
    memory.insert(cbv_table + 12, 0);
    // CBV floats: [0.5, 0.25, 0.125, 0.0]
    memory.insert(cbv_data, 0.5f32.to_bits());
    memory.insert(cbv_data + 4, 0.25f32.to_bits());
    memory.insert(cbv_data + 8, 0.125f32.to_bits());
    memory.insert(cbv_data + 12, 0.0f32.to_bits());

    let texels_2d = vec![[11u32, 22, 33, 44]; 16];
    let mut env = root_interp::Env {
        push: vec![
            0,
            0.25f32.to_bits(),
            0.125f32.to_bits(),
            0,
            srv_table as u32,
            (srv_table >> 32) as u32,
            uav_table as u32,
            (uav_table >> 32) as u32,
            cbv_table as u32,
            (cbv_table >> 32) as u32,
            0x5000,
            0,
        ],
        group_id: [1, 0, 0],
        local_id: [1, 0, 0],
        memory,
        sampled_2d: HashMap::from([(1, (4, 4, texels_2d))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    // Thread (x=3, y=0, z=0) satisfies x + y < 6 (2D write) and x + y + z < 8 (3D write).
    assert_eq!(env.writes_2d, vec![(2, 3, 0, [11, 22, 33, 44])]);
    assert_eq!(
        env.writes_3d,
        vec![(
            3,
            3,
            0,
            0,
            [
                (3.0f32 * 0.25 + 0.125).to_bits(),
                0.125f32.to_bits(),
                0.125f32.to_bits(),
                44,
            ],
        )]
    );
}

/// `bin/texstore.rs`'s `GFX10_MIXED_HEAP_PROGRAM`, duplicated here so the unit
/// suite validates its emitted SPIR-V with `spirv-val` and executes it against
/// a single mixed-view `ShaderResourceView` heap (`Texture`, `StorageTexture`,
/// and `Buffer`) via `TablePtr32`. Change both together.
const TEXSTORE_GFX10_MIXED_HEAP_WORDS: [u32; 44] = [
    0xBE8A_0300,
    0xBE8B_0380,
    0xF40C_0405,
    0xFA00_0000,
    0xF40C_0605,
    0xFA00_0020,
    0xF408_0805,
    0xFA00_0040,
    0xF428_0910,
    0xFA00_0000,
    0x7E06_0201,
    0x3406_0681,
    0x3806_0103,
    0x7E08_0202,
    0x3408_0881,
    0x3808_0304,
    0x7E0A_0203,
    0x340A_0A81,
    0x380A_0505,
    0x340C_0890,
    0x380C_0706,
    0x7E0E_0305,
    0xF000_1F08,
    0x4004_0806,
    0x7DA8_0A83,
    0x4A18_0903,
    0x4A18_0B0C,
    0x7DA8_1888,
    0x7E1C_0D03,
    0x101C_1C25,
    0x061C_1C26,
    0x7E1E_0D04,
    0x101E_1E25,
    0x061E_1E26,
    0x7E20_0D05,
    0x1020_2024,
    0x0620_2026,
    0x7E22_0D05,
    0x1022_2225,
    0x0622_230B,
    0x0622_2227,
    0xF020_1F10,
    0x4006_0E06,
    0xBF81_0000,
];

#[test]
fn texstore_gfx10_mixed_heap_program_emits_and_runs() {
    let program = build(&TEXSTORE_GFX10_MIXED_HEAP_WORDS, false);
    let io = Io {
        inputs: vec![
            (input_reg(&program, Reg::S(1)), crate::io::Input::GroupId(0)),
            (input_reg(&program, Reg::S(2)), crate::io::Input::GroupId(1)),
            (input_reg(&program, Reg::S(3)), crate::io::Input::GroupId(2)),
            (
                input_reg(&program, Reg::V(0)),
                crate::io::Input::ThreadIdInGroup(0),
            ),
            (
                input_reg(&program, Reg::V(1)),
                crate::io::Input::ThreadIdInGroup(1),
            ),
            (
                input_reg(&program, Reg::V(2)),
                crate::io::Input::ThreadIdInGroup(2),
            ),
        ],
        ..no_io()
    };
    let root = RootBlock::layout(&[RootShape::Table(1)], false).unwrap();
    assert_eq!(root.members(), vec![(0, RootMember::UVec2)]);
    let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(&program, &io, &root, &bindings, [2, 2, 2], 0).expect("emit");
    dump_module("texstore_mixed_heap_program", &module.words);

    let mixed_table = 0x0000_0001_0000_1000u64;
    let cbv_data = 0x0000_0004_0000_4000u64;
    let mut memory = HashMap::new();
    // Slot 0 (+0): SRV slot 1 (4x4 2D texture)
    memory.insert(mixed_table, 1);
    memory.insert(mixed_table + 4, 3 << 30);
    memory.insert(mixed_table + 8, 3 << 14);
    memory.insert(mixed_table + 12, 0x9000_0FAC);
    // Slot 1 (+32): StorageTexture slot 3 (3D texture)
    memory.insert(mixed_table + 32, 3);
    memory.insert(mixed_table + 44, 0xA000_0FAC);
    // Slot 2 (+64): CBV V# -> 16-byte buffer at cbv_data
    memory.insert(mixed_table + 64, cbv_data as u32);
    memory.insert(mixed_table + 68, (cbv_data >> 32) as u32);
    memory.insert(mixed_table + 72, 16);
    memory.insert(mixed_table + 76, 0);
    // CBV floats: [0.5, 0.25, 0.125, 0.0]
    memory.insert(cbv_data, 0.5f32.to_bits());
    memory.insert(cbv_data + 4, 0.25f32.to_bits());
    memory.insert(cbv_data + 8, 0.125f32.to_bits());
    memory.insert(cbv_data + 12, 0.0f32.to_bits());

    let texels_2d = vec![[11u32, 22, 33, 44]; 16];
    let mut env = root_interp::Env {
        push: vec![mixed_table as u32, (mixed_table >> 32) as u32],
        group_id: [1, 0, 0],
        local_id: [1, 0, 0],
        memory,
        sampled_2d: HashMap::from([(1, (4, 4, texels_2d))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert!(env.writes_2d.is_empty());
    assert_eq!(
        env.writes_3d,
        vec![(
            3,
            3,
            0,
            0,
            [
                (3.0f32 * 0.25 + 0.125).to_bits(),
                0.125f32.to_bits(),
                0.125f32.to_bits(),
                44,
            ],
        )]
    );
}

/// `bin/texsample.rs`'s `SAMPLED_3D_ROOT_PROGRAM`, duplicated here so the unit
/// suite validates its emitted SPIR-V with `spirv-val` and executes it against
/// a mixed 2D + 3D `ShaderResourceView` heap (`TablePtr32`), a static sampler
/// (`SamplerTablePtr32`), and a root UAV descriptor (`Descriptor`). Change both
/// together.
const TEXSAMPLE_3D_ROOT_WORDS: [u32; 24] = [
    0xBE86_0304,
    0xBE87_0380,
    0xF40C_0203,
    0xFA00_0000,
    0xF40C_0403,
    0xFA00_0020,
    0xF408_0603,
    0xFA00_0040,
    0xBEA0_0305,
    0xBEA1_0380,
    0xF408_0710,
    0xFA00_0000,
    0xE038_2000,
    0x7D06_0400,
    0xF080_0F08,
    0x00E2_0804,
    0xF080_0F10,
    0x00E4_0C04,
    0x3402_0085,
    0xE078_1000,
    0x7D00_0801,
    0xE078_1010,
    0x7D00_0C01,
    0xBF81_0000,
];

#[test]
fn texsample_3d_root_program_emits_and_runs() {
    let program = build(&TEXSAMPLE_3D_ROOT_WORDS, false);
    let io = Io {
        inputs: vec![(
            input_reg(&program, Reg::V(0)),
            crate::io::Input::ThreadIdInGroup(0),
        )],
        ..no_io()
    };
    let root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true).unwrap();
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (5, SgprBinding::SamplerTablePtr32),
    ];
    let module = emit_compute_root(&program, &io, &root, &bindings, [8, 1, 1], 0).expect("emit");
    assert_eq!(module.texture, Some(TextureReflection::image_and_sampler()));
    dump_module("texsample_3d_root_program", &module.words);

    let srv_table = 0x0000_0001_0000_1000u64;
    let sampler_table = 0x0000_0002_0000_2000u64;
    let coord_data = 0x0000_0003_0000_3000u64;
    let out_base = 0x0000_0004_0000_4000u64;
    let mut memory = HashMap::new();
    // SRV slot 0 (+0): 2D T# image slot 2
    memory.insert(srv_table, 2);
    memory.insert(srv_table + 12, 0x9000_0FAC);
    // SRV slot 1 (+32): 3D T# image slot 5
    memory.insert(srv_table + 32, 5);
    memory.insert(srv_table + 44, 0xA000_0FAC);
    // SRV slot 2 (+64): structured coord V# (stride=16, 4 records)
    memory.insert(srv_table + 64, coord_data as u32);
    memory.insert(srv_table + 68, ((coord_data >> 32) as u32) | (16 << 16));
    memory.insert(srv_table + 72, 4);
    memory.insert(srv_table + 76, 0);
    // Static sampler S# slot 1
    memory.insert(sampler_table, 1);

    let coords = [
        (0u32, 0u32, 0.125f32),
        (1, 1, 0.375),
        (2, 2, 0.625),
        (3, 3, 0.875),
    ];
    for (tid, &(x, y, w)) in coords.iter().enumerate() {
        let addr = coord_data + (tid as u64) * 16;
        memory.insert(addr, ((x as f32 + 0.5) / 4.0).to_bits());
        memory.insert(addr + 4, ((y as f32 + 0.5) / 4.0).to_bits());
        memory.insert(addr + 8, w.to_bits());
        memory.insert(addr + 12, 0);
    }

    let mut texels_2d = Vec::with_capacity(16);
    for y in 0..4u32 {
        for x in 0..4u32 {
            texels_2d.push([
                (x as f32 * 0.25).to_bits(),
                (y as f32 * 0.25).to_bits(),
                0.5f32.to_bits(),
                1.0f32.to_bits(),
            ]);
        }
    }
    let mut texels_3d = Vec::with_capacity(64);
    for z in 0..4u32 {
        for y in 0..4u32 {
            for x in 0..4u32 {
                texels_3d.push([
                    (z as f32 * 0.25).to_bits(),
                    (x as f32 * 0.25).to_bits(),
                    (y as f32 * 0.25).to_bits(),
                    1.0f32.to_bits(),
                ]);
            }
        }
    }

    for (tid, &(x, y, _)) in coords.iter().enumerate() {
        let mut env = root_interp::Env {
            push: vec![
                out_base as u32,
                (out_base >> 32) as u32,
                256,
                0,
                srv_table as u32,
                (srv_table >> 32) as u32,
                sampler_table as u32,
                (sampler_table >> 32) as u32,
            ],
            local_id: [tid as u32, 0, 0],
            memory: memory.clone(),
            sampled_2d: HashMap::from([(2, (4, 4, texels_2d.clone()))]),
            sampled_3d: HashMap::from([(5, (4, 4, 4, texels_3d.clone()))]),
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        let out = out_base + (tid as u64) * 32;
        let want_2d = texels_2d[(y * 4 + x) as usize];
        let want_3d = texels_3d[((tid as u32 * 4 + y) * 4 + x) as usize];
        assert_eq!(
            [
                env.memory[&out],
                env.memory[&(out + 4)],
                env.memory[&(out + 8)],
                env.memory[&(out + 12)],
            ],
            want_2d,
            "tid={tid} 2D"
        );
        assert_eq!(
            [
                env.memory[&(out + 16)],
                env.memory[&(out + 20)],
                env.memory[&(out + 24)],
                env.memory[&(out + 28)],
            ],
            want_3d,
            "tid={tid} 3D"
        );
    }
}

fn has_spirv_undef(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if len == 0 {
            break;
        }
        if op == 1 {
            return true;
        }
        i += len;
    }
    false
}

fn promote_loop_header_to_entry(mut program: Program) -> Program {
    assert_eq!(program.blocks[0].offset, 0);
    program.blocks.remove(0);
    for block in &mut program.blocks {
        let mut kept_preds = Vec::with_capacity(block.preds.len());
        let mut kept_pos = Vec::with_capacity(block.preds.len());
        for (pos, &pred) in block.preds.iter().enumerate() {
            if pred != 0 {
                kept_preds.push(pred - 1);
                kept_pos.push(pos);
            }
        }
        block.preds = kept_preds;
        for phi in &mut block.phis {
            phi.args = kept_pos.iter().map(|&pos| phi.args[pos]).collect();
        }
        block.exit = match block.exit {
            Exit::Jump(t) => Exit::Jump(t - 1),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: taken - 1,
                not_taken: not_taken - 1,
            },
            other => other,
        };
    }
    program
}

#[test]
fn initialized_sgprs_scratch_branch_and_loop_wave32_and_wave64() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];

    // Branch + loop conditionally writing s37/s38 (no keeps_old instruction),
    // merged through phis with entry s37/s38, and read by s_cmp_eq_u32 and
    // v_add_nc_u32.
    let words = [
        0xBF06_8000,                 //  0: s_cmp_eq_u32 s0, 0
        0xBF85_0002,                 //  1: s_cbranch_scc1 -> 4
        s_mov_const(37, 0x85),       //  2: s_mov_b32 s37, 5
        s_mov_const(38, 0x87),       //  3: s_mov_b32 s38, 7
        0x8004_8080,                 //  4: s_add_u32 s4, 0, 0 (loop counter)
        0xBF0A_0104,                 //  5: loop hdr: s_cmp_lt_u32 s4, s1
        0xBF84_0006,                 //  6: s_cbranch_scc0 -> 13 (exit)
        0xBF06_8004,                 //  7: s_cmp_eq_u32 s4, 0
        0xBF85_0002,                 //  8: s_cbranch_scc1 -> 11
        0x8025_8125,                 //  9: s_add_u32 s37, s37, 1
        0x8026_8226,                 // 10: s_add_u32 s38, s38, 2
        0x8004_8104,                 // 11: s_add_u32 s4, s4, 1
        0xBF82_FFF8,                 // 12: s_branch -> 5
        0xBF06_2625,                 // 13: exit: s_cmp_eq_u32 s37, s38
        0x4A00_0025,                 // 14: v_add_nc_u32 v0, s37, v0
        0x4A00_0026,                 // 15: v_add_nc_u32 v0, s38, v0
        v_mov_const(1, 0x80),        // 16: v_mov_b32 v1, 0
        global_store(1, 0, 2, 0)[0], // 17
        global_store(1, 0, 2, 0)[1], // 18
        0xBF81_0000,                 // 19: s_endpgm
    ];

    for wave64 in [false, true] {
        let program = build(&words, wave64);
        assert!(
            !crate::spirv::exec::program_keeps_old(&program),
            "test shader must not set keeps_old (wave64={wave64})"
        );
        assert!(
            program.inputs.iter().any(|&(r, _)| r == Reg::S(37)),
            "expected entry s37 input"
        );
        assert!(
            program.inputs.iter().any(|&(r, _)| r == Reg::S(38)),
            "expected entry s38 input"
        );
        let mut io = Io {
            initialized_sgprs: Some(16),
            ..Io::default()
        };
        io.inputs.push((
            input_reg(&program, Reg::V(0)),
            crate::io::Input::ThreadIdInGroup(0),
        ));
        let module = emit_compute_root(&program, &io, &root, &bindings, [4, 1, 1], 0)
            .expect("initialized_sgprs = Some(16) should emit cleanly");
        assert!(
            has_spirv_undef(&module.words),
            "expected OpUndef in module (wave64={wave64})"
        );
        dump_module(
            if wave64 {
                "init_sgprs_branch_loop_w64"
            } else {
                "init_sgprs_branch_loop_w32"
            },
            &module.words,
        );
    }

    // Also test a block-0 loop header (`plan.entry_preheader == true`) where
    // entry s37/s38 flow through entry-preheader phis and edge checks.
    let entry_loop_words = [
        s_mov_sgpr(4, 0),            //  0: stripped entry pre-block
        0xBF06_8000,                 //  4: s_cmp_eq_u32 s0, 0
        0xBF85_0002,                 //  8: s_cbranch_scc1 -> 20
        0x8025_8125,                 // 12: s_add_u32 s37, s37, 1
        0x8026_8226,                 // 16: s_add_u32 s38, s38, 2
        0xBF06_2625,                 // 20: s_cmp_eq_u32 s37, s38
        0xBF85_FFFA,                 // 24: s_cbranch_scc1 -> 4 (back edge to header)
        0x4A00_0025,                 // 28: v_add_nc_u32 v0, s37, v0
        0x4A00_0026,                 // 32: v_add_nc_u32 v0, s38, v0
        v_mov_const(1, 0x80),        // 36: v_mov_b32 v1, 0
        global_store(1, 0, 2, 0)[0], // 40
        global_store(1, 0, 2, 0)[1], // 44
        0xBF81_0000,                 // 48: s_endpgm
    ];
    for wave64 in [false, true] {
        let program = promote_loop_header_to_entry(build(&entry_loop_words, wave64));
        let plan = crate::cfg::plan(&program).expect("entry loop plan");
        assert!(plan.entry_preheader, "expected entry_preheader == true");
        let mut io = Io {
            initialized_sgprs: Some(16),
            ..Io::default()
        };
        io.inputs.push((
            input_reg(&program, Reg::V(0)),
            crate::io::Input::ThreadIdInGroup(0),
        ));
        let module = emit_compute_root(&program, &io, &root, &bindings, [4, 1, 1], 0)
            .expect("entry_preheader initialized_sgprs = Some(16) should emit cleanly");
        assert!(has_spirv_undef(&module.words));
        dump_module(
            if wave64 {
                "init_sgprs_entry_loop_w64"
            } else {
                "init_sgprs_entry_loop_w32"
            },
            &module.words,
        );
    }
}

#[test]
fn initialized_sgprs_none_preserves_existing_behavior() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    // Reads entry s37 directly before any conditional write.
    let words = [
        0xBF06_8025,                 // 0: s_cmp_eq_u32 s37, 0
        0xBF85_0002,                 // 1: s_cbranch_scc1 -> 4
        s_mov_const(37, 0x85),       // 2: s_mov_b32 s37, 5
        s_mov_const(38, 0x87),       // 3: s_mov_b32 s38, 7
        0x4A00_0025,                 // 4: v_add_nc_u32 v0, s37, v0
        0x4A00_0026,                 // 5: v_add_nc_u32 v0, s38, v0
        v_mov_const(1, 0x80),        // 6: v_mov_b32 v1, 0
        global_store(1, 0, 2, 0)[0], // 7
        global_store(1, 0, 2, 0)[1], // 8
        0xBF81_0000,                 // 9: s_endpgm
    ];
    let program = build(&words, false);
    let mut io_none = Io {
        initialized_sgprs: None,
        ..Io::default()
    };
    io_none.inputs.push((
        input_reg(&program, Reg::V(0)),
        crate::io::Input::ThreadIdInGroup(0),
    ));
    let err = emit_compute_root(&program, &io_none, &root, &bindings, [4, 1, 1], 0)
        .expect_err("None must preserve refusal on direct unbound SGPR read");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "operand is not defined",
                ..
            }
        ),
        "unexpected error for None: {err:?}"
    );

    let mut io_some = io_none.clone();
    io_some.initialized_sgprs = Some(16);
    let module = emit_compute_root(&program, &io_some, &root, &bindings, [4, 1, 1], 0)
        .expect("Some(16) should emit cleanly");
    assert!(has_spirv_undef(&module.words));
    dump_module("init_sgprs_direct_read_some16", &module.words);
}

#[test]
fn initialized_sgprs_validation_and_low_unbound_refusal() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];

    // 1. n > 106 refuses cleanly.
    let ok_words = [
        v_mov_sgpr(0, 0),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let ok_program = build(&ok_words, false);
    for bad_n in [107u8, 128, 255] {
        let io = Io {
            initialized_sgprs: Some(bad_n),
            ..Io::default()
        };
        let err = emit_compute_root(&ok_program, &io, &root, &bindings, [1, 1, 1], 0)
            .expect_err("n > 106 must refuse");
        assert_eq!(
            err,
            ShaderError::Unsupported {
                offset: 0,
                what: "initialized sgprs",
            }
        );
    }
    // Boundary n == 106 is accepted when all live GP SGPRs are bound.
    let io_106 = Io {
        initialized_sgprs: Some(106),
        ..Io::default()
    };
    let m106 = emit_compute_root(&ok_program, &io_106, &root, &bindings, [1, 1, 1], 0)
        .expect("n == 106 must be accepted");
    dump_module("init_sgprs_boundary_106", &m106.words);

    // 2. Unbound GP SGPR s5 < 16 refuses cleanly.
    let low_words = [
        v_mov_sgpr(0, 5),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let low_program = build(&low_words, false);
    let io_16 = Io {
        initialized_sgprs: Some(16),
        ..Io::default()
    };
    let err = emit_compute_root(&low_program, &io_16, &root, &bindings, [1, 1, 1], 0)
        .expect_err("unbound s5 < 16 must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "undefined sgpr input",
                ..
            }
        ),
        "unexpected error for unbound s5: {err:?}"
    );

    // 3. Pair straddling n = 16 (s15 unbound, s16 unbound) refuses on s15.
    let straddle_words = [
        0x8004_100F, // s_add_u32 s4, s15, s16
        v_mov_sgpr(0, 4),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let straddle_program = build(&straddle_words, false);
    let err = emit_compute_root(&straddle_program, &io_16, &root, &bindings, [1, 1, 1], 0)
        .expect_err("straddling pair with unbound s15 < 16 must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "undefined sgpr input",
                ..
            }
        ),
        "unexpected error for straddling pair: {err:?}"
    );
    // When s15 IS bound and only s16 is unbound, s16 lowers to OpUndef.
    let root5 = RootBlock::layout(&[RootShape::Constants(5)], false).expect("root5");
    let bindings_with_s15 = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
        (15u8, SgprBinding::Constant { field: 0, dword: 4 }),
    ];
    let m_straddle = emit_compute_root(
        &straddle_program,
        &io_16,
        &root5,
        &bindings_with_s15,
        [1, 1, 1],
        0,
    )
    .expect("straddling pair with bound s15 and unbound s16 must emit");
    assert!(has_spirv_undef(&m_straddle.words));
    dump_module("init_sgprs_straddle_s15_bound", &m_straddle.words);

    // 4. Unbound s5 < 16 used only via block-0 entry_preheader phi refuses.
    let entry_low_words = [
        s_mov_sgpr(4, 0),            //  0: stripped entry pre-block
        0xBF06_8000,                 //  4: s_cmp_eq_u32 s0, 0
        0xBF85_0001,                 //  8: s_cbranch_scc1 -> 16
        0x8005_8105,                 // 12: s_add_u32 s5, s5, 1
        0xBF06_8005,                 // 16: s_cmp_eq_u32 s5, 0
        0xBF85_FFFB,                 // 20: s_cbranch_scc1 -> 4
        v_mov_sgpr(0, 5),            // 24
        v_mov_const(1, 0x80),        // 28
        global_store(1, 0, 2, 0)[0], // 32
        global_store(1, 0, 2, 0)[1], // 36
        0xBF81_0000,                 // 40
    ];
    let entry_low_program = promote_loop_header_to_entry(build(&entry_low_words, false));
    assert!(
        crate::cfg::plan(&entry_low_program)
            .expect("plan")
            .entry_preheader
    );
    let err = emit_compute_root(&entry_low_program, &io_16, &root, &bindings, [1, 1, 1], 0)
        .expect_err("entry_preheader unbound s5 < 16 must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "undefined sgpr input",
                ..
            }
        ),
        "unexpected error for entry_preheader unbound s5: {err:?}"
    );
}

#[test]
fn initialized_sgprs_scratch_pointer_deref_refuses() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io_16 = Io {
        initialized_sgprs: Some(16),
        ..Io::default()
    };

    // 1. SMEM base from unbound scratch s[38:39].
    let smem_words = [
        s_load(0, 10, 38, 0)[0],
        s_load(0, 10, 38, 0)[1],
        v_mov_sgpr(0, 10),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let err = emit_compute_root(
        &build(&smem_words, false),
        &io_16,
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect_err("SMEM load from scratch s[38:39] must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "address component is not defined",
                ..
            }
        ),
        "unexpected SMEM base error: {err:?}"
    );

    // 2. Global memory store base from unbound scratch s[38:39].
    let global_words = [
        v_mov_const(0, 0x80),
        v_mov_const(1, 0x81),
        global_store(0, 1, 38, 0)[0],
        global_store(0, 1, 38, 0)[1],
        0xBF81_0000,
    ];
    let err = emit_compute_root(
        &build(&global_words, false),
        &io_16,
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect_err("global store to scratch s[38:39] must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "address component is not defined",
                ..
            }
        ),
        "unexpected global base error: {err:?}"
    );

    // 3. Buffer descriptor (V#) from unbound scratch s[36:39].
    let buf_words = [
        s_buffer_load(8, 10, 36, 0)[0],
        s_buffer_load(8, 10, 36, 0)[1],
        v_mov_sgpr(0, 10),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let err = emit_compute_root(
        &build(&buf_words, false),
        &io_16,
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect_err("s_buffer_load from scratch s[36:39] must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "address component is not defined"
                    | "buffer size is not defined"
                    | "buffer descriptor is not defined",
                ..
            }
        ),
        "unexpected buffer descriptor error: {err:?}"
    );

    // 4. SMEM soffset from unbound scratch s38 on a bound base s[2:3].
    let soff_words = [
        s_load_soffset(0, 10, 2, 38)[0],
        s_load_soffset(0, 10, 2, 38)[1],
        v_mov_sgpr(0, 10),
        v_mov_const(1, 0x80),
        global_store(1, 0, 2, 0)[0],
        global_store(1, 0, 2, 0)[1],
        0xBF81_0000,
    ];
    let err = emit_compute_root(
        &build(&soff_words, false),
        &io_16,
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect_err("SMEM soffset from scratch s38 must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "smem soffset is not defined",
                ..
            }
        ),
        "unexpected SMEM soffset error: {err:?}"
    );
}

pub(super) const fn v_writelane(vdst: u32, ssrc0: u32, ssrc1: u32) -> [u32; 2] {
    [
        0xD761_0000 | (vdst & 0xFF),
        ((ssrc1 & 0x1FF) << 9) | (ssrc0 & 0x1FF),
    ]
}

pub(super) const fn v_readlane(sdst: u32, vsrc0: u32, ssrc1: u32) -> [u32; 2] {
    [
        0xD760_0000 | (sdst & 0xFF),
        ((ssrc1 & 0x1FF) << 9) | ((256 + vsrc0) & 0x1FF),
    ]
}

const fn v_add_nc_u32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    0x4A00_0000 | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
}

const fn s_cmp_eq_u32(src0: u32, src1: u32) -> u32 {
    0xBF00_0000 | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

const fn s_cbranch_scc0(rel: i16) -> u32 {
    0xBF84_0000 | ((rel as u16) as u32)
}

const fn s_cbranch_scc1(rel: i16) -> u32 {
    0xBF85_0000 | ((rel as u16) as u32)
}

const fn s_branch(rel: i16) -> u32 {
    0xBF82_0000 | ((rel as u16) as u32)
}

fn spill_table_root() -> RootBlock {
    RootBlock::layout(
        &[
            RootShape::Table(1),
            RootShape::Constants(2),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("layout")
}

fn spill_table_bindings() -> Vec<(u8, SgprBinding)> {
    vec![
        (0, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (1, SgprBinding::Constant { field: 1, dword: 0 }),
        (2, SgprBinding::Constant { field: 1, dword: 1 }),
        (20, SgprBinding::TableLo { field: 2, range: 0 }),
        (21, SgprBinding::TableHi { field: 2, range: 0 }),
    ]
}

#[test]
fn table_ptr_spilled_via_writelane_preserves_sibling_lane_wave32_and_wave64() {
    const TABLE: u64 = 0x0000_0001_0000_2000;
    const OUT: u64 = 0x0000_0002_0000_4000;
    const DATA: u32 = 0xDEAD_BEEF;
    const EXPECTED_TABLE_WORD: u32 = 0xCAFE_BABE;

    for (wave64, ptr_lane, reload_lane, data_lane) in [
        // Wave32: spill to lane 3, reload with wrapped constant 35 (35 & 31 == 3).
        (false, 3u32, 35u32, 7u32),
        // Wave64: lane 35 does NOT collide with lane 3; reload wraps 99 & 63 == 35.
        (true, 35u32, 99u32, 3u32),
    ] {
        let width = if wave64 { 64 } else { 32 };
        let mut words = Vec::new();
        words.extend(s_mov_lit(6, ptr_lane));
        words.extend(s_mov_lit(7, reload_lane));
        words.extend(s_mov_lit(8, data_lane));
        // Spill TablePtr32 (s0) into ptr_lane of uninitialized entry VGPR v5.
        words.extend(v_writelane(5, 0, 6));
        // Spill ordinary scalar data (s1) into sibling data_lane of the same v5.
        words.extend(v_writelane(5, 1, 8));
        // Reload TablePtr32 using wrapped constant SGPR s7 -> s10, zero high word s11.
        words.extend(v_readlane(10, 5, 7));
        words.push(s_mov_const(11, 128));
        words.extend(s_load(0, 12, 10, 0));
        // Reload ordinary sibling data lane -> s13.
        words.extend(v_readlane(13, 5, 8));
        words.push(v_mov_const(0, 128));
        words.push(v_mov_sgpr(1, 12));
        words.extend(global_store(0, 1, 20, 0));
        words.push(v_mov_sgpr(1, 13));
        words.extend(global_store(0, 1, 20, 4));
        words.push(0xBF81_0000);

        let prog = build(&words, wave64);
        let module = emit_compute_root(
            &prog,
            &no_io(),
            &spill_table_root(),
            &spill_table_bindings(),
            [width, 1, 1],
            0,
        )
        .unwrap_or_else(|e| panic!("wave64={wave64} emit failed: {e:?}"));
        assert_eq!(module.required_subgroup_size, Some(width));

        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE, EXPECTED_TABLE_WORD);
        let push = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            DATA,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, width as usize, &mut mem);
        assert_eq!(mem[&OUT], EXPECTED_TABLE_WORD, "wave64={wave64} table load");
        assert_eq!(mem[&(OUT + 4)], DATA, "wave64={wave64} sibling lane data");
    }

    // Also test constant-SGPR lane indices (k = 2, data = 5) and overwrite
    // clearing provenance so subsequent ordinary VALU on v5 succeeds.
    // Using const SGPRs keeps `v_writelane_b32`/`v_readlane_b32` in the IR
    // (bypassing `ir::unspill`).
    let mut overwrite_words = Vec::new();
    overwrite_words.extend(s_mov_lit(6, 2));
    overwrite_words.extend(s_mov_lit(7, 5));
    overwrite_words.extend(v_writelane(5, 0, 6)); // spill s0 into lane 2
    overwrite_words.extend(v_writelane(5, 1, 7)); // spill s1 into lane 5
    overwrite_words.extend(v_writelane(5, 1, 6)); // overwrite lane 2 with ordinary data s1
    overwrite_words.push(v_add_nc_u32(6, 1, 5)); // now legal: no live pointer lane in v5
    overwrite_words.extend(v_readlane(13, 6, 6));
    overwrite_words.push(v_mov_const(0, 128));
    overwrite_words.push(v_mov_sgpr(1, 13));
    overwrite_words.extend(global_store(0, 1, 20, 0));
    overwrite_words.push(0xBF81_0000);
    let prog = build(&overwrite_words, false);
    let module = emit_compute_root(
        &prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [32, 1, 1],
        0,
    )
    .expect("overwrite clears lane provenance");
    assert_eq!(module.required_subgroup_size, Some(32));
    let mut mem = std::collections::BTreeMap::new();
    let push = [
        TABLE as u32,
        (TABLE >> 32) as u32,
        123,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 32, &mut mem);
    assert_eq!(mem[&OUT], 246);
}

#[test]
fn table_ptr_spill_across_branch_and_loop_vgpr_phi() {
    const TABLE: u64 = 0x0000_0001_0000_3000;
    const OUT: u64 = 0x0000_0002_0000_5000;
    const TABLE_WORD: u32 = 0x1357_9BDF;

    // 1. Branch diamond: both arms spill TablePtr32 to lane 2 and distinct data to lane 5.
    // Using const SGPRs (s6 = 2, s7 = 5) keeps `v_writelane_b32`/`v_readlane_b32` in the IR.
    let mut branch_words = Vec::new();
    branch_words.extend(s_mov_lit(6, 2));
    branch_words.extend(s_mov_lit(7, 5));
    branch_words.push(s_cmp_eq_u32(1, 128)); // if s1 == 0
    branch_words.push(s_cbranch_scc0(7)); // jump to else (+7 dwords)
    // then:
    branch_words.extend(v_writelane(5, 0, 6)); // spill s0 into lane 2
    branch_words.extend(s_mov_lit(9, 0x1111_2222));
    branch_words.extend(v_writelane(5, 9, 7)); // spill 0x1111_2222 into lane 5
    branch_words.push(s_branch(6)); // jump to merge (+6 dwords)
    // else:
    branch_words.extend(v_writelane(5, 0, 6)); // spill s0 into lane 2
    branch_words.extend(s_mov_lit(9, 0x3333_4444));
    branch_words.extend(v_writelane(5, 9, 7)); // spill 0x3333_4444 into lane 5
    // merge: VGPR phi for v5 preserves Ptr(Table(0)) at lane 2
    branch_words.extend(v_readlane(10, 5, 6));
    branch_words.push(s_mov_const(11, 128));
    branch_words.extend(s_load(0, 12, 10, 0));
    branch_words.extend(v_readlane(13, 5, 7));
    branch_words.push(v_mov_const(0, 128));
    branch_words.push(v_mov_sgpr(1, 12));
    branch_words.extend(global_store(0, 1, 20, 0));
    branch_words.push(v_mov_sgpr(1, 13));
    branch_words.extend(global_store(0, 1, 20, 4));
    branch_words.push(0xBF81_0000);
    let prog = build(&branch_words, false);
    let module = emit_compute_root(
        &prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [32, 1, 1],
        0,
    )
    .expect("branch VGPR phi spill");
    assert_eq!(module.required_subgroup_size, Some(32));
    for (cond, want_data) in [(0u32, 0x1111_2222u32), (1u32, 0x3333_4444u32)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE, TABLE_WORD);
        let push = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            cond,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, 32, &mut mem);
        assert_eq!(mem[&OUT], TABLE_WORD, "branch cond={cond} table load");
        assert_eq!(mem[&(OUT + 4)], want_data, "branch cond={cond} data lane");
    }

    // 2. Loop: spill TablePtr32 into lane 2 before loop; loop increments lane 5
    //    three times and reloads TablePtr32 inside the loop body & after exit.
    let mut loop_words = Vec::new();
    loop_words.extend(s_mov_lit(6, 2));
    loop_words.extend(s_mov_lit(7, 5));
    loop_words.extend(v_writelane(5, 0, 6)); // spill s0 into lane 2
    loop_words.push(s_mov_const(9, 128)); // s9 = 0 (counter)
    loop_words.extend(v_writelane(5, 9, 7)); // spill counter into lane 5
    // loop header:
    loop_words.extend(v_readlane(14, 5, 7));
    loop_words.push(0x800E_810E); // s_add_u32 s14, s14, 1
    loop_words.extend(v_writelane(5, 14, 7));
    loop_words.push(s_cmp_eq_u32(14, 128 + 3)); // until counter == 3
    loop_words.push(s_cbranch_scc0(-7)); // back to loop header (rel = -7 dwords)
    // exit: reload pointer from lane 2 and counter from lane 5
    loop_words.extend(v_readlane(10, 5, 6));
    loop_words.push(s_mov_const(11, 128));
    loop_words.extend(s_load(0, 12, 10, 0));
    loop_words.extend(v_readlane(13, 5, 7));
    loop_words.push(v_mov_const(0, 128));
    loop_words.push(v_mov_sgpr(1, 12));
    loop_words.extend(global_store(0, 1, 20, 0));
    loop_words.push(v_mov_sgpr(1, 13));
    loop_words.extend(global_store(0, 1, 20, 4));
    loop_words.push(0xBF81_0000);
    let loop_prog = build(&loop_words, true);
    let loop_mod = emit_compute_root(
        &loop_prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [64, 1, 1],
        0,
    )
    .expect("loop VGPR phi spill wave64");
    assert_eq!(loop_mod.required_subgroup_size, Some(64));
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(TABLE, TABLE_WORD);
    let push = [
        TABLE as u32,
        (TABLE >> 32) as u32,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv_wave(&loop_mod.words, &push, 64, &mut mem);
    assert_eq!(mem[&OUT], TABLE_WORD, "loop table load");
    assert_eq!(mem[&(OUT + 4)], 3, "loop counter lane");
}

#[test]
fn table_ptr_writelane_readlane_refusals() {
    let root = spill_table_root();
    let bindings = spill_table_bindings();

    let lane_sgpr = s_mov_lit(6, 2);
    let spill_v5 = v_writelane(5, 0, 6);
    let mixed_branch = |tail: &[u32]| -> Vec<u32> {
        let mut w = vec![
            lane_sgpr[0],
            lane_sgpr[1],
            s_cmp_eq_u32(1, 128),
            s_cbranch_scc0(3),
            spill_v5[0],
            spill_v5[1],
            s_branch(2),
            v_writelane(5, 1, 6)[0],
            v_writelane(5, 1, 6)[1],
        ];
        w.extend_from_slice(tail);
        w.push(0xBF81_0000);
        w
    };

    let mut cases: Vec<(&str, Vec<u32>)> = vec![
        (
            "writelane root pointer with dynamic lane",
            vec![
                v_writelane(5, 0, 1)[0],
                v_writelane(5, 0, 1)[1],
                0xBF81_0000,
            ],
        ),
        (
            "writelane root pointer as lane index",
            vec![
                v_writelane(5, 1, 0)[0],
                v_writelane(5, 1, 0)[1],
                0xBF81_0000,
            ],
        ),
        (
            "writelane dynamic lane onto pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_writelane(5, 1, 1)[0],
                v_writelane(5, 1, 1)[1],
                0xBF81_0000,
            ],
        ),
        (
            "readlane dynamic lane from pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_readlane(10, 5, 1)[0],
                v_readlane(10, 5, 1)[1],
                0xBF81_0000,
            ],
        ),
        (
            "readlane mixed lane from branch VGPR phi",
            mixed_branch(&[v_readlane(10, 5, 6)[0], v_readlane(10, 5, 6)[1]]),
        ),
        (
            "VALU reading mixed branch VGPR phi",
            mixed_branch(&[v_add_nc_u32(6, 128 + 1, 5)]),
        ),
        (
            "readlane pointer into VCC_LO",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_readlane(crate::ir::VCC as u32, 5, 6)[0],
                v_readlane(crate::ir::VCC as u32, 5, 6)[1],
                0xBF81_0000,
            ],
        ),
        (
            "readlane pointer into EXEC_LO",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_readlane(crate::ir::EXEC as u32, 5, 6)[0],
                v_readlane(crate::ir::EXEC as u32, 5, 6)[1],
                0xBF81_0000,
            ],
        ),
        (
            "readlane pointer into M0",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_readlane(crate::ir::M0 as u32, 5, 6)[0],
                v_readlane(crate::ir::M0 as u32, 5, 6)[1],
                0xBF81_0000,
            ],
        ),
        (
            "readlane pointer into Ty::Bool SGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_readlane(10, 5, 6)[0],
                v_readlane(10, 5, 6)[1],
                s_mov_const(11, 128),
                0xBEFE_040A, // s_mov_b64 exec, s[10:11] -> promotes s10 to Ty::Bool
                0xBF81_0000,
            ],
        ),
        (
            "v_add_nc_u32 reading pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_add_nc_u32(7, 128 + 1, 5),
                0xBF81_0000,
            ],
        ),
        (
            "v_mov_b32 reading pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_mov_sgpr(7, 256 + 5),
                0xBF81_0000,
            ],
        ),
        (
            "global_store reading pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                v_mov_const(0, 128),
                global_store(0, 5, 20, 0)[0],
                global_store(0, 5, 20, 0)[1],
                0xBF81_0000,
            ],
        ),
        (
            "v_readfirstlane_b32 reading pointer-bearing VGPR",
            vec![
                lane_sgpr[0],
                lane_sgpr[1],
                spill_v5[0],
                spill_v5[1],
                0x7E14_0505, // v_readfirstlane_b32 s10, v5
                0xBF81_0000,
            ],
        ),
    ];

    for (label, words) in cases.drain(..) {
        assert_eq!(
            root_refusal(&build(&words, false), &no_io(), &root, &bindings),
            "table pointer read as data",
            "{label}"
        );
    }
}

#[test]
fn table_ptr32_and_scalar_wave64_unspill_via_s_mov_b64() {
    const TABLE_ADDR: u64 = 0x0000_0004_0000_4000;
    const OUT_ADDR: u64 = 0x0000_0005_0000_5000;
    const SIBLING: u32 = 0xCAFE_BABE;

    // `s2` is TablePtr32, `s3` is an ordinary root constant.
    // Inline-constant lanes 0 and 1 cause `ir::unspill` in wave64 to fold
    // save & reload of `s[2:3]` into synthetic `s_mov_b64` instructions.
    let root = RootBlock::layout(
        &[
            RootShape::Table(1),
            RootShape::Constants(2),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings = [
        (2u8, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (3u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];

    let mut words = Vec::new();
    words.extend(v_writelane(5, 2, 128)); // spill TablePtr32 (s2) -> lane 0
    words.extend(v_writelane(5, 3, 129)); // spill scalar (s3) -> lane 1
    words.extend(s_mov_lit(2, 0)); // clobber s2
    words.extend(s_mov_lit(3, 0)); // clobber s3
    words.extend(v_readlane(2, 5, 128)); // reload TablePtr32 (s2) <- lane 0
    words.extend(v_readlane(3, 5, 129)); // reload scalar (s3) <- lane 1
    words.push(s_mov_sgpr(8, 2));
    words.push(s_mov_const(9, 128)); // hi = 0
    words.extend(s_load(0x00, 12, 8, 0)); // s_load_dword s12, s[8:9], 0
    words.push(v_mov_const(0, 128));
    words.push(v_mov_sgpr(1, 12));
    words.extend(global_store(0, 1, 20, 0)); // loaded table word
    words.push(v_mov_sgpr(1, 3));
    words.extend(global_store(0, 1, 20, 4)); // sibling scalar dword
    words.push(0xBF81_0000);

    let prog = build(&words, true);
    assert!(
        prog.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "s_mov_b64"),
        "expected ir::unspill to fold (TablePtr32, scalar) into s_mov_b64"
    );
    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [64, 1, 1], 0)
        .expect("wave64 unspilled (TablePtr32, scalar) s_mov_b64 must emit cleanly");
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(TABLE_ADDR, 0x1234_5678);
    let push = [
        TABLE_ADDR as u32,
        (TABLE_ADDR >> 32) as u32,
        SIBLING,
        0,
        OUT_ADDR as u32,
        (OUT_ADDR >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 64, &mut mem);
    assert_eq!(mem[&OUT_ADDR], 0x1234_5678);
    assert_eq!(mem[&(OUT_ADDR + 4)], SIBLING);

    // Refusals: s_mov_b64 copying TablePtr32 into EXEC, VCC, or via ordinary
    // copy into EXEC/VCC must fail closed with "table pointer read as data".
    for (label, bad_words) in [
        (
            "table ptr s_mov_b64 to exec",
            vec![0xBEFE_0402, 0xBF81_0000],
        ),
        ("table ptr s_mov_b64 to vcc", vec![0xBEEA_0402, 0xBF81_0000]),
        (
            "table ptr s_mov_b64 ordinary then exec",
            vec![0xBE84_0402, 0xBEFE_0404, 0xBF81_0000],
        ),
        (
            "table ptr s_mov_b64 ordinary then vcc",
            vec![0xBE84_0402, 0xBEEA_0404, 0xBF81_0000],
        ),
    ] {
        assert_eq!(
            root_refusal(&build(&bad_words, true), &no_io(), &root, &bindings),
            "table pointer read as data",
            "{label}"
        );
    }
}

fn has_inst(program: &Program, name: &str) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| inst.name() == name)
}

#[test]
fn table_ptr_pair_const_hi_spilled_across_branch_and_loop_phi() {
    const TABLE: u64 = 0x0000_0001_0000_6000;
    const OUT: u64 = 0x0000_0002_0000_7000;
    const TABLE_WORD: u32 = 0x2468_ACE0;

    // 1. Branch diamond: both arms spill (s0: TablePtr32, s4: const 0) into lanes
    //    2 and 3 of v5, and write distinct values into lane 5. Const SGPR lanes
    //    (s6 = 2, s7 = 3, s8 = 5) keep v_writelane_b32/v_readlane_b32 in the IR.
    let mut branch_words = Vec::new();
    branch_words.extend(s_mov_lit(6, 2));
    branch_words.extend(s_mov_lit(7, 3));
    branch_words.extend(s_mov_lit(8, 5));
    branch_words.push(s_mov_const(4, 128)); // s4 = 0 (high word)
    branch_words.push(s_cmp_eq_u32(1, 128)); // if s1 == 0
    branch_words.push(s_cbranch_scc0(9)); // jump to else (+9 dwords)
    // then (+9 dwords):
    branch_words.extend(v_writelane(5, 0, 6)); // 2: spill lo -> lane 2
    branch_words.extend(v_writelane(5, 4, 7)); // 2: spill hi (0) -> lane 3
    branch_words.extend(s_mov_lit(9, 0xAAAA_1111)); // 2
    branch_words.extend(v_writelane(5, 9, 8)); // 2: spill data -> lane 5
    branch_words.push(s_branch(8)); // 1: jump to merge (+8 dwords)
    // else (+8 dwords):
    branch_words.extend(v_writelane(5, 0, 6)); // 2: spill lo -> lane 2
    branch_words.extend(v_writelane(5, 4, 7)); // 2: spill hi (0) -> lane 3
    branch_words.extend(s_mov_lit(9, 0xBBBB_2222)); // 2
    branch_words.extend(v_writelane(5, 9, 8)); // 2: spill data -> lane 5
    // merge: reload (s10, s11) via v_readlane_b32 and consume via s_load_dwordx8
    branch_words.extend(v_readlane(10, 5, 6));
    branch_words.extend(v_readlane(11, 5, 7));
    branch_words.extend(s_load(0x03, 12, 10, 0));
    branch_words.extend(v_readlane(22, 5, 8));
    branch_words.push(v_mov_const(0, 128));
    branch_words.push(v_mov_sgpr(1, 12));
    branch_words.extend(global_store(0, 1, 20, 0));
    branch_words.push(v_mov_sgpr(1, 22));
    branch_words.extend(global_store(0, 1, 20, 4));
    branch_words.push(0xBF81_0000);

    let branch_prog = build(&branch_words, false);
    assert!(has_inst(&branch_prog, "v_writelane_b32"));
    assert!(has_inst(&branch_prog, "v_readlane_b32"));
    let branch_mod = emit_compute_root(
        &branch_prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [32, 1, 1],
        0,
    )
    .expect("branch VGPR phi const hi spill");
    validate_vulkan_spirv("table_ptr_pair_const_hi_branch_phi", &branch_mod.words);
    for (cond, want_data) in [(0u32, 0xAAAA_1111u32), (1u32, 0xBBBB_2222u32)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE, TABLE_WORD);
        let push = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            cond,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&branch_mod.words, &push, 32, &mut mem);
        assert_eq!(
            mem[&OUT], TABLE_WORD,
            "branch cond={cond} s_load_dwordx8[0]"
        );
        assert_eq!(mem[&(OUT + 4)], want_data, "branch cond={cond} data lane");
    }

    // 2. Loop VGPR phi: spill (s0: TablePtr32, s4: const 0) into lanes 2 and 3
    //    before the loop; loop writes a dynamic counter to lane 5 (a DIFFERENT
    //    lane of v5); exit reloads (s10, s11) via v_readlane_b32 and consumes
    //    them in s_load_dwordx8.
    let mut loop_words = Vec::new();
    loop_words.extend(s_mov_lit(6, 2));
    loop_words.extend(s_mov_lit(7, 3));
    loop_words.extend(s_mov_lit(8, 5));
    loop_words.push(s_mov_const(4, 128)); // s4 = 0 (high word)
    loop_words.extend(v_writelane(5, 0, 6)); // spill lo -> lane 2
    loop_words.extend(v_writelane(5, 4, 7)); // spill hi (0) -> lane 3
    loop_words.push(s_mov_const(9, 128)); // s9 = 0 (counter)
    loop_words.extend(v_writelane(5, 9, 8)); // spill counter -> lane 5
    // loop header:
    loop_words.extend(v_readlane(14, 5, 8)); // 2
    loop_words.push(0x800E_810E); // 1: s_add_u32 s14, s14, 1
    loop_words.extend(v_writelane(5, 14, 8)); // 2: dynamic write to lane 5 only
    loop_words.push(s_cmp_eq_u32(14, 128 + 3)); // 1: until counter == 3
    loop_words.push(s_cbranch_scc0(-7)); // 1: back to loop header (-7 dwords)
    // exit: reload (s10, s11) and execute s_load_dwordx8
    loop_words.extend(v_readlane(10, 5, 6));
    loop_words.extend(v_readlane(11, 5, 7));
    loop_words.extend(s_load(0x03, 12, 10, 0));
    loop_words.extend(v_readlane(22, 5, 8));
    loop_words.push(v_mov_const(0, 128));
    loop_words.push(v_mov_sgpr(1, 12));
    loop_words.extend(global_store(0, 1, 20, 0));
    loop_words.push(v_mov_sgpr(1, 22));
    loop_words.extend(global_store(0, 1, 20, 4));
    loop_words.push(0xBF81_0000);

    let loop_prog = build(&loop_words, true);
    assert!(has_inst(&loop_prog, "v_writelane_b32"));
    assert!(has_inst(&loop_prog, "v_readlane_b32"));
    let loop_mod = emit_compute_root(
        &loop_prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [64, 1, 1],
        0,
    )
    .expect("loop VGPR phi const hi spill wave64");
    validate_vulkan_spirv("table_ptr_pair_const_hi_loop_phi", &loop_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(TABLE, TABLE_WORD);
    let push = [
        TABLE as u32,
        (TABLE >> 32) as u32,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv_wave(&loop_mod.words, &push, 64, &mut mem);
    assert_eq!(mem[&OUT], TABLE_WORD, "loop s_load_dwordx8[0]");
    assert_eq!(mem[&(OUT + 4)], 3, "loop counter lane");
}

#[test]
fn table_ptr_pair_const_hi_chained_reload_and_s_mov_forwarding() {
    const TABLE: u64 = 0x0000_0001_0000_8000;
    const OUT: u64 = 0x0000_0002_0000_9000;
    const TABLE_WORD: u32 = 0x1122_3344;

    // Spill (s0, s4=0) -> v5 lanes 2,3; reload -> s10,s11; forward via s_mov_b32
    // -> s14,s15; spill s15 -> v6 lane 4; reload -> s17; forward pair via
    // s_mov_b64 s[18:19], s[16:17]; consume s[18:19] in s_load_dwordx8.
    let mut words = Vec::new();
    words.extend(s_mov_lit(6, 2));
    words.extend(s_mov_lit(7, 3));
    words.extend(s_mov_lit(8, 4));
    words.push(s_mov_const(4, 128)); // s4 = 0
    words.extend(v_writelane(5, 0, 6)); // spill lo -> v5 lane 2
    words.extend(v_writelane(5, 4, 7)); // spill hi (0) -> v5 lane 3
    words.extend(v_readlane(10, 5, 6)); // reload lo -> s10
    words.extend(v_readlane(11, 5, 7)); // reload hi -> s11
    words.push(s_mov_sgpr(14, 10)); // s_mov_b32 s14, s10
    words.push(s_mov_sgpr(15, 11)); // s_mov_b32 s15, s11
    words.extend(v_writelane(6, 15, 8)); // chained spill hi -> v6 lane 4
    words.push(s_mov_sgpr(16, 14)); // s_mov_b32 s16, s14
    words.extend(v_readlane(17, 6, 8)); // chained reload hi -> s17
    words.push(0xBE92_0410); // s_mov_b64 s[18:19], s[16:17]
    words.extend(s_load(0x03, 12, 18, 0));
    words.push(v_mov_const(0, 128));
    words.push(v_mov_sgpr(1, 12));
    words.extend(global_store(0, 1, 20, 0));
    words.push(0xBF81_0000);

    let prog = build(&words, false);
    assert!(has_inst(&prog, "v_writelane_b32"));
    assert!(has_inst(&prog, "v_readlane_b32"));
    assert!(has_inst(&prog, "s_mov_b64"));
    let module = emit_compute_root(
        &prog,
        &no_io(),
        &spill_table_root(),
        &spill_table_bindings(),
        [32, 1, 1],
        0,
    )
    .expect("chained reload and s_mov_b32/s_mov_b64 forwarding");
    validate_vulkan_spirv("table_ptr_pair_const_hi_chained_fwd", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(TABLE, TABLE_WORD);
    let push = [
        TABLE as u32,
        (TABLE >> 32) as u32,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 32, &mut mem);
    assert_eq!(mem[&OUT], TABLE_WORD);
}

#[test]
fn table_ptr_pair_const_hi_spill_refusals() {
    let root = spill_table_root();
    let bindings = spill_table_bindings();

    let preamble = |mut w: Vec<u32>| -> Vec<u32> {
        let mut out = Vec::new();
        out.extend(s_mov_lit(6, 2)); // lo lane
        out.extend(s_mov_lit(7, 3)); // hi lane
        out.extend(s_mov_lit(8, 5)); // aux lane
        out.push(s_mov_const(4, 128)); // s4 = 0
        out.append(&mut w);
        out.push(0xBF81_0000);
        out
    };

    // 1. Dynamic-lane v_writelane_b32 clobbering the high-word spill VGPR v5.
    //    Keep lo in a separate VGPR v4 so the dynamic-lane write does not taint
    //    the TablePtr32 provenance first (which would refuse as read-as-data).
    let dyn_lane_clobber = preamble({
        let mut w = Vec::new();
        w.extend(v_writelane(4, 0, 6)); // spill lo -> v4 lane 2
        w.extend(v_writelane(5, 4, 7)); // spill hi (0) -> v5 lane 3
        w.extend(v_writelane(5, 2, 1)); // dynamic lane s1 clobbers v5
        w.extend(v_readlane(10, 4, 6));
        w.extend(v_readlane(11, 5, 7));
        w.extend(s_load(0x03, 12, 10, 0));
        w
    });

    // 2. Conflicting constants (0 vs 1) on a VGPR phi merge for the hi lane.
    let conflicting_consts = preamble({
        let mut w = Vec::new();
        w.push(s_cmp_eq_u32(1, 128));
        w.push(s_cbranch_scc0(5)); // jump to else (+5 dwords)
        // then:
        w.extend(v_writelane(5, 0, 6)); // 2
        w.extend(v_writelane(5, 4, 7)); // 2: hi = 0
        w.push(s_branch(5)); // 1: jump to merge (+5 dwords)
        // else:
        w.push(s_mov_const(9, 129)); // 1: s9 = 1
        w.extend(v_writelane(5, 0, 6)); // 2
        w.extend(v_writelane(5, 9, 7)); // 2: hi = 1
        // merge:
        w.extend(v_readlane(10, 5, 6));
        w.extend(v_readlane(11, 5, 7));
        w.extend(s_load(0x03, 12, 10, 0));
        w
    });

    // 3. Constant (0) vs dynamic (s1) on a VGPR phi merge for the hi lane.
    let const_vs_dyn = preamble({
        let mut w = Vec::new();
        w.push(s_cmp_eq_u32(1, 128));
        w.push(s_cbranch_scc0(5)); // jump to else (+5 dwords)
        // then:
        w.extend(v_writelane(5, 0, 6)); // 2
        w.extend(v_writelane(5, 4, 7)); // 2: hi = 0
        w.push(s_branch(4)); // 1: jump to merge (+4 dwords)
        // else:
        w.extend(v_writelane(5, 0, 6)); // 2
        w.extend(v_writelane(5, 1, 7)); // 2: hi = dynamic s1
        // merge:
        w.extend(v_readlane(10, 5, 6));
        w.extend(v_readlane(11, 5, 7));
        w.extend(s_load(0x03, 12, 10, 0));
        w
    });

    // 4. Loop backedge overwriting the spilled hi lane (lane 3) with a dynamic value.
    //    If intermediate Const(0) leaked into `consts` before lane fixpoint converged,
    //    reload inside/after the loop would falsely accept.
    let loop_clobber_hi = preamble({
        let mut w = Vec::new();
        w.extend(v_writelane(5, 0, 6)); // spill lo -> lane 2
        w.extend(v_writelane(5, 4, 7)); // spill hi (0) -> lane 3
        w.push(s_mov_const(9, 128)); // counter = 0
        // loop header:
        w.push(0x8009_8109); // 1: s_add_u32 s9, s9, 1
        w.extend(v_writelane(5, 9, 7)); // 2: overwrite hi lane (3) with dynamic counter!
        w.push(s_cmp_eq_u32(9, 128 + 3)); // 1
        w.push(s_cbranch_scc0(-5)); // 1: back to loop header (-5 dwords)
        // exit:
        w.extend(v_readlane(10, 5, 6));
        w.extend(v_readlane(11, 5, 7));
        w.extend(s_load(0x03, 12, 10, 0));
        w
    });

    // 5. Same as (4), except reloading (s10, s11) and consuming them INSIDE the
    //    loop header BEFORE the backedge overwrites lane 3.
    let loop_header_reload_before_clobber = preamble({
        let mut w = Vec::new();
        w.extend(v_writelane(5, 0, 6)); // spill lo -> lane 2
        w.extend(v_writelane(5, 4, 7)); // spill hi (0) -> lane 3
        w.push(s_mov_const(9, 128)); // counter = 0
        // loop header:
        w.extend(v_readlane(10, 5, 6)); // 2: reload lo
        w.extend(v_readlane(11, 5, 7)); // 2: reload hi BEFORE backedge clobber
        w.extend(s_load(0x03, 12, 10, 0)); // 2: must refuse with table pointer high word
        w.push(0x8009_8109); // 1: s_add_u32 s9, s9, 1
        w.extend(v_writelane(5, 9, 7)); // 2: overwrite hi lane (3) with dynamic counter!
        w.push(s_cmp_eq_u32(9, 128 + 3)); // 1
        w.push(s_cbranch_scc0(-11)); // 1: back to loop header (-11 dwords)
        w
    });

    for (label, words) in [
        ("dynamic-lane writelane clobber", dyn_lane_clobber),
        ("conflicting constants 0 vs 1 phi", conflicting_consts),
        ("constant 0 vs dynamic phi", const_vs_dyn),
        ("loop backedge clobbers hi lane", loop_clobber_hi),
        (
            "loop header reload before backedge clobber",
            loop_header_reload_before_clobber,
        ),
    ] {
        let prog = build(&words, false);
        assert!(has_inst(&prog, "v_writelane_b32"), "{label}");
        assert!(has_inst(&prog, "v_readlane_b32"), "{label}");
        assert_eq!(
            root_refusal(&prog, &no_io(), &root, &bindings),
            "table pointer high word",
            "{label}"
        );
    }

    // 6. Block-0 entry_preheader VGPR phi: the backedge writes Const(0) into
    //    lane 3 of v5, while block 0 enters from the uninitialized program input
    //    v5 (Bottom). Without threading `entry_preheader` into
    //    `augment_root_const_u32`, the phi would falsely see only the backedge
    //    Const(0) and accept.
    let entry_preheader_words = [
        s_mov_sgpr(9, 1), // 0: stripped entry pre-block
        // loop header (promoted to block 0):
        s_mov_lit(7, 3)[0], // 4: hi lane = 3 (const SGPR keeps readlane/writelane)
        s_mov_lit(7, 3)[1],
        s_mov_const(4, 128),     // 12: s4 = 0
        s_mov_sgpr(10, 0),       // 16: s10 = TablePtr32 (s0)
        v_readlane(11, 5, 7)[0], // 20: reads v5 phi (entry input is Bottom!)
        v_readlane(11, 5, 7)[1],
        s_load(0x03, 12, 10, 0)[0], // 28: must refuse with table pointer high word
        s_load(0x03, 12, 10, 0)[1],
        v_writelane(5, 4, 7)[0], // 36: backedge writes Const(0) to lane 3
        v_writelane(5, 4, 7)[1],
        s_cmp_eq_u32(1, 128), // 44
        s_cbranch_scc0(-12),  // 48: back to loop header (offset 4)
        0xBF81_0000,          // 52
    ];
    let entry_prog = promote_loop_header_to_entry(build(&entry_preheader_words, false));
    assert!(crate::cfg::plan(&entry_prog).expect("plan").entry_preheader);
    assert!(has_inst(&entry_prog, "v_writelane_b32"));
    assert!(has_inst(&entry_prog, "v_readlane_b32"));
    assert_eq!(
        root_refusal(&entry_prog, &no_io(), &root, &bindings),
        "table pointer high word",
        "entry_preheader VGPR phi must meet Bottom program input"
    );
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn v_readfirstlane(sdst: u32, vsrc: u32) -> u32 {
    0x7E00_0400 | (sdst << 17) | (256 + vsrc)
}

#[test]
fn mixed_heap_and_heap_hi_data_phi_wave32_and_wave64() {
    use crate::spirv::{HeapBinding, HeapKind};

    const HEAP_BASE: u64 = 0x0000_0003_0000_2000;
    const OUT_ADDR: u64 = 0x0000_0004_0000_6000;
    const HEAP_WORD: u32 = 0x55AA_1234;

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings_ptr32 = [
        (8u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    let bindings_lohi = [
        (8u8, SgprBinding::Heap(HeapBinding::Lo { field: 0 })),
        (9u8, SgprBinding::Heap(HeapBinding::Hi { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];

    // 1. Positive (1-SGPR HeapPtr32, wave32 & wave64):
    //    `then` uses s12 as Heap(0) SMEM base (s_load_dwordx4), while `else`
    //    reuses s12 for ordinary data `42`. At the merge block s12 is a live
    //    mixed Heap(0)/data phi that is never dereferenced or promoted to Bool.
    let mut ptr32_words = Vec::new();
    ptr32_words.push(s_cmp_eq_u32(1, 128)); // if s1 == 0
    ptr32_words.push(s_cbranch_scc0(5)); // jump to else (+5 dwords)
    // then (+5 dwords):
    ptr32_words.push(s_mov_sgpr(12, 8)); // 1: s12 = HeapPtr32
    ptr32_words.push(s_mov_const(13, 128)); // 1: s13 = 0
    ptr32_words.extend(s_load(0x02, 16, 12, 0)); // 2: s_load_dwordx4 s[16:19], s[12:13], null
    ptr32_words.push(s_branch(2)); // 1: jump to merge (+2 dwords)
    // else (+2 dwords):
    ptr32_words.push(s_mov_const(12, 128 + 42)); // 1: s12 = 42
    ptr32_words.push(s_mov_const(16, 128 + 7)); // 1: s16 = 7
    // merge: read mixed phi s12 as ordinary data (never SMEM base / Bool).
    ptr32_words.push(sop2(0x00, 14, 12, 129)); // s_add_u32 s14, s12, 1
    ptr32_words.push(v_mov_const(0, 128));
    ptr32_words.push(v_mov_sgpr(1, 16));
    ptr32_words.extend(global_store(0, 1, 20, 0));
    ptr32_words.push(v_mov_sgpr(1, 14));
    ptr32_words.extend(global_store(0, 1, 20, 4));
    ptr32_words.push(0xBF81_0000);

    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let prog = build(&ptr32_words, wave64);
        let module = emit_compute_root(
            &prog,
            &no_io(),
            &root,
            &bindings_ptr32,
            [lanes as u32, 1, 1],
            0,
        )
        .unwrap_or_else(|e| panic!("mixed HeapPtr32 data phi wave64={wave64}: {e:?}"));
        validate_vulkan_spirv(
            if wave64 {
                "mixed_heap_ptr32_data_phi_w64"
            } else {
                "mixed_heap_ptr32_data_phi_w32"
            },
            &module.words,
        );
        for (cond, want0, want1) in [
            (0u32, HEAP_WORD, (HEAP_BASE as u32).wrapping_add(1)),
            (1u32, 7, 43),
        ] {
            let mut memory = HashMap::new();
            memory.insert(HEAP_BASE, HEAP_WORD);
            let mut env = root_interp::Env {
                push: vec![
                    HEAP_BASE as u32,
                    (HEAP_BASE >> 32) as u32,
                    256,
                    0,
                    cond,
                    0,
                    OUT_ADDR as u32,
                    (OUT_ADDR >> 32) as u32,
                ],
                memory,
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            assert_eq!(
                env.memory[&OUT_ADDR], want0,
                "ptr32 wave64={wave64} cond={cond} w0"
            );
            assert_eq!(
                env.memory[&(OUT_ADDR + 4)],
                want1,
                "ptr32 wave64={wave64} cond={cond} w1"
            );
        }
    }

    // 2. Positive (2-SGPR HeapLo + HeapHi, wave32 & wave64):
    //    `then` puts Heap(0) in s12 and HeapHi(0) in s13 and loads through
    //    s[12:13]; `else` writes ordinary data into both s12 and s13. After
    //    merge both mixed phis (Heap and HeapHi) are read as ordinary data.
    let mut lohi_words = Vec::new();
    lohi_words.push(s_cmp_eq_u32(1, 128));
    lohi_words.push(s_cbranch_scc0(5)); // jump to else (+5 dwords)
    // then (+5 dwords):
    lohi_words.push(s_mov_sgpr(12, 8)); // 1: s12 = HeapLo
    lohi_words.push(s_mov_sgpr(13, 9)); // 1: s13 = HeapHi
    lohi_words.extend(s_load(0x02, 16, 12, 0)); // 2: s_load_dwordx4 s[16:19], s[12:13], null
    lohi_words.push(s_branch(3)); // 1: jump to merge (+3 dwords)
    // else (+3 dwords):
    lohi_words.push(s_mov_const(12, 128 + 10)); // 1: s12 = 10
    lohi_words.push(s_mov_const(13, 128 + 20)); // 1: s13 = 20
    lohi_words.push(s_mov_const(16, 128 + 9)); // 1: s16 = 9
    // merge:
    lohi_words.push(sop2(0x00, 14, 12, 13)); // s_add_u32 s14, s12, s13
    lohi_words.push(v_mov_const(0, 128));
    lohi_words.push(v_mov_sgpr(1, 16));
    lohi_words.extend(global_store(0, 1, 20, 0));
    lohi_words.push(v_mov_sgpr(1, 14));
    lohi_words.extend(global_store(0, 1, 20, 4));
    lohi_words.push(0xBF81_0000);

    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let prog = build(&lohi_words, wave64);
        let module = emit_compute_root(
            &prog,
            &no_io(),
            &root,
            &bindings_lohi,
            [lanes as u32, 1, 1],
            0,
        )
        .unwrap_or_else(|e| panic!("mixed HeapLo/HeapHi data phi wave64={wave64}: {e:?}"));
        validate_vulkan_spirv(
            if wave64 {
                "mixed_heap_lohi_data_phi_w64"
            } else {
                "mixed_heap_lohi_data_phi_w32"
            },
            &module.words,
        );
        for (cond, want0, want1) in [
            (
                0u32,
                HEAP_WORD,
                (HEAP_BASE as u32).wrapping_add((HEAP_BASE >> 32) as u32),
            ),
            (1u32, 9, 30),
        ] {
            let mut memory = HashMap::new();
            memory.insert(HEAP_BASE, HEAP_WORD);
            let mut env = root_interp::Env {
                push: vec![
                    HEAP_BASE as u32,
                    (HEAP_BASE >> 32) as u32,
                    256,
                    0,
                    cond,
                    0,
                    OUT_ADDR as u32,
                    (OUT_ADDR >> 32) as u32,
                ],
                memory,
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            assert_eq!(
                env.memory[&OUT_ADDR], want0,
                "lohi wave64={wave64} cond={cond} w0"
            );
            assert_eq!(
                env.memory[&(OUT_ADDR + 4)],
                want1,
                "lohi wave64={wave64} cond={cond} w1"
            );
        }
    }

    // 3. Positive (entry_preheader block-0 mixed Heap + HeapHi phis):
    //    Entry input is Heap(0)/HeapHi(0) in s8/s9; loop backedge writes
    //    ordinary constants into s8/s9; never dereferenced as SMEM base.
    let entry_heap_phi_words = [
        s_mov_sgpr(15, 1), // 0: stripped entry pre-block
        // loop header (promoted to block 0):
        sop2(0x00, 14, 8, 9), // 4: s_add_u32 s14, s8, s9 (reads entry/backedge phis)
        s_mov_const(8, 128 + 11), // 8: overwrite s8 with data 11
        s_mov_const(9, 128 + 22), // 12: overwrite s9 with data 22
        s_cmp_eq_u32(1, 128), // 16
        s_cbranch_scc0(-5),   // 20: back to offset 4
        v_mov_const(0, 128),  // 24
        v_mov_sgpr(1, 14),    // 28
        global_store(0, 1, 20, 0)[0], // 32
        global_store(0, 1, 20, 0)[1], // 36
        0xBF81_0000,          // 40
    ];
    let entry_prog = promote_loop_header_to_entry(build(&entry_heap_phi_words, false));
    assert!(crate::cfg::plan(&entry_prog).expect("plan").entry_preheader);
    let entry_mod = emit_compute_root(&entry_prog, &no_io(), &root, &bindings_lohi, [32, 1, 1], 0)
        .expect("entry_preheader mixed Heap/HeapHi data phi must emit cleanly");
    validate_vulkan_spirv("mixed_heap_entry_preheader_phi", &entry_mod.words);

    // 4. Negative controls (all must stay fail-closed):
    // 4a. Dereferenced mixed Heap(0) + data phi as SMEM base.
    let mut deref_heap = Vec::new();
    deref_heap.push(s_cmp_eq_u32(1, 128));
    deref_heap.push(s_cbranch_scc0(2));
    deref_heap.push(s_mov_sgpr(12, 8));
    deref_heap.push(s_branch(1));
    deref_heap.push(s_mov_const(12, 128 + 42));
    deref_heap.push(s_mov_const(13, 128));
    deref_heap.extend(s_load(0x02, 16, 12, 0));
    deref_heap.push(0xBF81_0000);

    // 4b. Dereferenced mixed HeapHi(0) + data phi as SMEM high word.
    let mut deref_heap_hi = Vec::new();
    deref_heap_hi.push(s_cmp_eq_u32(1, 128));
    deref_heap_hi.push(s_cbranch_scc0(2));
    deref_heap_hi.push(s_mov_sgpr(13, 9));
    deref_heap_hi.push(s_branch(1));
    deref_heap_hi.push(s_mov_const(13, 128 + 42));
    deref_heap_hi.push(s_mov_sgpr(12, 8));
    deref_heap_hi.extend(s_load(0x02, 16, 12, 0));
    deref_heap_hi.push(0xBF81_0000);

    // 4c. Mixed Heap(0) phi copied via s_mov_b32 then dereferenced as SMEM base.
    let mut copied_deref_heap = Vec::new();
    copied_deref_heap.push(s_cmp_eq_u32(1, 128));
    copied_deref_heap.push(s_cbranch_scc0(2));
    copied_deref_heap.push(s_mov_sgpr(12, 8));
    copied_deref_heap.push(s_branch(1));
    copied_deref_heap.push(s_mov_const(12, 128 + 42));
    copied_deref_heap.push(s_mov_sgpr(14, 12));
    copied_deref_heap.push(s_mov_const(15, 128));
    copied_deref_heap.extend(s_load(0x02, 16, 14, 0));
    copied_deref_heap.push(0xBF81_0000);

    // 4d. Mixed Heap(0) phi promoted to Ty::Bool via s_mov_b32 exec_lo.
    let mut bool_promoted_heap = Vec::new();
    bool_promoted_heap.push(s_cmp_eq_u32(1, 128));
    bool_promoted_heap.push(s_cbranch_scc0(2));
    bool_promoted_heap.push(s_mov_sgpr(12, 8));
    bool_promoted_heap.push(s_branch(1));
    bool_promoted_heap.push(s_mov_const(12, 128 + 1));
    bool_promoted_heap.push(s_mov_sgpr(crate::ir::EXEC as u32, 12));
    bool_promoted_heap.push(0xBF81_0000);

    // 4e. Pure Heap(0) and HeapHi(0) reads as data, plus pure Heap arithmetic.
    let pure_heap_read = vec![v_mov_sgpr(0, 8), 0xBF81_0000];
    let pure_heap_hi_read = vec![v_mov_sgpr(0, 9), 0xBF81_0000];
    let pure_heap_arith = vec![sop2(0x00, 10, 8, 128 + 4), 0xBF81_0000];

    for (label, words, bindings, expected) in [
        (
            "dereferenced mixed Heap phi",
            deref_heap,
            &bindings_ptr32[..],
            "heap pointer read as data",
        ),
        (
            "dereferenced mixed HeapHi phi",
            deref_heap_hi,
            &bindings_lohi[..],
            "heap pointer read as data",
        ),
        (
            "copied then dereferenced mixed Heap phi",
            copied_deref_heap,
            &bindings_ptr32[..],
            "heap pointer read as data",
        ),
        (
            "mixed Heap phi promoted to Ty::Bool",
            bool_promoted_heap,
            &bindings_ptr32[..],
            "heap pointer read as data",
        ),
        (
            "pure Heap read as data",
            pure_heap_read,
            &bindings_ptr32[..],
            "heap pointer read as data",
        ),
        (
            "pure HeapHi read as data",
            pure_heap_hi_read,
            &bindings_lohi[..],
            "heap pointer read as data",
        ),
        (
            "pure Heap arithmetic",
            pure_heap_arith,
            &bindings_ptr32[..],
            "heap pointer arithmetic",
        ),
    ] {
        assert_eq!(
            root_refusal(&build(&words, false), &no_io(), &root, bindings),
            expected,
            "{label}"
        );
    }
}

#[test]
fn table_ptr32_const_hi_restored_exec_entry_phi_and_algebraic_folds() {
    const TABLE: u64 = 0x0000_0001_0000_A000;
    const OUT: u64 = 0x0000_0002_0000_B000;
    const TABLE_WORD: u32 = 0xCAFE_1357;

    let root = spill_table_root();
    let bindings = spill_table_bindings();

    let run_ok = |label: &str, prog: &Program, wave64: bool| {
        let lanes = if wave64 { 64 } else { 32 };
        let module = emit_compute_root(prog, &no_io(), &root, &bindings, [lanes as u32, 1, 1], 0)
            .unwrap_or_else(|e| panic!("{label} (wave64={wave64}): {e:?}"));
        validate_vulkan_spirv(label, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE, TABLE_WORD);
        let push = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            7, // dynamic push constant s1
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, lanes, &mut mem);
        assert_eq!(mem[&OUT], TABLE_WORD, "{label}");
    };

    // 1. Restored-EXEC v_mov_b32 + v_readfirstlane_b32 (wave32 and wave64):
    //    Narrow EXEC, restore EXEC to all-active, write v5 = 0, readfirstlane -> s11.
    for wave64 in [false, true] {
        let mut w = Vec::new();
        w.push(v_mov_const(2, 128)); // v2 = 0
        w.push(0x7D84_0401); // v_cmp_eq_u32_e32 vcc, s1, v2 (sets vcc)
        if wave64 {
            w.push(sop1(0x24, 16, crate::ir::VCC as u32)); // s_and_saveexec_b64 s[16:17], vcc
            w.push(sop1(0x04, crate::ir::EXEC as u32, 16)); // s_mov_b64 exec, s[16:17] (restored all-active)
        } else {
            w.push(sop1(0x3C, 16, crate::ir::VCC as u32)); // s_and_saveexec_b32 s16, vcc_lo
            w.push(s_mov_sgpr(crate::ir::EXEC as u32, 16)); // s_mov_b32 exec_lo, s16 (restored all-active)
        }
        w.push(v_mov_const(5, 128)); // v5 = 0 under restored all-active EXEC
        w.push(s_mov_sgpr(10, 0)); // s10 = TablePtr32
        w.push(v_readfirstlane(11, 5)); // s11 = v_readfirstlane_b32(v5) == 0
        w.extend(s_load(0x03, 12, 10, 0));
        w.push(v_mov_const(0, 128));
        w.push(v_mov_sgpr(1, 12));
        w.extend(global_store(0, 1, 20, 0));
        w.push(0xBF81_0000);
        let prog = build(&w, wave64);
        run_ok(
            if wave64 {
                "table_hi_restored_exec_vmov_readfirstlane_w64"
            } else {
                "table_hi_restored_exec_vmov_readfirstlane_w32"
            },
            &prog,
            wave64,
        );
    }

    // 2. Restored-EXEC v_mov_b32 + v_writelane_b32 (other lane) + v_readlane_b32:
    //    Initialize v5 uniformly to 0 under restored all-active EXEC, overwrite
    //    lane 5 with dynamic s1, and read untouched lane 3 as TablePtr32 high word.
    {
        let mut w = Vec::new();
        w.extend(s_mov_lit(6, 5)); // dynamic-write lane = 5
        w.extend(s_mov_lit(7, 3)); // hi-word lane = 3
        w.push(v_mov_const(2, 128));
        w.push(0x7D84_0401); // v_cmp_eq_u32_e32 vcc, s1, v2
        w.push(sop1(0x3C, 16, crate::ir::VCC as u32)); // narrow EXEC
        w.push(s_mov_sgpr(crate::ir::EXEC as u32, 16)); // restore all-active EXEC
        w.push(v_mov_const(5, 128)); // v5 = uniform 0
        w.extend(v_writelane(5, 1, 6)); // clobber lane 5 only with dynamic s1
        w.push(s_mov_sgpr(10, 0));
        w.extend(v_readlane(11, 5, 7)); // lane 3 is still Const(0)!
        w.extend(s_load(0x03, 12, 10, 0));
        w.push(v_mov_const(0, 128));
        w.push(v_mov_sgpr(1, 12));
        w.extend(global_store(0, 1, 20, 0));
        w.push(0xBF81_0000);
        let prog = build(&w, false);
        assert!(has_inst(&prog, "v_writelane_b32"));
        assert!(has_inst(&prog, "v_readlane_b32"));
        run_ok(
            "table_hi_restored_exec_vmov_writelane_readlane",
            &prog,
            false,
        );
    }

    // 3. Block-0 entry_preheader scalar phi (uninitialized entry SGPR + const 0 backedge):
    {
        let entry_words = [
            s_mov_sgpr(9, 1), // 0: stripped entry pre-block
            // loop header (promoted to block 0):
            s_mov_sgpr(10, 0),            // 4: s10 = TablePtr32
            s_load(0x03, 12, 10, 0)[0],   // 8: s11 is block-0 scalar phi (uninit entry, 0 backedge)
            s_load(0x03, 12, 10, 0)[1],   // 12
            s_mov_const(11, 128),         // 16: backedge sets s11 = 0
            s_cmp_eq_u32(1, 128),         // 20
            s_cbranch_scc0(-6),           // 24: back to offset 4
            v_mov_const(0, 128),          // 28
            v_mov_sgpr(1, 12),            // 32
            global_store(0, 1, 20, 0)[0], // 36
            global_store(0, 1, 20, 0)[1], // 40
            0xBF81_0000,                  // 44
        ];
        let entry_prog = promote_loop_header_to_entry(build(&entry_words, false));
        assert!(crate::cfg::plan(&entry_prog).expect("plan").entry_preheader);
        let module = emit_compute_root(&entry_prog, &no_io(), &root, &bindings, [32, 1, 1], 0)
            .expect("entry_preheader uninit+const0 scalar phi must emit cleanly");
        validate_vulkan_spirv("table_hi_entry_preheader_scalar_phi", &module.words);
    }

    // 4. Unknown-operand algebraic folds feeding TablePtr32 high word:
    let fold_cases: [(&str, Vec<u32>); 8] = [
        (
            "table_hi_fold_lshl_zero",
            vec![sop2(0x1E, 11, 128, 1)], // s_lshl_b32 s11, 0, s1 -> 0
        ),
        (
            "table_hi_fold_lshr_zero",
            vec![sop2(0x20, 11, 128, 1)], // s_lshr_b32 s11, 0, s1 -> 0
        ),
        (
            "table_hi_fold_ashr_zero",
            vec![sop2(0x22, 11, 128, 1)], // s_ashr_i32 s11, 0, s1 -> 0
        ),
        (
            "table_hi_fold_bfe_u32_width0",
            vec![sop2(0x27, 11, 1, 128)], // s_bfe_u32 s11, s1, 0 -> 0
        ),
        (
            "table_hi_fold_bfe_i32_width0",
            vec![sop2(0x28, 11, 1, 128 + 5)], // s_bfe_i32 s11, s1, 5 (width=0) -> 0
        ),
        (
            "table_hi_fold_or_b32_all_ones",
            vec![sop2(0x10, 11, 1, 193)], // s_or_b32 s11, s1, -1 -> u32::MAX
        ),
        (
            "table_hi_fold_or_b64_all_ones",
            vec![
                s_mov_sgpr(4, 1),
                s_mov_sgpr(5, 1),
                sop2(0x11, 6, 4, 193), // s_or_b64 s[6:7], s[4:5], -1 -> (u32::MAX, u32::MAX)
                s_mov_sgpr(11, 7),
            ],
        ),
        (
            "table_hi_fold_cselect_same_const",
            vec![
                s_mov_const(4, 128),  // s4 = 0
                s_cmp_eq_u32(1, 128), // dynamic scc
                sop2(0x0A, 11, 4, 4), // s_cselect_b32 s11, s4, s4 -> 0
            ],
        ),
    ];
    for (label, hi_insts) in fold_cases {
        let mut w = Vec::new();
        w.push(s_mov_sgpr(10, 0));
        w.extend(hi_insts);
        w.extend(s_load(0x03, 12, 10, 0));
        w.push(v_mov_const(0, 128));
        w.push(v_mov_sgpr(1, 12));
        w.extend(global_store(0, 1, 20, 0));
        w.push(0xBF81_0000);
        run_ok(label, &build(&w, false), false);
    }

    // 5. Negative fail-closed controls (must refuse "table pointer high word"):
    // 5a. v_mov_b32 under NARROWED (not all-active) EXEC + v_readfirstlane_b32.
    let narrowed_vmov = vec![
        v_mov_const(2, 128),
        0x7D84_0401,                           // v_cmp_eq_u32_e32 vcc, s1, v2
        sop1(0x3C, 16, crate::ir::VCC as u32), // narrow EXEC (not restored!)
        v_mov_const(5, 128),                   // v5 = 0 under narrowed EXEC
        s_mov_sgpr(10, 0),
        v_readfirstlane(11, 5),
        s_load(0x03, 12, 10, 0)[0],
        s_load(0x03, 12, 10, 0)[1],
        0xBF81_0000,
    ];
    // 5b. s_lshr_b32 with dynamic LHS shifted by 0 (NOT 0 >> x).
    let dyn_lshr = vec![
        s_mov_sgpr(10, 0),
        sop2(0x20, 11, 1, 128),
        s_load(0x03, 12, 10, 0)[0],
        s_load(0x03, 12, 10, 0)[1],
        0xBF81_0000,
    ];
    // 5c. s_bfe_u32 with non-zero width (width = 1, offset = 0 => 0x0001_0000).
    let nonzero_bfe = vec![
        s_mov_sgpr(10, 0),
        s_mov_lit(4, 0x0001_0000)[0],
        s_mov_lit(4, 0x0001_0000)[1],
        sop2(0x27, 11, 1, 4),
        s_load(0x03, 12, 10, 0)[0],
        s_load(0x03, 12, 10, 0)[1],
        0xBF81_0000,
    ];
    // 5d. s_cselect_b32(s1, s1) where s1 is non-constant.
    let nonconst_cselect = vec![
        s_mov_sgpr(10, 0),
        s_cmp_eq_u32(1, 128),
        sop2(0x0A, 11, 1, 1),
        s_load(0x03, 12, 10, 0)[0],
        s_load(0x03, 12, 10, 0)[1],
        0xBF81_0000,
    ];
    for (label, words) in [
        ("narrowed-EXEC v_mov_b32 + v_readfirstlane", narrowed_vmov),
        ("s_lshr_b32 dynamic LHS", dyn_lshr),
        ("s_bfe_u32 width 1", nonzero_bfe),
        ("s_cselect_b32 non-const same_val", nonconst_cselect),
    ] {
        assert_eq!(
            root_refusal(&build(&words, false), &no_io(), &root, &bindings),
            "table pointer high word",
            "{label}"
        );
    }

    // 5e. Block-0 entry_preheader scalar phi where entry SGPR is a bound push
    //     constant (s1) and backedge writes 0: must refuse "table pointer high word".
    let entry_bound_words = [
        s_mov_sgpr(9, 1), // 0: stripped entry pre-block
        // loop header (promoted to block 0):
        s_mov_sgpr(10, 0),          // 4: s10 = TablePtr32
        s_mov_sgpr(11, 1),          // 8: s11 = s1 (bound Constant entry input vs 0 backedge!)
        s_load(0x03, 12, 10, 0)[0], // 12
        s_load(0x03, 12, 10, 0)[1], // 16
        s_mov_const(1, 128),        // 20: backedge overwrites s1 = 0
        s_cmp_eq_u32(9, 128),       // 24
        s_cbranch_scc0(-7),         // 28: back to offset 4
        0xBF81_0000,                // 32
    ];
    let entry_bound_prog = promote_loop_header_to_entry(build(&entry_bound_words, false));
    assert!(
        crate::cfg::plan(&entry_bound_prog)
            .expect("plan")
            .entry_preheader
    );
    assert_eq!(
        root_refusal(&entry_bound_prog, &no_io(), &root, &bindings),
        "table pointer high word",
        "entry_preheader scalar phi with bound Constant entry input must refuse"
    );
}

#[test]
fn collect_const_u32_smov_b64_propagates_halves_independently() {
    let words = [
        s_mov_sgpr(4, 0),         // s4 = dynamic
        s_mov_const(5, 128 + 17), // s5 = 17
        sop1(0x04, 10, 4),        // s_mov_b64 s[10:11], s[4:5] (dyn lo, const hi)
        s_mov_const(6, 128 + 34), // s6 = 34
        s_mov_sgpr(7, 1),         // s7 = dynamic
        sop1(0x04, 12, 6),        // s_mov_b64 s[12:13], s[6:7] (const lo, dyn hi)
        sop1(0x04, 14, 255),      // s_mov_b64 s[14:15], literal
        0x1234_5678,              // literal
        sop1(0x04, 16, 193),      // s_mov_b64 s[16:17], -1 (inline_int64)
        sop1(0x04, 18, 125),      // s_mov_b64 s[18:19], null
        s_mov_const(20, 128 + 7), // s20 = 7 (reused in synthetic special-reg reads below)
        0xBF81_0000,              // s_endpgm
    ];
    let mut prog = build(&words, false);
    let const_u32 = super::exec::collect_const_u32(&prog, false);

    let mov64_writes = |p: &Program, dst_lo: u8| -> (Value, Value) {
        let inst = p.blocks[0]
            .insts
            .iter()
            .find(|i| {
                i.name() == "s_mov_b64"
                    && matches!(
                        i.writes.as_slice(),
                        [(Reg::S(lo), _), (Reg::S(hi), _)] if *lo == dst_lo && *hi == dst_lo + 1
                    )
            })
            .unwrap_or_else(|| panic!("missing s_mov_b64 writing s[{dst_lo}:{}]", dst_lo + 1));
        (inst.writes[0].1, inst.writes[1].1)
    };

    // Even pairs: each known half propagates independently without requiring the other.
    let (s10, s11) = mov64_writes(&prog, 10);
    assert_eq!(
        const_u32.get(&s10),
        None,
        "non-const lo must stay non-const"
    );
    assert_eq!(const_u32.get(&s11), Some(&17), "const hi must propagate");

    let (s12, s13) = mov64_writes(&prog, 12);
    assert_eq!(const_u32.get(&s12), Some(&34), "const lo must propagate");
    assert_eq!(
        const_u32.get(&s13),
        None,
        "non-const hi must stay non-const"
    );

    // Existing pair-constant forms remain unchanged.
    let (s14, s15) = mov64_writes(&prog, 14);
    assert_eq!(const_u32.get(&s14), Some(&0x1234_5678));
    assert_eq!(const_u32.get(&s15), Some(&0));

    let (s16, s17) = mov64_writes(&prog, 16);
    assert_eq!(const_u32.get(&s16), Some(&u32::MAX));
    assert_eq!(const_u32.get(&s17), Some(&u32::MAX));

    let (s18, s19) = mov64_writes(&prog, 18);
    assert_eq!(const_u32.get(&s18), Some(&0));
    assert_eq!(const_u32.get(&s19), Some(&0));

    // Synthetic IR checks: odd ordinary pair and special-register guards
    // (feeding a known constant Value into VCC/EXEC/M0 reads so the guards are
    // actually exercised rather than passing vacuously).
    let dyn_val = input_reg(&prog, Reg::S(0));
    let const_val = prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "s_mov_b32" && i.writes == [(Reg::S(20), i.writes[0].1)])
        .expect("s20 = 7")
        .writes[0]
        .1;
    let template = prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "s_mov_b64")
        .expect("s_mov_b64 template")
        .clone();
    let mut next_val = Value(
        prog.blocks[0]
            .insts
            .iter()
            .flat_map(|i| i.writes.iter().map(|&(_, v)| v.0))
            .max()
            .unwrap_or(0)
            + 100,
    );
    let mut push_syn = |dst_lo: u8, src_code: u8, lo_v: Value, hi_v: Value| -> (Value, Value) {
        let mut inst = template.clone();
        inst.fields = crate::gfx10::Fields::Sop {
            dst: Some(crate::gfx10::Operand::Scalar {
                code: dst_lo,
                dwords: 2,
            }),
            src: vec![crate::gfx10::Operand::Scalar {
                code: src_code,
                dwords: 2,
            }],
            imm: None,
        };
        inst.reads = vec![(Reg::S(src_code), lo_v), (Reg::S(src_code + 1), hi_v)];
        let out_lo = next_val;
        next_val = Value(next_val.0 + 1);
        let out_hi = next_val;
        next_val = Value(next_val.0 + 1);
        inst.writes = vec![(Reg::S(dst_lo), out_lo), (Reg::S(dst_lo + 1), out_hi)];
        prog.blocks[0].insts.push(inst);
        (out_lo, out_hi)
    };

    let (odd_lo, odd_hi) = push_syn(30, 15, dyn_val, const_val);
    let (vcc_lo, vcc_hi) = push_syn(32, crate::ir::VCC, const_val, const_val);
    let (exec_lo, exec_hi) = push_syn(34, crate::ir::EXEC, const_val, const_val);
    let (m0_lo_dst, m0_lo_hi_dst) = push_syn(36, crate::ir::M0, const_val, dyn_val);
    let (m0_hi_lo_dst, m0_hi_dst) = push_syn(38, crate::ir::M0 - 1, dyn_val, const_val);
    let (ord_vcc_lo, ord_vcc_hi) = push_syn(40, crate::ir::VCC - 1, const_val, const_val);
    let (vcc_ord_lo, vcc_ord_hi) = push_syn(42, crate::ir::VCC + 1, const_val, const_val);

    let const_u32 = super::exec::collect_const_u32(&prog, false);
    assert_eq!(const_u32.get(&odd_lo), None);
    assert_eq!(const_u32.get(&odd_hi), Some(&7), "odd pair const hi");
    assert_eq!(const_u32.get(&vcc_lo), None, "VCC lo must not propagate");
    assert_eq!(const_u32.get(&vcc_hi), None, "VCC hi must not propagate");
    assert_eq!(const_u32.get(&exec_lo), None, "EXEC lo must not propagate");
    assert_eq!(const_u32.get(&exec_hi), None, "EXEC hi must not propagate");
    assert_eq!(const_u32.get(&m0_lo_dst), None, "M0 lo must not propagate");
    assert_eq!(const_u32.get(&m0_lo_hi_dst), None);
    assert_eq!(const_u32.get(&m0_hi_lo_dst), None);
    assert_eq!(const_u32.get(&m0_hi_dst), None, "M0 hi must not propagate");
    assert_eq!(const_u32.get(&ord_vcc_lo), Some(&7), "s105 lo is ordinary");
    assert_eq!(
        const_u32.get(&ord_vcc_hi),
        None,
        "VCC_LO hi must not propagate"
    );
    assert_eq!(
        const_u32.get(&vcc_ord_lo),
        None,
        "VCC_HI lo must not propagate"
    );
    assert_eq!(const_u32.get(&vcc_ord_hi), Some(&7), "s108 hi is ordinary");
}

#[test]
fn table_ptr_pair_smov_b64_const_hi_phi_and_dynamic_hi_refusal() {
    const TABLE: u64 = 0x0000_0001_0000_C000;
    const OUT: u64 = 0x0000_0002_0000_D000;
    const TABLE_WORD: u32 = 0x55AA_33CC;
    let root = spill_table_root();
    let bindings = spill_table_bindings();

    // Branch diamond: each arm copies (TablePtr32, const 0) via s_mov_b64
    // into s[10:11]; merge phis s[10:11] and consumes it in s_load_dwordx8.
    let mut words = Vec::new();
    words.push(s_mov_sgpr(4, 0)); // 0: s4 = TablePtr32
    words.push(s_mov_sgpr(6, 0)); // 1: s6 = TablePtr32
    words.push(s_cmp_eq_u32(1, 128)); // 2: if s1 == 0
    words.push(s_cbranch_scc0(3)); // 3: jump to else (+3 dwords -> 7)
    // then (3 dwords: 4..7):
    words.push(s_mov_const(5, 128)); // 4: s5 = 0
    words.push(sop1(0x04, 10, 4)); // 5: s_mov_b64 s[10:11], s[4:5]
    words.push(s_branch(2)); // 6: jump to merge (+2 dwords -> 9)
    // else (2 dwords: 7..9):
    words.push(s_mov_const(7, 128)); // 7: s7 = 0
    words.push(sop1(0x04, 10, 6)); // 8: s_mov_b64 s[10:11], s[6:7]
    // merge (9):
    words.extend(s_load(0x03, 12, 10, 0));
    words.push(v_mov_const(0, 128));
    words.push(v_mov_sgpr(1, 12));
    words.extend(global_store(0, 1, 20, 0));
    words.push(0xBF81_0000);

    let prog = build(&words, false);
    assert!(
        prog.blocks
            .iter()
            .any(|b| b.phis.iter().any(|p| p.reg == Reg::S(11))),
        "expected phi for s11 high word at branch merge"
    );
    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [32, 1, 1], 0)
        .expect("s_mov_b64 (table_lo, const_hi) phi must emit cleanly");
    validate_vulkan_spirv("table_ptr_pair_smov_b64_const_hi_phi", &module.words);
    for cond in [0u32, 1u32] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE, TABLE_WORD);
        let push = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            cond,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, 32, &mut mem);
        assert_eq!(mem[&OUT], TABLE_WORD, "cond={cond}");
    }

    // Negative control: s_mov_b64 of (table_lo, dynamic_hi) must still refuse.
    let mut dyn_words = Vec::new();
    dyn_words.push(s_mov_sgpr(4, 0)); // s4 = TablePtr32
    dyn_words.push(s_mov_sgpr(5, 1)); // s5 = dynamic constant s1
    dyn_words.push(sop1(0x04, 10, 4)); // s_mov_b64 s[10:11], s[4:5]
    dyn_words.extend(s_load(0x03, 12, 10, 0));
    dyn_words.push(0xBF81_0000);
    assert_eq!(
        root_refusal(&build(&dyn_words, false), &no_io(), &root, &bindings),
        "table pointer high word",
        "s_mov_b64 with dynamic hi word must refuse"
    );
}

#[test]
fn root_ptr_data_phi_dead_bool_phi_and_smov_b64_half_matching() {
    use crate::spirv::{HeapBinding, HeapKind};

    const HEAP_BASE: u64 = 0x0000_0003_0000_2000;
    const OUT_ADDR: u64 = 0x0000_0004_0000_6000;

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings = [
        (8u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];

    // 1. Positive: live mixed Heap(0)/data Ty::U32 phi (s12) feeds a DEAD
    //    Ty::Bool phi (s12_dead) that remains in IR without any live consumer
    //    (e.g. dropped by `liveness.rs` when `!uses_exec` or dead-old-dst).
    //    Because dead phis are never emitted, root_ptr_data_phi_allowed must
    //    accept s12.
    let dead_bool_phi_words = |use_bool_phi: bool| -> Vec<u32> {
        let mut w = Vec::new();
        // Diamond 1: s12 = phi(s8 = Heap(0), 42 = data)
        w.push(s_cmp_eq_u32(1, 128)); // 0
        w.push(s_cbranch_scc0(2)); // 1 -> else1 (+2 -> 4)
        w.push(s_mov_sgpr(12, 8)); // 2: s12 = HeapPtr32
        w.push(s_branch(1)); // 3 -> merge1 (+1 -> 5)
        w.push(s_mov_const(12, 128 + 42)); // 4: s12 = 42
        // merge1 (5): keep s12 live as Ty::U32 via s_add_u32.
        w.push(sop2(0x00, 14, 12, 129)); // 5: s_add_u32 s14, s12, 1
        if use_bool_phi {
            // Diamond 2: live Ty::Bool phi consuming s12.
            w.push(s_cmp_eq_u32(1, 129));
            w.push(s_cbranch_scc0(3));
            w.push(v_mov_const(2, 128));
            w.push(0x7D84_0401); // v_cmp_eq_u32_e32 vcc, s1, v2
            w.push(s_mov_sgpr(12, crate::ir::VCC as u32));
            w.push(s_mov_sgpr(crate::ir::EXEC as u32, 12)); // LIVE Bool consumer!
        }
        w.push(v_mov_const(0, 128));
        w.push(v_mov_sgpr(1, 14));
        w.extend(global_store(0, 1, 20, 0));
        w.push(0xBF81_0000);
        w
    };

    let mut dead_prog = build(&dead_bool_phi_words(false), false);
    let merge_idx = dead_prog
        .blocks
        .iter()
        .position(|b| b.phis.iter().any(|p| p.reg == Reg::S(12)))
        .expect("mixed s12 phi block");
    let s12_phi_val = dead_prog.blocks[merge_idx]
        .phis
        .iter()
        .find(|p| p.reg == Reg::S(12))
        .expect("s12 phi")
        .value;
    let dead_bool_val = Value(
        dead_prog
            .blocks
            .iter()
            .flat_map(|b| {
                b.phis.iter().map(|p| p.value.0).chain(
                    b.insts
                        .iter()
                        .flat_map(|i| i.writes.iter().map(|&(_, v)| v.0)),
                )
            })
            .max()
            .unwrap_or(0)
            + 100,
    );
    let pred_count = dead_prog.blocks[merge_idx].preds.len();
    dead_prog.blocks[merge_idx].phis.push(crate::ir::Phi {
        reg: Reg::S(crate::ir::EXEC),
        value: dead_bool_val,
        args: vec![s12_phi_val; pred_count],
    });
    let mask_high = super::exec::mask_high_values(&dead_prog, false);
    let types = value_types(&dead_prog, &HashSet::new(), false, &mask_high);
    let dead_live = super::exec::live_values(&dead_prog, false, false, &HashSet::new());
    assert!(
        !dead_live.contains(&dead_bool_val),
        "injected EXEC phi must be dead"
    );
    assert!(
        types.get(&dead_bool_val).copied() == Some(Ty::Bool),
        "injected EXEC phi must be Ty::Bool"
    );
    let has_bool_phi_taking_u32 = dead_prog.blocks[merge_idx].phis.iter().any(|p| {
        p.value == dead_bool_val
            && p.args.contains(&s12_phi_val)
            && types.get(&s12_phi_val).copied() == Some(Ty::U32)
    });
    assert!(
        has_bool_phi_taking_u32,
        "expected dead s12 Ty::Bool phi taking mixed s12 Ty::U32 phi"
    );
    let module = emit_compute_root(&dead_prog, &no_io(), &root, &bindings, [32, 1, 1], 0)
        .expect("mixed Heap(0)/data phi reaching dead Ty::Bool phi must emit");
    validate_vulkan_spirv("mixed_heap_dead_bool_phi", &module.words);
    for (cond, want) in [(0u32, (HEAP_BASE as u32).wrapping_add(1)), (1u32, 43)] {
        let mut env = root_interp::Env {
            push: vec![
                HEAP_BASE as u32,
                (HEAP_BASE >> 32) as u32,
                256,
                0,
                cond,
                0,
                OUT_ADDR as u32,
                (OUT_ADDR >> 32) as u32,
            ],
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        assert_eq!(env.memory[&OUT_ADDR], want, "dead_bool_phi cond={cond}");
    }

    // 2. Negative control: same mixed phi reaching a LIVE Ty::Bool phi must
    //    still refuse with "heap pointer read as data".
    assert_eq!(
        root_refusal(
            &build(&dead_bool_phi_words(true), false),
            &no_io(),
            &root,
            &bindings
        ),
        "heap pointer read as data",
        "live Ty::Bool phi fed by mixed Heap(0)/data phi must refuse"
    );

    // 3. Positive: s_mov_b64 s[14:15], s[12:13] where s12 is the mixed
    //    Heap(0)/data Ty::U32 phi and the unrelated partner half s13->s15 is
    //    copied to an SMEM base (s16:s17). Must NOT reject s12 because of s15.
    const DATA_WORD: u32 = 0xDEAD_BEEF;
    let smov64_words = |deref_matching_lo: bool| -> Vec<u32> {
        let mut w = Vec::new();
        w.push(s_cmp_eq_u32(1, 128)); // 0
        w.push(s_cbranch_scc0(2)); // 1 -> else (+2 -> 4)
        w.push(s_mov_sgpr(12, 8)); // 2: s12 = HeapPtr32
        w.push(s_branch(1)); // 3 -> merge (+1 -> 5)
        w.push(s_mov_const(12, 128 + 42)); // 4: s12 = 42
        // merge (5): s13 = s20 (low half of ordinary 64-bit address in s[20:21])
        w.push(s_mov_sgpr(13, 20));
        w.push(sop1(0x04, 14, 12)); // s_mov_b64 s[14:15], s[12:13]
        if deref_matching_lo {
            // Matching lo half (s14) feeds an SMEM base -> MUST refuse!
            w.push(s_mov_sgpr(16, 14));
        } else {
            // Unrelated hi half (s15) feeds an SMEM base -> MUST accept!
            w.push(s_mov_sgpr(16, 15));
        }
        w.push(s_mov_sgpr(17, 21));
        w.extend(s_load(0x02, 4, 16, 0)); // s_load_dwordx4 s[4:7], s[16:17], null
        w.push(sop2(0x00, 18, 14, 129)); // s_add_u32 s18, s14, 1 (reads matching lo half)
        w.push(v_mov_const(0, 128));
        w.push(v_mov_sgpr(1, 18));
        w.extend(global_store(0, 1, 20, 4));
        w.push(v_mov_sgpr(1, 4));
        w.extend(global_store(0, 1, 20, 8));
        w.push(0xBF81_0000);
        w
    };

    let smov_prog = build(&smov64_words(false), false);
    let smov_mod = emit_compute_root(&smov_prog, &no_io(), &root, &bindings, [32, 1, 1], 0)
        .expect("s_mov_b64 with unrelated SMEM-base hi half must emit cleanly");
    validate_vulkan_spirv("mixed_heap_smov_b64_unrelated_smem_hi", &smov_mod.words);
    for (cond, want) in [(0u32, (HEAP_BASE as u32).wrapping_add(1)), (1u32, 43)] {
        let mut memory = HashMap::new();
        memory.insert(OUT_ADDR, DATA_WORD);
        let mut env = root_interp::Env {
            push: vec![
                HEAP_BASE as u32,
                (HEAP_BASE >> 32) as u32,
                256,
                0,
                cond,
                0,
                OUT_ADDR as u32,
                (OUT_ADDR >> 32) as u32,
            ],
            memory,
            ..Default::default()
        };
        root_interp::run(&smov_mod.words, &mut env);
        assert_eq!(env.memory[&(OUT_ADDR + 4)], want, "smov64 cond={cond} lo");
        assert_eq!(
            env.memory[&(OUT_ADDR + 8)],
            DATA_WORD,
            "smov64 cond={cond} loaded"
        );
    }

    // 4. Negative control: when the MATCHING lo half (s14) of s_mov_b64 feeds
    //    an SMEM base, must still refuse with "heap pointer read as data".
    assert_eq!(
        root_refusal(
            &build(&smov64_words(true), false),
            &no_io(),
            &root,
            &bindings
        ),
        "heap pointer read as data",
        "s_mov_b64 matching lo half used as SMEM base must refuse"
    );
}

#[test]
fn constant_high_word_survives_an_s_mov_b64_through_codes_above_vcc() {
    const TABLE: u64 = 0x0000_0001_0000_C000;
    const OUT: u64 = 0x0000_0002_0000_D000;
    const WORD: u32 = 0x1357_9BDF;
    let root = spill_table_root();
    let bindings = spill_table_bindings();

    // (pointer, constant high) is copied out to s[112:113] and back, so the
    // high word reaches the load only through two pair copies above VCC.
    let program = |high: u32, copy_back: u32| -> Vec<u32> {
        let mut words = vec![
            high,
            s_mov_sgpr(4, 0),           // s4 = TablePtr32
            sop1(0x04, 112, 4),         // s_mov_b64 s[112:113], s[4:5]
            s_mov_const(4, 128),        // clobber
            s_mov_const(5, 128),        // clobber
            sop1(0x04, copy_back, 112), // s_mov_b64 back
        ];
        words.extend(s_load(0x00, 12, copy_back, 0));
        words.push(v_mov_const(0, 128));
        words.push(v_mov_sgpr(1, 12));
        words.extend(global_store(0, 1, 20, 0));
        words.push(0xBF81_0000);
        words
    };

    for high in [s_mov_const(5, 128), s_mov_const(5, 128 + 9)] {
        for wave64 in [false, true] {
            let prog = build(&program(high, 10), wave64);
            let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [32, 1, 1], 0)
                .expect("constant high word through s[112:113]");
            validate_vulkan_spirv("pair_const_hi_above_vcc", &module.words);
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(TABLE, WORD);
            let push = [
                TABLE as u32,
                (TABLE >> 32) as u32,
                0,
                0,
                OUT as u32,
                (OUT >> 32) as u32,
            ];
            eval_spirv_wave(&module.words, &push, 32, &mut mem);
            assert_eq!(mem[&OUT], WORD, "wave64={wave64}");
        }
    }

    // A high word that is data stays refused through the same copies.
    let prog = build(&program(s_mov_sgpr(5, 1), 10), false);
    assert_eq!(
        root_refusal(&prog, &no_io(), &root, &bindings),
        "table pointer high word"
    );
}

#[test]
fn constant_high_word_above_vcc_is_accepted_for_heap_pointers_too() {
    use crate::spirv::{HeapBinding, HeapKind};

    let root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Constants(1)],
        false,
    )
    .expect("root");
    let bindings = [
        (4u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    let program = |high: u32| -> Vec<u32> {
        let mut words = vec![
            high,
            sop1(0x04, 112, 4), // s_mov_b64 s[112:113], s[4:5]
            sop1(0x04, 10, 112),
        ];
        words.extend(s_load(0x00, 12, 10, 0));
        words.push(0xBF81_0000);
        words
    };
    let prog = build(&program(s_mov_const(5, 128)), false);
    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("heap pointer with a constant high word");
    validate_vulkan_spirv("heap_const_hi_above_vcc", &module.words);

    let prog = build(&program(s_mov_sgpr(5, 1)), false);
    assert_eq!(
        root_refusal(&prog, &no_io(), &root, &bindings),
        "heap pointer high word"
    );
}

/// `if`/`else` that keeps its saved EXEC mask in the pointer's register: the
/// `else` block's phi holds the pointer on the edge that skipped `then`.
struct ElsePhi {
    wave64: bool,
    /// The branch over `then`.
    skip: u32,
    /// The write of EXEC on entering `else`.
    invert: u32,
    /// Inserted before the saveexec.
    before: Option<u32>,
    /// Inserted at the start of the `else` body.
    in_else: Option<u32>,
    /// Inserted between the saveexec and the branch over `then`.
    before_skip: Option<u32>,
    /// Inserted where that branch lands, ahead of the inversion.
    before_invert: Option<u32>,
    /// Inserted between the inversion and the branch over `else`.
    after_invert: Option<u32>,
}

impl ElsePhi {
    fn new(wave64: bool) -> Self {
        let (andn2, exec) = if wave64 { (0x15, 126) } else { (0x14, 126) };
        Self {
            wave64,
            skip: 0xBF88_0000,
            invert: 0x8000_0000 | (andn2 << 23) | (exec << 16) | (126 << 8) | 12,
            before: None,
            in_else: None,
            before_skip: None,
            before_invert: None,
            after_invert: None,
        }
    }

    fn words(&self) -> Vec<u32> {
        let (mov, saveexec) = if self.wave64 {
            (0x04, 0x24)
        } else {
            (0x03, 0x3C)
        };
        let body = 2 + u32::from(self.in_else.is_some());
        let mut w = vec![
            s_mov_const(7, 128),
            v_mov_const(1, 128),
            // v_cmp_gt_u32 vcc, s1, v0: lanes below s1 take `then`.
            0x7C00_0000 | (0xC4 << 17) | 1,
        ];
        w.extend(self.before);
        w.push(sop1(saveexec, 12, 106));
        w.extend(self.before_skip);
        w.extend([self.skip | 2, sop1(mov, 6, 12), v_mov_const(1, 129)]);
        w.extend(self.before_invert);
        w.push(self.invert);
        w.extend(self.after_invert);
        w.push(0xBF88_0000 | body);
        w.extend(self.in_else);
        w.extend([
            v_mov_const(1, 130),
            sop1(mov, 6, 12),
            sop1(mov, 126, 6),
            // v_lshlrev_b32 v2, 2, v0
            (0x1A << 25) | (2 << 17) | 130,
        ]);
        w.extend(global_store(2, 1, 20, 0));
        w.push(0xBF81_0000);
        w
    }
}

#[test]
fn pointer_arm_of_an_else_mask_phi_is_dead() {
    use crate::spirv::{HeapBinding, HeapKind};

    const HEAP: u64 = 0x0000_0003_0000_2000;
    const OUT: u64 = 0x0000_0004_0000_6000;
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            // Two, so no padding precedes the tables.
            RootShape::Constants(2),
            RootShape::Table(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings = |pointer: SgprBinding| {
        vec![
            (6u8, pointer),
            (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
            (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
            (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
        ]
    };
    let heap = bindings(SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }));
    let table = bindings(SgprBinding::TablePtr32 { field: 3, range: 0 });

    for wave64 in [false, true] {
        let width = if wave64 { 64u32 } else { 32 };
        let prog = build(&ElsePhi::new(wave64).words(), wave64);
        for bound in [&heap, &table] {
            let module =
                emit_compute_root(&prog, &thread_id_io(&prog), &root, bound, [width, 1, 1], 0)
                    .expect("dead pointer arm");
            validate_vulkan_spirv("else_mask_phi_dead_pointer_arm", &module.words);
            // No lane, some lanes and every lane take `then`.
            for then in [0, 10, width] {
                let mut push = vec![0u32; root.dwords as usize];
                let RootField::Heap { at, .. } = root.fields[0] else {
                    panic!("heap field");
                };
                push[at as usize..][..3].copy_from_slice(&[HEAP as u32, (HEAP >> 32) as u32, 64]);
                let RootField::Constants { at, .. } = root.fields[1] else {
                    panic!("constants field");
                };
                push[at as usize] = then;
                let RootField::Table { at, .. } = root.fields[2] else {
                    panic!("table field");
                };
                push[at as usize..][..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
                let mut mem = std::collections::BTreeMap::new();
                eval_spirv_wave(&module.words, &push, width as usize, &mut mem);
                for lane in 0..width {
                    assert_eq!(
                        mem[&(OUT + 4 * u64::from(lane))],
                        if lane < then { 1 } else { 2 },
                        "wave64={wave64} then={then} lane={lane}"
                    );
                }
            }
        }
    }
}

#[test]
fn pointer_arm_of_a_mask_phi_stays_refused_unless_provably_dead() {
    use crate::spirv::{HeapBinding, HeapKind};

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings = [
        (6u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    let refused = |shape: ElsePhi| {
        let prog = build(&shape.words(), true);
        root_refusal(&prog, &thread_id_io(&prog), &root, &bindings)
    };
    let base = || ElsePhi::new(true);

    // `exec & ~saved` is zero on the skipping edge, so the consumer runs.
    assert_eq!(
        refused(ElsePhi {
            invert: 0x8A80_0000 | (126 << 16) | (12 << 8) | 126,
            ..base()
        }),
        "heap pointer read as data",
        "reversed andn2"
    );
    // EXEC may already be empty at the saveexec: `saved` may be zero.
    assert_eq!(
        refused(ElsePhi {
            // s_and_b64 exec, exec, vcc
            before: Some(0x8000_0000 | (0x0F << 23) | (126 << 16) | (106 << 8) | 126),
            ..base()
        }),
        "heap pointer read as data",
        "EXEC not provably non-zero"
    );
    // The `else` body reads the register, and the skipping edge reaches it.
    assert_eq!(
        refused(ElsePhi {
            // s_and_b64 s[14:15], s[6:7], exec
            in_else: Some(0x8000_0000 | (0x0F << 23) | (14 << 16) | (126 << 8) | 6),
            ..base()
        }),
        "heap pointer read as data",
        "second consumer"
    );
    // Not the wave's EXEC test: nothing is known about the skipping edge.
    assert_eq!(
        refused(ElsePhi {
            skip: 0xBF84_0000, // s_cbranch_scc0
            ..base()
        }),
        "heap pointer read as data",
        "scalar branch over `then`"
    );
}

/// Every step of the proof reads both halves of a mask: a rewrite of either
/// one between two steps keeps the refusal.
#[test]
fn pointer_arm_of_a_mask_phi_stays_refused_after_a_half_of_exec_is_rewritten() {
    use crate::spirv::{HeapBinding, HeapKind};

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root");
    let bindings = [
        (6u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    // s_mov_b32 exec_lo, 0 and s_mov_b32 exec_hi, 0.
    for (half, code) in [("lo", 126), ("hi", 127)] {
        let write = Some(sop1(0x03, code, 128));
        for (place, shape) in [
            (
                "before the saveexec",
                ElsePhi {
                    before: write,
                    ..ElsePhi::new(true)
                },
            ),
            (
                "before the skip",
                ElsePhi {
                    before_skip: write,
                    ..ElsePhi::new(true)
                },
            ),
            (
                "before the inversion",
                ElsePhi {
                    before_invert: write,
                    ..ElsePhi::new(true)
                },
            ),
            (
                "after the inversion",
                ElsePhi {
                    after_invert: write,
                    ..ElsePhi::new(true)
                },
            ),
        ] {
            let prog = build(&shape.words(), true);
            assert_eq!(
                root_refusal(&prog, &thread_id_io(&prog), &root, &bindings),
                "heap pointer read as data",
                "{half} {place}"
            );
        }
    }
}
