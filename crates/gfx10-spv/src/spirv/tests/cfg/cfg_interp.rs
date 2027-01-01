//! Local SPIR-V interpreter for executing non-dominated CFG modules.

use super::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
enum Type {
    Void,
    Bool,
    Int(u32),
    Float,
    Vector(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32),
}

#[derive(Clone, Debug)]
enum Ptr {
    Var(u32, Vec<u32>),
    Local(u32),
    Phys(u64),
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
        match *self {
            Val::Bits(b, _) => b as u32,
            ref other => panic!("expected Bits, got {other:?}"),
        }
    }
    fn u64(&self) -> u64 {
        match *self {
            Val::Bits(b, _) => b,
            ref other => panic!("expected Bits, got {other:?}"),
        }
    }
    fn bool(&self) -> bool {
        match *self {
            Val::Bool(b) => b,
            ref other => panic!("expected Bool, got {other:?}"),
        }
    }
}

pub(super) struct Env {
    pub push: Vec<u32>,
    pub local_id: [u32; 3],
    pub ballot_bits: u64,
    pub memory: HashMap<u64, u32>,
}

impl Default for Env {
    fn default() -> Self {
        Self {
            push: Vec::new(),
            local_id: [0, 0, 0],
            ballot_bits: 1,
            memory: HashMap::new(),
        }
    }
}

pub(super) fn run(words: &[u32], env: &mut Env) {
    let insts = instructions(words);
    let mut types: HashMap<u32, Type> = HashMap::new();
    let mut globals: HashMap<u32, Val> = HashMap::new();
    let mut vars: HashMap<u32, Val> = HashMap::new();
    let mut builtins: HashMap<u32, u32> = HashMap::new();
    let mut entry = 0u32;
    let mut funcs: HashMap<u32, usize> = HashMap::new();

    let default_of = |types: &HashMap<u32, Type>, ty: u32| -> Val {
        fn build_def(types: &HashMap<u32, Type>, ty: u32) -> Val {
            match &types[&ty] {
                Type::Bool => Val::Bool(false),
                Type::Int(w) => Val::Bits(0, *w),
                Type::Float => Val::Bits(0, 32),
                Type::Vector(el, cnt) => {
                    Val::Comp((0..*cnt).map(|_| build_def(types, *el)).collect())
                }
                Type::Struct(mems) => {
                    Val::Comp(mems.iter().map(|m| build_def(types, *m)).collect())
                }
                Type::Pointer(_) => Val::Ptr(Ptr::Phys(0)),
                Type::Void => Val::Comp(Vec::new()),
            }
        }
        build_def(types, ty)
    };

    let mut i = 0;
    while i < insts.len() {
        let (op, a) = &insts[i];
        match *op {
            15 => entry = a[1],
            71 if a[1] == 11 => {
                builtins.insert(a[0], a[2]);
            }
            19 => _ = types.insert(a[0], Type::Void),
            20 => _ = types.insert(a[0], Type::Bool),
            21 => _ = types.insert(a[0], Type::Int(a[1])),
            22 => _ = types.insert(a[0], Type::Float),
            23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
            30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
            32 => _ = types.insert(a[0], Type::Pointer(a[2])),
            41 => _ = globals.insert(a[1], Val::Bool(true)),
            42 => _ = globals.insert(a[1], Val::Bool(false)),
            43 => {
                let val = match &types[&a[0]] {
                    Type::Int(64) => Val::Bits(u64::from(a[2]) | (u64::from(a[3]) << 32), 64),
                    Type::Int(w) => Val::Bits(u64::from(a[2]), *w),
                    Type::Float => Val::Bits(u64::from(a[2]), 32),
                    other => panic!("unexpected OpConstant type {other:?}"),
                };
                globals.insert(a[1], val);
            }
            1 => {
                globals.insert(a[1], default_of(&types, a[0]));
            }
            59 if !funcs.values().any(|_| false)
                && i < insts
                    .iter()
                    .position(|(o, _)| *o == 54)
                    .unwrap_or(insts.len()) =>
            {
                let Type::Pointer(pointee) = types[&a[0]] else {
                    panic!("OpVariable pointer");
                };
                let val = if builtins.get(&a[1]) == Some(&27) {
                    Val::Comp(
                        env.local_id
                            .iter()
                            .map(|&x| Val::Bits(u64::from(x), 32))
                            .collect(),
                    )
                } else if a[2] == 9 {
                    // PushConstant struct
                    let mut next = 0usize;
                    fn fill_push(
                        types: &HashMap<u32, Type>,
                        ty: u32,
                        push: &[u32],
                        next: &mut usize,
                    ) -> Val {
                        match &types[&ty] {
                            Type::Int(32) => {
                                let v = push.get(*next).copied().unwrap_or(0);
                                *next += 1;
                                Val::Bits(u64::from(v), 32)
                            }
                            Type::Vector(el, cnt) => Val::Comp(
                                (0..*cnt)
                                    .map(|_| fill_push(types, *el, push, next))
                                    .collect(),
                            ),
                            Type::Struct(mems) => Val::Comp(
                                mems.iter()
                                    .map(|m| fill_push(types, *m, push, next))
                                    .collect(),
                            ),
                            other => panic!("push member {other:?}"),
                        }
                    }
                    fill_push(&types, pointee, &env.push, &mut next)
                } else {
                    default_of(&types, pointee)
                };
                vars.insert(a[1], val);
                globals.insert(a[1], Val::Ptr(Ptr::Var(a[1], Vec::new())));
            }
            54 => {
                funcs.insert(a[1], i);
            }
            _ => {}
        }
        i += 1;
    }

    fn call(
        func_id: u32,
        args: Vec<Val>,
        insts: &[(u32, &[u32])],
        types: &HashMap<u32, Type>,
        globals: &HashMap<u32, Val>,
        vars: &mut HashMap<u32, Val>,
        funcs: &HashMap<u32, usize>,
        env: &mut Env,
        steps: &mut usize,
    ) -> Option<Val> {
        let start = funcs[&func_id];
        let mut locals: HashMap<u32, Val> = HashMap::new();
        let mut fn_vars: HashMap<u32, Val> = HashMap::new();
        let mut labels: HashMap<u32, usize> = HashMap::new();
        let mut first = None;
        let mut arg_iter = args.into_iter();
        let mut k = start + 1;
        while insts[k].0 != 56 {
            let (op, a) = &insts[k];
            match *op {
                55 => _ = locals.insert(a[1], arg_iter.next().expect("fn arg")),
                248 => {
                    labels.insert(a[0], k);
                    first.get_or_insert(a[0]);
                }
                _ => {}
            }
            k += 1;
        }
        let get = |locals: &HashMap<u32, Val>, id: u32| -> Val {
            locals
                .get(&id)
                .or_else(|| globals.get(&id))
                .unwrap_or_else(|| panic!("missing id {id}"))
                .clone()
        };
        let mut block = first.expect("entry label");
        let mut prev = 0u32;
        loop {
            let mut pc = labels[&block] + 1;
            let mut phis = Vec::new();
            while insts[pc].0 == 245 {
                let a = insts[pc].1;
                let pair = a[2..]
                    .chunks(2)
                    .find(|p| p[1] == prev)
                    .unwrap_or_else(|| panic!("phi pred {prev} missing in block {block}"));
                phis.push((a[1], get(&locals, pair[0])));
                pc += 1;
            }
            locals.extend(phis);
            loop {
                *steps += 1;
                assert!(*steps < 500_000, "cfg_interp step limit");
                let (op, a) = &insts[pc];
                match *op {
                    246 | 247 => {} // OpLoopMerge / OpSelectionMerge
                    249 => {
                        prev = block;
                        block = a[0];
                        break;
                    }
                    250 => {
                        let cond = get(&locals, a[0]).bool();
                        prev = block;
                        block = if cond { a[1] } else { a[2] };
                        break;
                    }
                    251 => {
                        let sel = get(&locals, a[0]).u32();
                        let mut target = a[1];
                        for pair in a[2..].chunks(2) {
                            if pair[0] == sel {
                                target = pair[1];
                                break;
                            }
                        }
                        prev = block;
                        block = target;
                        break;
                    }
                    253 => return None,
                    254 => return Some(get(&locals, a[0])),
                    57 => {
                        let sub_args = a[3..].iter().map(|&id| get(&locals, id)).collect();
                        let ret = call(
                            a[2], sub_args, insts, types, globals, vars, funcs, env, steps,
                        );
                        if let Some(v) = ret {
                            locals.insert(a[1], v);
                        }
                    }
                    59 if a[2] == 7 => {
                        let Type::Pointer(pointee) = types[&a[0]] else {
                            panic!("fn OpVariable pointer");
                        };
                        let init = match &types[&pointee] {
                            Type::Bool => Val::Bool(false),
                            Type::Int(w) => Val::Bits(0, *w),
                            Type::Float => Val::Bits(0, 32),
                            other => panic!("fn OpVariable pointee {other:?}"),
                        };
                        fn_vars.insert(a[1], init);
                        locals.insert(a[1], Val::Ptr(Ptr::Local(a[1])));
                    }
                    61 => {
                        let val = match get(&locals, a[2]) {
                            Val::Ptr(Ptr::Var(v, path)) => {
                                let mut cur = &vars[&v];
                                for &idx in &path {
                                    let Val::Comp(parts) = cur else {
                                        panic!("load path")
                                    };
                                    cur = &parts[idx as usize];
                                }
                                cur.clone()
                            }
                            Val::Ptr(Ptr::Local(v)) => fn_vars[&v].clone(),
                            Val::Ptr(Ptr::Phys(addr)) => {
                                let Type::Int(w) = types[&a[0]] else {
                                    panic!("phys load ty")
                                };
                                let lo = u64::from(env.memory.get(&addr).copied().unwrap_or(0));
                                if w == 64 {
                                    let hi = u64::from(
                                        env.memory.get(&(addr + 4)).copied().unwrap_or(0),
                                    );
                                    Val::Bits(lo | (hi << 32), 64)
                                } else {
                                    Val::Bits(lo, w)
                                }
                            }
                            other => panic!("OpLoad ptr {other:?}"),
                        };
                        locals.insert(a[1], val);
                    }
                    62 => match get(&locals, a[0]) {
                        Val::Ptr(Ptr::Phys(addr)) => {
                            let val = get(&locals, a[1]).u64();
                            let bits = val as u32;
                            env.memory.insert(addr, bits);
                        }
                        Val::Ptr(Ptr::Local(v)) => {
                            let val = get(&locals, a[1]);
                            fn_vars.insert(v, val);
                        }
                        other => panic!("OpStore ptr {other:?}"),
                    },
                    65 => {
                        let Val::Ptr(Ptr::Var(v, mut path)) = get(&locals, a[2]) else {
                            panic!("OpAccessChain var");
                        };
                        for &idx in &a[3..] {
                            path.push(get(&locals, idx).u32());
                        }
                        locals.insert(a[1], Val::Ptr(Ptr::Var(v, path)));
                    }
                    81 => {
                        let mut val = get(&locals, a[2]);
                        for &idx in &a[3..] {
                            let Val::Comp(parts) = val else {
                                panic!("extract")
                            };
                            val = parts[idx as usize].clone();
                        }
                        locals.insert(a[1], val);
                    }
                    83 => _ = locals.insert(a[1], get(&locals, a[2])),
                    113 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("uconvert")
                        };
                        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64() & mask, w));
                    }
                    120 => _ = locals.insert(a[1], Val::Ptr(Ptr::Phys(get(&locals, a[2]).u64()))),
                    124 => {
                        let w = match types[&a[0]] {
                            Type::Int(w) => w,
                            _ => 32,
                        };
                        locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64(), w));
                    }
                    128 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("iadd")
                        };
                        let sum = get(&locals, a[2])
                            .u64()
                            .wrapping_add(get(&locals, a[3]).u64());
                        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        locals.insert(a[1], Val::Bits(sum & mask, w));
                    }
                    130 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("isub")
                        };
                        let diff = get(&locals, a[2])
                            .u64()
                            .wrapping_sub(get(&locals, a[3]).u64());
                        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        locals.insert(a[1], Val::Bits(diff & mask, w));
                    }
                    132 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("imul")
                        };
                        let product = get(&locals, a[2])
                            .u64()
                            .wrapping_mul(get(&locals, a[3]).u64());
                        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        locals.insert(a[1], Val::Bits(product & mask, w));
                    }
                    194 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("shr")
                        };
                        let v = get(&locals, a[2]).u64() >> get(&locals, a[3]).u64();
                        locals.insert(a[1], Val::Bits(v, w));
                    }
                    165 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).bool() != get(&locals, a[3]).bool()),
                        )
                    }
                    166 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).bool() || get(&locals, a[3]).bool()),
                        )
                    }
                    167 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).bool() && get(&locals, a[3]).bool()),
                        )
                    }
                    168 => _ = locals.insert(a[1], Val::Bool(!get(&locals, a[2]).bool())),
                    169 => {
                        let c = get(&locals, a[2]).bool();
                        let chosen = if c {
                            get(&locals, a[3])
                        } else {
                            get(&locals, a[4])
                        };
                        locals.insert(a[1], chosen);
                    }
                    170 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() == get(&locals, a[3]).u32()),
                        )
                    }
                    171 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() != get(&locals, a[3]).u32()),
                        )
                    }
                    172 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() > get(&locals, a[3]).u32()),
                        )
                    }
                    174 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() >= get(&locals, a[3]).u32()),
                        )
                    }
                    176 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() < get(&locals, a[3]).u32()),
                        )
                    }
                    178 => {
                        _ = locals.insert(
                            a[1],
                            Val::Bool(get(&locals, a[2]).u32() <= get(&locals, a[3]).u32()),
                        )
                    }
                    196 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("shl")
                        };
                        let v = get(&locals, a[2]).u64() << get(&locals, a[3]).u64();
                        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        locals.insert(a[1], Val::Bits(v & mask, w));
                    }
                    197 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("or")
                        };
                        locals.insert(
                            a[1],
                            Val::Bits(get(&locals, a[2]).u64() | get(&locals, a[3]).u64(), w),
                        );
                    }
                    198 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("xor")
                        };
                        locals.insert(
                            a[1],
                            Val::Bits(get(&locals, a[2]).u64() ^ get(&locals, a[3]).u64(), w),
                        );
                    }
                    199 => {
                        let Type::Int(w) = types[&a[0]] else {
                            panic!("and")
                        };
                        locals.insert(
                            a[1],
                            Val::Bits(get(&locals, a[2]).u64() & get(&locals, a[3]).u64(), w),
                        );
                    }
                    224 => {}
                    335 => {
                        let pred = get(&locals, a[3]).bool();
                        locals.insert(a[1], Val::Bool(pred && env.ballot_bits != 0));
                    }
                    339 => {
                        let pred = get(&locals, a[3]).bool();
                        let bits = if pred { env.ballot_bits } else { 0 };
                        locals.insert(
                            a[1],
                            Val::Comp(vec![
                                Val::Bits(bits & 0xFFFF_FFFF, 32),
                                Val::Bits(bits >> 32, 32),
                                Val::Bits(0, 32),
                                Val::Bits(0, 32),
                            ]),
                        );
                    }
                    other => panic!("cfg_interp: unsupported op {other}"),
                }
                pc += 1;
            }
        }
    }

    let mut steps = 0usize;
    call(
        entry,
        Vec::new(),
        &insts,
        &types,
        &globals,
        &mut vars,
        &funcs,
        env,
        &mut steps,
    );
}
