//! RFC 0011 section 7.3's export wrapper, on hand-written modules. Every
//! accepted module is run by a small interpreter (one invocation, the
//! subset of instructions these shaders use) before and after, so the tests
//! assert what the output holds, and the structural assertions are the ones
//! the RFC names (storage classes, pointer types, decorations, the entry
//! point's interface), where the structure is the invariant. With
//! `GANTRY_SPV_DIR` set each module is also dumped and run through
//! `spirv-val --target-env vulkan1.3`.

use std::collections::BTreeMap;

use super::*;

const V1_0: u32 = 0x0001_0000;
const V1_3: u32 = 0x0001_0300;
const V1_4: u32 = 0x0001_0400;
const V1_6: u32 = 0x0001_0600;

const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_KILL: u32 = 252;
const OP_UNREACHABLE: u32 = 255;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_COPY_OBJECT: u32 = 83;
const OP_FUNCTION_CALL: u32 = 57;

// Ids of the hand-written modules.
const VOID: u32 = 1;
const FUNCTION: u32 = 2;
const F32: u32 = 3;
const V4: u32 = 4;
const PTR_V4: u32 = 5;
const PTR_F32: u32 = 6;
const MAIN: u32 = 7;
const ENTRY: u32 = 8;
const ZERO: u32 = 9;
const A: u32 = 10; // 0.25
const B: u32 = 11; // 0.5
const C: u32 = 12; // 0.75
const D: u32 = 13; // 0.125
const VALUE: u32 = 14; // (A, B, C, D)
const VALUE2: u32 = 15; // (D, C, B, A)
const U32: u32 = 16;
const THREE: u32 = 17;
const BOOL: u32 = 18;
const TRUE: u32 = 19;
const FALSE: u32 = 20;
const PRIVATE_PTR: u32 = 21;
const SOURCE: u32 = 22;
const V3: u32 = 23;
const V4U: u32 = 24;
const ARRAY: u32 = 25;
const TWO: u32 = 26;
const STRUCT: u32 = 27;
const PTR_V3: u32 = 28;
const PTR_V4U: u32 = 29;
const PTR_ARRAY: u32 = 30;
const PTR_STRUCT: u32 = 31;
/// The first output variable; the next ones follow it.
const OUT: u32 = 40;
/// The first id a test body may define.
const FIRST: u32 = 60;
const BOUND: u32 = 100;
/// The first decoration group a module's outputs use (one per output index).
const GROUP: u32 = 80;
/// The group a test applies to chosen variables with `decoration_group`.
const OTHER_GROUP: u32 = 95;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;

/// The kind of an output variable.
#[derive(Clone, Copy)]
enum Kind {
    Vec4,
    Vec3,
    Uvec4,
    Array,
    Block,
    /// An `Output` block placed by `OpMemberDecorate ... Location` on its one
    /// `vec4` member, with no `Location` on the variable.
    MemberBlock,
    /// A `vec4` whose `Location` comes only from an `OpDecorationGroup`
    /// (group id `GROUP + index`) applied by `OpGroupDecorate`.
    GroupVec4,
    /// The `MemberBlock` shape with the member's `Location` applied by
    /// `OpGroupMemberDecorate`.
    GroupMemberBlock,
}

/// Where a module declares its `Private` source variable, which
/// `OpCopyMemory` reads.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    None,
    /// Before the `Output` pointer types.
    Early,
    /// After the outputs, so its pointer type is declared after the
    /// `Output` pointer to the same type.
    Late,
}

struct Shader {
    version: u32,
    outputs: Vec<(u32, Kind)>,
    source: Source,
    zero: bool,
    /// Extra `OpDecorate` operands.
    decorations: Vec<Vec<u32>>,
    /// A group (`OTHER_GROUP`) decorated with these words and applied to
    /// these ids by `OpGroupDecorate`.
    decoration_group: Option<(Vec<u32>, Vec<u32>)>,
    /// A second entry point that lists the first output.
    second_entry: bool,
    /// The instructions of the entry function after its first label.
    body: Vec<Vec<u32>>,
}

fn ins(op: u32, args: &[u32]) -> Vec<u32> {
    let mut words = vec![((args.len() as u32 + 1) << 16) | op];
    words.extend_from_slice(args);
    words
}

fn name_words(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .chunks(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

impl Shader {
    fn new(version: u32, outputs: &[(u32, Kind)], body: Vec<Vec<u32>>) -> Self {
        Shader {
            version,
            outputs: outputs.to_vec(),
            source: Source::None,
            zero: true,
            decorations: Vec::new(),
            decoration_group: None,
            second_entry: false,
            body,
        }
    }

    fn out(&self, index: usize) -> u32 {
        OUT + index as u32
    }

    fn words(&self) -> Vec<u32> {
        let mut parts: Vec<Vec<u32>> = Vec::new();
        parts.push(ins(OP_CAPABILITY, &[1]));
        parts.push(ins(14, &[0, 1]));
        let mut interface: Vec<u32> = (0..self.outputs.len()).map(|i| self.out(i)).collect();
        if self.source != Source::None && self.version >= V1_4 {
            interface.push(SOURCE);
        }
        let mut entry = vec![4, MAIN];
        entry.extend(name_words("main"));
        entry.extend(&interface);
        parts.push(ins(OP_ENTRY_POINT, &entry));
        if self.second_entry {
            let mut other = vec![4, MAIN];
            other.extend(name_words("other"));
            other.push(self.out(0));
            parts.push(ins(OP_ENTRY_POINT, &other));
        }
        parts.push(ins(16, &[MAIN, 7]));
        for (index, &(location, kind)) in self.outputs.iter().enumerate() {
            let group = GROUP + index as u32;
            match kind {
                Kind::MemberBlock => {
                    parts.push(ins(
                        OP_MEMBER_DECORATE,
                        &[STRUCT, 0, DECORATION_LOCATION, location],
                    ));
                    continue;
                }
                Kind::GroupVec4 => {
                    parts.push(ins(OP_DECORATION_GROUP, &[group]));
                    parts.push(ins(OP_DECORATE, &[group, DECORATION_LOCATION, location]));
                    parts.push(ins(OP_GROUP_DECORATE, &[group, self.out(index)]));
                    continue;
                }
                Kind::GroupMemberBlock => {
                    parts.push(ins(OP_DECORATION_GROUP, &[group]));
                    parts.push(ins(OP_DECORATE, &[group, DECORATION_LOCATION, location]));
                    parts.push(ins(OP_GROUP_MEMBER_DECORATE, &[group, STRUCT, 0]));
                    continue;
                }
                _ => {}
            }
            parts.push(ins(
                OP_DECORATE,
                &[self.out(index), DECORATION_LOCATION, location],
            ));
        }
        if let Some((decoration, targets)) = &self.decoration_group {
            parts.push(ins(OP_DECORATION_GROUP, &[OTHER_GROUP]));
            let mut words = vec![OTHER_GROUP];
            words.extend(decoration);
            parts.push(ins(OP_DECORATE, &words));
            let mut words = vec![OTHER_GROUP];
            words.extend(targets);
            parts.push(ins(OP_GROUP_DECORATE, &words));
        }
        for decoration in &self.decorations {
            parts.push(ins(OP_DECORATE, decoration));
        }
        parts.push(ins(OP_DECORATE, &[STRUCT, DECORATION_BLOCK]));
        parts.push(ins(19, &[VOID]));
        parts.push(ins(33, &[FUNCTION, VOID]));
        parts.push(ins(OP_TYPE_FLOAT, &[F32, 32]));
        parts.push(ins(OP_TYPE_VECTOR, &[V4, F32, 4]));
        parts.push(ins(OP_TYPE_VECTOR, &[V3, F32, 3]));
        parts.push(ins(OP_TYPE_INT, &[U32, 32, 0]));
        parts.push(ins(OP_TYPE_VECTOR, &[V4U, U32, 4]));
        parts.push(ins(20, &[BOOL]));
        parts.push(ins(OP_CONSTANT, &[U32, TWO, 2]));
        parts.push(ins(28, &[ARRAY, V4, TWO]));
        parts.push(ins(OP_TYPE_STRUCT, &[STRUCT, V4]));
        if self.zero {
            parts.push(ins(OP_CONSTANT, &[F32, ZERO, 0]));
        }
        for (id, bits) in [
            (A, 0x3e80_0000),
            (B, 0x3f00_0000),
            (C, 0x3f40_0000),
            (D, 0x3e00_0000),
        ] {
            parts.push(ins(OP_CONSTANT, &[F32, id, bits]));
        }
        parts.push(ins(44, &[V4, VALUE, A, B, C, D]));
        parts.push(ins(44, &[V4, VALUE2, D, C, B, A]));
        parts.push(ins(OP_CONSTANT, &[U32, THREE, 3]));
        parts.push(ins(41, &[BOOL, TRUE]));
        parts.push(ins(42, &[BOOL, FALSE]));
        let source = [
            ins(OP_TYPE_POINTER, &[PRIVATE_PTR, STORAGE_PRIVATE, V4]),
            ins(OP_VARIABLE, &[PRIVATE_PTR, SOURCE, STORAGE_PRIVATE, VALUE]),
        ];
        if self.source == Source::Early {
            parts.extend(source.clone());
        }
        for (pointer, pointee) in [
            (PTR_V4, V4),
            (PTR_F32, F32),
            (PTR_V3, V3),
            (PTR_V4U, V4U),
            (PTR_ARRAY, ARRAY),
            (PTR_STRUCT, STRUCT),
        ] {
            parts.push(ins(OP_TYPE_POINTER, &[pointer, STORAGE_OUTPUT, pointee]));
        }
        for (index, &(_, kind)) in self.outputs.iter().enumerate() {
            let pointer = match kind {
                Kind::Vec4 => PTR_V4,
                Kind::Vec3 => PTR_V3,
                Kind::Uvec4 => PTR_V4U,
                Kind::Array => PTR_ARRAY,
                Kind::Block | Kind::MemberBlock | Kind::GroupMemberBlock => PTR_STRUCT,
                Kind::GroupVec4 => PTR_V4,
            };
            parts.push(ins(
                OP_VARIABLE,
                &[pointer, self.out(index), STORAGE_OUTPUT],
            ));
        }
        if self.source == Source::Late {
            parts.extend(source);
        }
        parts.push(ins(OP_FUNCTION, &[VOID, MAIN, 0, FUNCTION]));
        parts.push(ins(OP_LABEL, &[ENTRY]));
        parts.extend(self.body.clone());
        parts.push(ins(OP_FUNCTION_END, &[]));
        let mut words = vec![MAGIC, self.version, 0, BOUND, 0];
        words.extend(parts.concat());
        words
    }
}

fn store(pointer: u32, value: u32) -> Vec<u32> {
    ins(OP_STORE, &[pointer, value])
}

fn ret() -> Vec<u32> {
    ins(OP_RETURN, &[])
}

/// Writes `VALUE` to output `variable` whole.
fn whole(variable: u32) -> Vec<Vec<u32>> {
    vec![store(variable, VALUE), ret()]
}

/// `if cond { out = VALUE; return } else { out = VALUE2; <exit> }`: two
/// returns, or a return and the discard `exit`.
fn branch(variable: u32, cond: u32, exit: Option<u32>) -> Vec<Vec<u32>> {
    vec![
        ins(OP_SELECTION_MERGE, &[41, 0]),
        ins(OP_BRANCH_CONDITIONAL, &[cond, 42, 43]),
        ins(OP_LABEL, &[42]),
        store(variable, VALUE),
        ret(),
        ins(OP_LABEL, &[43]),
        store(variable, VALUE2),
        match exit {
            Some(op) => ins(op, &[]),
            None => ret(),
        },
        ins(OP_LABEL, &[41]),
        ins(OP_UNREACHABLE, &[]),
    ]
}

fn insts(words: &[u32]) -> Vec<Inst> {
    split(words).unwrap()
}

/// Dump `words` and run the local validator, when `GANTRY_SPV_DIR`
/// is set and the SDK is installed. CI sets neither.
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
            "SPIR-V dump name `export_wrapper_{name}.spv` written twice with different modules in one process; \
             make the dump name unique per emitted module"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("export_wrapper_{name}.spv"));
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
        "{name}: spirv-val rejected the module: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

// The interpreter: one invocation of `main`, from its first block.

#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Float(f32),
    Bool(bool),
    Uint(u32),
    Vec4([f32; 4]),
}

/// A variable and the component an access chain selected.
type Pointer = (u32, Option<usize>);

fn read(memory: &HashMap<u32, [f32; 4]>, (variable, component): Pointer) -> Value {
    match component {
        None => Value::Vec4(memory[&variable]),
        Some(index) => Value::Float(memory[&variable][index]),
    }
}

fn write(memory: &mut HashMap<u32, [f32; 4]>, (variable, component): Pointer, value: Value) {
    match (component, value) {
        (None, Value::Vec4(vector)) => {
            memory.insert(variable, vector);
        }
        (Some(index), Value::Float(float)) => {
            memory.get_mut(&variable).unwrap()[index] = float;
        }
        other => panic!("interpreter: a store of {other:?}"),
    }
}

/// The value of every `Output` variable, by `Location`, when the
/// invocation returns; `None` when it is discarded.
fn run(words: &[u32]) -> Option<BTreeMap<u32, [f32; 4]>> {
    let module = insts(words);
    let floats: HashSet<u32> = module
        .iter()
        .filter(|inst| inst.op == OP_TYPE_FLOAT)
        .map(|inst| inst.args[0])
        .collect();
    let first_function = module.iter().position(|i| i.op == OP_FUNCTION).unwrap();
    let mut values: HashMap<u32, Value> = HashMap::new();
    let mut memory: HashMap<u32, [f32; 4]> = HashMap::new();
    let mut pointers: HashMap<u32, Pointer> = HashMap::new();
    let mut outputs: Vec<u32> = Vec::new();
    let vector = |values: &HashMap<u32, Value>, id: u32| match values[&id] {
        Value::Vec4(vector) => vector,
        other => panic!("interpreter: {other:?} is not a vector"),
    };
    let float = |values: &HashMap<u32, Value>, id: u32| match values[&id] {
        Value::Float(float) => float,
        other => panic!("interpreter: {other:?} is not a float"),
    };
    for inst in &module[..first_function] {
        let args = &inst.args;
        match inst.op {
            OP_CONSTANT if floats.contains(&args[0]) => {
                values.insert(args[1], Value::Float(f32::from_bits(args[2])));
            }
            OP_CONSTANT => {
                values.insert(args[1], Value::Uint(args[2]));
            }
            44 => {
                let parts = [2, 3, 4, 5].map(|at| float(&values, args[at]));
                values.insert(args[1], Value::Vec4(parts));
            }
            41 | 42 => {
                values.insert(args[1], Value::Bool(inst.op == 41));
            }
            OP_VARIABLE => {
                let initial = args.get(3).map_or([0.0; 4], |&id| vector(&values, id));
                memory.insert(args[1], initial);
                pointers.insert(args[1], (args[1], None));
                if args[2] == STORAGE_OUTPUT {
                    outputs.push(args[1]);
                }
            }
            _ => {}
        }
    }
    let function = module
        .iter()
        .find(|inst| inst.op == OP_ENTRY_POINT)
        .unwrap()
        .args[1];
    let start = module
        .iter()
        .position(|inst| inst.op == OP_FUNCTION && inst.args[1] == function)
        .unwrap();
    let labels: HashMap<u32, usize> = module
        .iter()
        .enumerate()
        .skip(start)
        .filter(|(_, inst)| inst.op == OP_LABEL)
        .map(|(at, inst)| (inst.args[0], at))
        .collect();
    let mut at = start + 1;
    loop {
        let inst = &module[at];
        let args = &inst.args;
        at += 1;
        match inst.op {
            OP_LABEL | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_LINE => {}
            OP_BRANCH => at = labels[&args[0]],
            OP_BRANCH_CONDITIONAL => {
                let Value::Bool(taken) = values[&args[0]] else {
                    panic!("interpreter: a branch on a non-boolean");
                };
                at = labels[if taken { &args[1] } else { &args[2] }];
            }
            OP_KILL | OP_TERMINATE_INVOCATION => return None,
            OP_RETURN => break,
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                let base = pointers[&args[2]];
                let pointer = match args.get(3) {
                    None => base,
                    Some(index) => {
                        let Value::Uint(index) = values[index] else {
                            panic!("interpreter: a non-integer index");
                        };
                        assert_eq!(base.1, None, "interpreter: a chain below a component");
                        (base.0, Some(index as usize))
                    }
                };
                pointers.insert(args[1], pointer);
            }
            OP_LOAD => {
                let value = read(&memory, pointers[&args[2]]);
                values.insert(args[1], value);
            }
            OP_STORE => write(&mut memory, pointers[&args[0]], values[&args[1]]),
            OP_COPY_MEMORY => {
                let value = read(&memory, pointers[&args[1]]);
                write(&mut memory, pointers[&args[0]], value);
            }
            OP_COMPOSITE_CONSTRUCT => {
                let parts = [2, 3, 4, 5].map(|at| float(&values, args[at]));
                values.insert(args[1], Value::Vec4(parts));
            }
            OP_COMPOSITE_EXTRACT => {
                let part = vector(&values, args[2])[args[3] as usize];
                values.insert(args[1], Value::Float(part));
            }
            other => panic!("interpreter: opcode {other}"),
        }
    }
    let locations: HashMap<u32, u32> = module
        .iter()
        .filter(|inst| inst.op == OP_DECORATE && inst.args[1] == DECORATION_LOCATION)
        .map(|inst| (inst.args[0], inst.args[2]))
        .collect();
    Some(
        outputs
            .iter()
            .filter_map(|variable| Some((*locations.get(variable)?, memory[variable])))
            .collect(),
    )
}

/// What the fallback location `location` holds after the wrapper:
/// `(w, 0, 0, w)` of what the shader wrote there, and every other
/// location as the shader wrote it.
fn assert_exports(original: &[u32], wrapped: &[u32], fallback: &[u32]) {
    let (before, after) = (run(original), run(wrapped));
    let (Some(before), Some(after)) = (before, after) else {
        assert_eq!(run(original), run(wrapped), "a discard stays a discard");
        return;
    };
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>()
    );
    for (location, value) in &before {
        let expected = if fallback.contains(location) {
            [value[3], 0.0, 0.0, value[3]]
        } else {
            *value
        };
        assert_eq!(after[location], expected, "location {location}");
    }
}

/// Every id a global declaration or an inserted instruction names is
/// declared before it, and every id is below the header's bound.
fn assert_declared_in_order(words: &[u32]) {
    let module = insts(words);
    let mut defined: HashSet<u32> = HashSet::new();
    for inst in &module {
        let args = &inst.args;
        let (result, uses): (Option<u32>, Vec<u32>) = match inst.op {
            OP_TYPE_POINTER => (Some(args[0]), vec![args[2]]),
            OP_TYPE_VECTOR => (Some(args[0]), vec![args[1]]),
            OP_TYPE_FLOAT | OP_TYPE_INT | 19 | 20 => (Some(args[0]), vec![]),
            28 => (Some(args[0]), vec![args[1], args[2]]),
            OP_TYPE_STRUCT => (Some(args[0]), args[1..].to_vec()),
            33 => (Some(args[0]), vec![args[1]]),
            OP_CONSTANT | 41 | 42 => (Some(args[1]), vec![args[0]]),
            44 => (
                Some(args[1]),
                args[0..1].iter().chain(&args[2..]).copied().collect(),
            ),
            OP_VARIABLE => {
                let mut uses = vec![args[0]];
                uses.extend(args.get(3));
                (Some(args[1]), uses)
            }
            OP_LOAD => (Some(args[1]), vec![args[0], args[2]]),
            OP_STORE | OP_COPY_MEMORY => (None, args[..2].to_vec()),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                (Some(args[1]), [&args[..1], &args[2..]].concat())
            }
            OP_COMPOSITE_CONSTRUCT => (Some(args[1]), [&args[..1], &args[2..]].concat()),
            OP_COMPOSITE_EXTRACT => (Some(args[1]), vec![args[0], args[2]]),
            _ => (None, vec![]),
        };
        for id in uses {
            assert!(defined.contains(&id), "op {} uses %{id} before it", inst.op);
        }
        if let Some(id) = result {
            assert!(id < words[3], "%{id} is not below the bound {}", words[3]);
            assert!(defined.insert(id), "%{id} is defined twice");
        }
    }
}

/// The pointer type `id` declares: its storage class and pointee.
fn pointer(module: &[Inst], id: u32) -> (u32, u32) {
    let inst = module
        .iter()
        .find(|inst| inst.op == OP_TYPE_POINTER && inst.args[0] == id)
        .unwrap_or_else(|| panic!("%{id} is not a pointer type"));
    (inst.args[1], inst.args[2])
}

/// The `Output` variable of `module` at `location`.
fn output_at(module: &[Inst], location: u32) -> u32 {
    let found: Vec<u32> = module
        .iter()
        .filter(|inst| {
            inst.op == OP_DECORATE
                && inst.args[1] == DECORATION_LOCATION
                && inst.args[2] == location
        })
        .map(|inst| inst.args[0])
        .filter(|&id| {
            module
                .iter()
                .any(|v| v.op == OP_VARIABLE && v.args[1] == id && v.args[2] == STORAGE_OUTPUT)
        })
        .collect();
    assert_eq!(found.len(), 1, "one output at location {location}");
    found[0]
}

/// The interface of the entry point named `name`.
fn interface_of(module: &[Inst], name: &str) -> Vec<u32> {
    module
        .iter()
        .filter(|inst| inst.op == OP_ENTRY_POINT)
        .find_map(|inst| {
            let from = interface_start(inst)?;
            (string(&inst.args[2..])?.0 == name).then(|| inst.args[from..].to_vec())
        })
        .unwrap()
}

/// RFC 0011 section 7.3's three structural assertions, on the output at
/// `location`, plus the rest of what a wrapped module must keep.
fn assert_wrapped(original: &[u32], wrapped: &[u32], location: u32) {
    let (before, after) = (insts(original), insts(wrapped));
    let old = output_at(&before, location);
    let old_variable = before
        .iter()
        .find(|v| v.op == OP_VARIABLE && v.args[1] == old)
        .unwrap();
    let (_, pointee) = pointer(&before, old_variable.args[0]);

    // The original variable is `Private`, with a `Private` pointer type
    // to the same value type, and no `Location`.
    let variable = after
        .iter()
        .find(|v| v.op == OP_VARIABLE && v.args[1] == old)
        .unwrap();
    assert_eq!(variable.args[2], STORAGE_PRIVATE);
    assert_eq!(
        pointer(&after, variable.args[0]),
        (STORAGE_PRIVATE, pointee)
    );
    assert!(!after.iter().any(|inst| inst.op == OP_DECORATE
        && inst.args[0] == old
        && inst.args[1] == DECORATION_LOCATION));

    // Every chain rooted at it has a `Private` result type, and every
    // load, store and copy through it takes a `Private` pointer.
    let mut pointers: HashMap<u32, u32> = HashMap::from([(old, variable.args[0])]);
    for inst in &after {
        if matches!(inst.op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
            && pointers.contains_key(&inst.args[2])
        {
            pointers.insert(inst.args[1], inst.args[0]);
        }
        let used: &[u32] = match inst.op {
            OP_LOAD => &inst.args[2..3],
            OP_STORE => &inst.args[..1],
            OP_COPY_MEMORY => &inst.args[..2],
            _ => &[],
        };
        for id in used {
            if let Some(&ty) = pointers.get(id) {
                assert_eq!(pointer(&after, ty).0, STORAGE_PRIVATE, "op {}", inst.op);
            }
        }
    }
    for (id, &ty) in &pointers {
        assert_eq!(pointer(&after, ty).0, STORAGE_PRIVATE, "%{id}");
    }
    // No `Output` pointer type was edited: others still share them.
    for inst in before
        .iter()
        .filter(|i| i.op == OP_TYPE_POINTER && i.args[1] == STORAGE_OUTPUT)
    {
        assert!(after.contains(inst), "{inst:?} changed");
    }

    // One new `Output` variable of the same pointer type holds `Location`.
    let new = output_at(&after, location);
    assert_ne!(new, old);
    let output = after
        .iter()
        .find(|v| v.op == OP_VARIABLE && v.args[1] == new)
        .unwrap();
    assert_eq!(output.args[0], old_variable.args[0]);

    // The interface: both from 1.4, only the new output before.
    let interface = interface_of(&after, "main");
    assert!(interface.contains(&new));
    assert_eq!(interface.contains(&old), wrapped[1] >= V1_4, "interface");

    // The export is stored only on a path that returns, once per return:
    // structure is the invariant here (the block of every store of the
    // new output ends in `OpReturn`, and there is one per return).
    let function = after.iter().position(|i| i.op == OP_FUNCTION).unwrap();
    let is_terminator = |op| matches!(op, 249..=255 | OP_TERMINATE_INVOCATION);
    let mut stores = 0;
    for (at, inst) in after.iter().enumerate().skip(function) {
        if inst.op == OP_STORE && inst.args[0] == new {
            stores += 1;
            let end = after[at..].iter().find(|i| is_terminator(i.op)).unwrap();
            assert_eq!(end.op, OP_RETURN, "the export at {at} reaches a return");
        }
    }
    let returns = after[function..]
        .iter()
        .filter(|i| i.op == OP_RETURN)
        .count();
    assert_eq!(stores, returns, "one export per return");

    // The scan sees the new output, and the module otherwise reads the
    // same to `check`.
    let (scanned, unscanned) = (
        Module::scan(wrapped).unwrap(),
        Module::scan(original).unwrap(),
    );
    let seen: Vec<&Output> = scanned
        .outputs
        .iter()
        .filter(|o| o.location == location)
        .collect();
    assert_eq!(
        seen,
        [&Output {
            variable: new,
            location,
            class: OutputClass::Float,
            components: 4
        }]
    );
    assert_eq!(scanned.push_blocks, unscanned.push_blocks);
    assert_eq!(scanned.bindings_fixed, unscanned.bindings_fixed);
    assert_eq!(scanned.texture_set, unscanned.texture_set);
    assert_eq!(scanned.subgroup_ops, unscanned.subgroup_ops);
    assert_eq!(
        scanned.legacy_subgroup_capability,
        unscanned.legacy_subgroup_capability
    );
    assert_eq!(
        scanned.check_outputs("main", &[RenderTargetState::new(Format::A8Unorm)]),
        Ok(())
    );
    assert_declared_in_order(wrapped);
}

/// Wrap `shader` at `locations`, run every assertion and return the
/// wrapped words.
fn wrapped(name: &str, shader: &Shader, locations: &[u32]) -> Vec<u32> {
    let original = shader.words();
    dump(&format!("{name}_original"), &original);
    let words = export_wrapper(&original, "main", locations).unwrap();
    dump(&format!("{name}_wrapped"), &words);
    for &location in locations {
        assert_wrapped(&original, &words, location);
    }
    assert_exports(&original, &words, locations);
    words
}

#[test]
fn an_empty_location_list_returns_the_module_unchanged() {
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    let words = shader.words();
    assert_eq!(export_wrapper(&words, "main", &[]).unwrap(), words);
    // A location the module has no output at changes nothing either.
    assert_eq!(export_wrapper(&words, "main", &[3]).unwrap(), words);
}

#[test]
fn it_wraps_an_output_written_whole() {
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    let words = wrapped("whole", &shader, &[0]);
    assert_eq!(
        run(&words).unwrap()[&0],
        [0.125, 0.0, 0.0, 0.125],
        "(v.w, 0, 0, v.w) of (0.25, 0.5, 0.75, 0.125)"
    );
    // An output at another location than the first.
    let shader = Shader::new(V1_6, &[(5, Kind::Vec4)], whole(OUT));
    wrapped("whole_at_five", &shader, &[5]);
}

#[test]
fn it_wraps_an_output_written_through_an_access_chain() {
    let body = vec![
        ins(OP_ACCESS_CHAIN, &[PTR_F32, FIRST, OUT, THREE]),
        store(FIRST, B),
        ret(),
    ];
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], body);
    let words = wrapped("chain", &shader, &[0]);
    assert_eq!(run(&words).unwrap()[&0], [0.5, 0.0, 0.0, 0.5]);
}

#[test]
fn it_follows_a_chain_of_chains() {
    // A chain with no index keeps the vector pointer type; the second
    // chain below it is rooted at the variable only transitively.
    let body = vec![
        ins(OP_IN_BOUNDS_ACCESS_CHAIN, &[PTR_V4, FIRST, OUT]),
        ins(OP_ACCESS_CHAIN, &[PTR_F32, FIRST + 1, FIRST, THREE]),
        store(FIRST + 1, C),
        ret(),
    ];
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], body);
    let words = wrapped("chain_of_chains", &shader, &[0]);
    assert_eq!(run(&words).unwrap()[&0], [0.75, 0.0, 0.0, 0.75]);
}

#[test]
fn it_wraps_an_output_written_by_op_copy_memory() {
    // The source's `Private` pointer type is declared before the
    // `Output` pointer type, or after the output variable that uses it.
    for (name, source) in [("early", Source::Early), ("late", Source::Late)] {
        let body = vec![ins(OP_COPY_MEMORY, &[OUT, SOURCE]), ret()];
        let mut shader = Shader::new(V1_6, &[(0, Kind::Vec4)], body);
        shader.source = source;
        let words = wrapped(&format!("copy_{name}"), &shader, &[0]);
        assert_eq!(run(&words).unwrap()[&0], [0.125, 0.0, 0.0, 0.125]);
        // The module's own `Private` pointer type is reused, not
        // declared a second time.
        let privates = insts(&words)
            .iter()
            .filter(|i| i.op == OP_TYPE_POINTER && i.args[1..] == [STORAGE_PRIVATE, V4])
            .count();
        assert_eq!(privates, 1, "{name}");
    }
}

#[test]
fn it_declares_a_private_pointer_type_the_module_lacks() {
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    let words = wrapped("lacks_private", &shader, &[0]);
    let module = insts(&words);
    let privates: Vec<&Inst> = module
        .iter()
        .filter(|i| i.op == OP_TYPE_POINTER && i.args[1] == STORAGE_PRIVATE)
        .collect();
    assert_eq!(privates.len(), 1);
    assert_eq!(privates[0].args[2], V4);
}

#[test]
fn it_declares_a_zero_the_module_lacks_once() {
    let mut shader = Shader::new(V1_6, &[(0, Kind::Vec4), (1, Kind::Vec4)], whole(OUT));
    shader.zero = false;
    shader.body = vec![store(OUT, VALUE), store(OUT + 1, VALUE2), ret()];
    let words = wrapped("no_zero", &shader, &[0, 1]);
    let zeros = insts(&words)
        .iter()
        .filter(|i| i.op == OP_CONSTANT && i.args[0] == F32 && i.args[2] == 0)
        .count();
    assert_eq!(zeros, 1);
}

#[test]
fn it_exports_before_each_of_two_returns() {
    for (cond, tag, expected) in [
        (TRUE, "true", [0.125, 0.0, 0.0, 0.125]),
        (FALSE, "false", [0.25, 0.0, 0.0, 0.25]),
    ] {
        let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], branch(OUT, cond, None));
        let words = wrapped(&format!("two_returns_{tag}"), &shader, &[0]);
        assert_eq!(run(&words).unwrap()[&0], expected);
        let returns = insts(&words).iter().filter(|i| i.op == OP_RETURN).count();
        let exports = insts(&words)
            .iter()
            .filter(|i| i.op == OP_STORE && i.args[0] != OUT)
            .count();
        assert_eq!((returns, exports), (2, 2));
    }
}

#[test]
fn a_discard_writes_nothing() {
    for (name, version, exit) in [
        ("kill", V1_6, OP_KILL),
        ("terminate", V1_6, OP_TERMINATE_INVOCATION),
    ] {
        let shader = Shader::new(version, &[(0, Kind::Vec4)], branch(OUT, FALSE, Some(exit)));
        let words = wrapped(&format!("{name}_false"), &shader, &[0]);
        assert_eq!(run(&words), None, "{name}: the discarding arm");
        // The returning arm still exports; the discard arm has no store
        // of the export before it.
        let shader = Shader::new(version, &[(0, Kind::Vec4)], branch(OUT, TRUE, Some(exit)));
        let words = wrapped(&format!("{name}_true"), &shader, &[0]);
        assert_eq!(run(&words).unwrap()[&0], [0.125, 0.0, 0.0, 0.125]);
        let module = insts(&words);
        let at = module.iter().position(|i| i.op == exit).unwrap();
        assert_eq!(
            (module[at - 1].op, module[at - 1].args[0]),
            (OP_STORE, OUT),
            "{name}: the exit follows the shader's own store, not an export"
        );
    }
}

#[test]
fn only_the_fallback_location_of_two_outputs_is_rewritten() {
    let body = vec![store(OUT, VALUE), store(OUT + 1, VALUE2), ret()];
    for (native, fallback) in [(0, 1), (1, 0)] {
        let outputs = [(native, Kind::Vec4), (fallback, Kind::Vec4)];
        let shader = Shader::new(V1_6, &outputs, body.clone());
        let original = shader.words();
        let words = wrapped(&format!("two_outputs_fb{fallback}"), &shader, &[fallback]);
        let (before, after) = (insts(&original), insts(&words));
        // The native output is the shader's own variable: the same
        // instruction, the same decoration, still listed.
        let native_variable = output_at(&before, native);
        assert_eq!(output_at(&after, native), native_variable);
        let declaration = |module: &[Inst]| {
            module
                .iter()
                .find(|v| v.op == OP_VARIABLE && v.args[1] == native_variable)
                .cloned()
        };
        assert_eq!(declaration(&before), declaration(&after));
        assert!(interface_of(&after, "main").contains(&native_variable));
        let scanned = Module::scan(&words).unwrap();
        assert!(scanned
            .outputs
            .iter()
            .any(|o| o.location == native && o.variable == native_variable));
        // The native output (the first, which holds `VALUE`) keeps what
        // the shader wrote, not the export's `(w, 0, 0, w)`.
        assert_eq!(run(&words).unwrap()[&native], [0.25, 0.5, 0.75, 0.125]);
        assert_eq!(run(&words).unwrap()[&fallback], [0.25, 0.0, 0.0, 0.25]);
    }
}

#[test]
fn several_fallback_locations_are_each_rewritten() {
    let outputs = [(0, Kind::Vec4), (1, Kind::Vec4), (2, Kind::Vec4)];
    let body = vec![
        store(OUT, VALUE),
        store(OUT + 1, VALUE2),
        store(OUT + 2, VALUE),
        ret(),
    ];
    let shader = Shader::new(V1_6, &outputs, body);
    // A duplicate in the list is rewritten once; 0 and 2 fall back.
    let words = wrapped("several", &shader, &[2, 0, 2]);
    let values = run(&words).unwrap();
    assert_eq!(values[&0], [0.125, 0.0, 0.0, 0.125]);
    assert_eq!(values[&1], [0.125, 0.75, 0.5, 0.25]);
    assert_eq!(values[&2], [0.125, 0.0, 0.0, 0.125]);
    let all = wrapped("all", &shader, &[0, 1, 2]);
    assert_eq!(run(&all).unwrap()[&1], [0.25, 0.0, 0.0, 0.25]);
}

#[test]
fn the_interface_follows_the_module_version() {
    for version in [V1_0, V1_3, V1_4, 0x0001_0500, V1_6] {
        let shader = Shader::new(version, &[(0, Kind::Vec4)], whole(OUT));
        let words = wrapped(&format!("version_{version:x}"), &shader, &[0]);
        let interface = interface_of(&insts(&words), "main");
        let new = output_at(&insts(&words), 0);
        if version >= V1_4 {
            assert_eq!(
                interface,
                [OUT, new],
                "{version:#x}: both, the original kept"
            );
        } else {
            assert_eq!(interface, [new], "{version:#x}: the new output replaces it");
        }
    }
    // A 1.6 module whose interface also lists another global keeps it.
    let mut shader = Shader::new(
        V1_6,
        &[(0, Kind::Vec4)],
        vec![ins(OP_COPY_MEMORY, &[OUT, SOURCE]), ret()],
    );
    shader.source = Source::Late;
    let words = wrapped("interface_source", &shader, &[0]);
    let new = output_at(&insts(&words), 0);
    assert_eq!(interface_of(&insts(&words), "main"), [OUT, SOURCE, new]);
}

#[test]
fn the_wrapper_is_not_confused_by_a_literal_that_equals_an_output_id() {
    // `OpLine`'s line operand is a literal, here the variable's id.
    let body = vec![ins(OP_LINE, &[2, OUT, 0]), store(OUT, VALUE), ret()];
    let words = Shader::new(V1_6, &[(0, Kind::Vec4)], body).words();
    assert!(export_wrapper(&words, "main", &[0]).is_ok());
}

#[test]
fn it_refuses_what_it_cannot_retype() {
    const REFUSED: GpuError = GpuError::Unsupported("render target output");
    let refuses = |name: &str, shader: Shader| {
        let words = shader.words();
        assert_eq!(export_wrapper(&words, "main", &[0]), Err(REFUSED), "{name}");
    };
    let simple = |kind| Shader::new(V1_6, &[(0, kind)], vec![ret()]);
    refuses("vec3", simple(Kind::Vec3));
    refuses("uvec4", simple(Kind::Uvec4));
    refuses("array", simple(Kind::Array));
    refuses("block", simple(Kind::Block));
    let mut with = simple(Kind::Vec4);
    with.decorations = vec![vec![OUT, DECORATION_COMPONENT, 1]];
    refuses("component", with);
    let mut with = simple(Kind::Vec4);
    with.decorations = vec![vec![OUT, 32, 1]];
    refuses("index", with);
    let mut with = simple(Kind::Vec4);
    with.second_entry = true;
    refuses("another entry point lists it", with);
    refuses(
        "two variables at one location",
        Shader::new(V1_6, &[(0, Kind::Vec4), (0, Kind::Vec4)], vec![ret()]),
    );
    let covering = Shader::new(V1_6, &[(0, Kind::Array), (1, Kind::Vec4)], vec![ret()]);
    let words = covering.words();
    assert_eq!(
        export_wrapper(&words, "main", &[1]),
        Err(REFUSED),
        "covered"
    );
    assert_eq!(
        export_wrapper(&words, "main", &[0]),
        Err(REFUSED),
        "the array itself"
    );
    // A pointer into the variable used by anything else.
    refuses(
        "op copy object",
        Shader::new(
            V1_6,
            &[(0, Kind::Vec4)],
            vec![ins(OP_COPY_OBJECT, &[PTR_V4, FIRST, OUT]), ret()],
        ),
    );
    refuses(
        "a function argument",
        Shader::new(
            V1_6,
            &[(0, Kind::Vec4)],
            vec![ins(OP_FUNCTION_CALL, &[VOID, FIRST, MAIN, OUT]), ret()],
        ),
    );
    refuses(
        "a function argument through a chain",
        Shader::new(
            V1_6,
            &[(0, Kind::Vec4)],
            vec![
                ins(OP_ACCESS_CHAIN, &[PTR_F32, FIRST, OUT, THREE]),
                ins(OP_FUNCTION_CALL, &[VOID, FIRST + 1, MAIN, FIRST]),
                ret(),
            ],
        ),
    );
    refuses(
        "a stored pointer",
        Shader::new(
            V1_6,
            &[(0, Kind::Vec4)],
            vec![ins(OP_STORE, &[SOURCE, OUT]), ret()],
        ),
    );
    refuses(
        "a pointer used as a chain index",
        Shader::new(
            V1_6,
            &[(0, Kind::Vec4)],
            vec![ins(OP_ACCESS_CHAIN, &[PTR_F32, FIRST, OUT, OUT]), ret()],
        ),
    );
}

#[test]
fn it_names_the_other_failures() {
    let words = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT)).words();
    assert_eq!(
        export_wrapper(&words, "other", &[0]),
        Err(GpuError::InvalidArgument("shader entry point"))
    );
    let malformed = Err(GpuError::InvalidArgument("malformed spir-v"));
    assert_eq!(export_wrapper(&words[..4], "main", &[0]), malformed);
    assert_eq!(
        export_wrapper(&words[..words.len() - 1], "main", &[0]),
        malformed
    );
    let mut bad = words.clone();
    bad[0] = 0;
    assert_eq!(export_wrapper(&bad, "main", &[0]), malformed);
}

#[test]
fn an_output_with_a_relaxed_precision_decoration_is_kept_private() {
    let mut shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    shader.decorations = vec![vec![OUT, DECORATION_RELAXED_PRECISION]];
    let words = wrapped("relaxed", &shader, &[0]);
    assert!(insts(&words)
        .iter()
        .any(|i| i.op == OP_DECORATE && i.args == [OUT, DECORATION_RELAXED_PRECISION]));
}

#[test]
fn a_branch_that_only_loops_has_nothing_to_export() {
    // The entry function never returns, so there is no store to add; the
    // module is still rewritten and stays a valid variant.
    let body = vec![
        ins(OP_BRANCH, &[FIRST]),
        ins(OP_LABEL, &[FIRST]),
        ins(OP_BRANCH, &[FIRST]),
    ];
    let shader = Shader::new(V1_6, &[(0, Kind::Vec4)], body);
    let words = export_wrapper(&shader.words(), "main", &[0]).unwrap();
    assert!(!insts(&words).iter().any(|i| i.op == OP_RETURN));
    assert_declared_in_order(&words);
}

/// Codex P2 on #201: an `Output` block placed by `OpMemberDecorate ...
/// Location` has no `Location` on its variable, so the lookup by variable saw
/// "no output here" and returned the module unchanged: a fallback target would
/// store the shader's red instead of its alpha, and `check_outputs` (which
/// ignores blocks, and cannot tell a native A8 target from a fallback one)
/// does not catch it. The wrapper cannot retype a block member into a
/// `Private` variable, so a block member at a fallback location is refused;
/// a block elsewhere is left alone.
#[test]
fn a_member_located_output_block_is_refused_only_at_a_fallback_location() {
    const REFUSED: GpuError = GpuError::Unsupported("render target output");

    // The block at location 0 alone.
    let block = Shader::new(V1_6, &[(0, Kind::MemberBlock)], vec![ret()]).words();
    assert_eq!(export_wrapper(&block, "main", &[0]), Err(REFUSED));
    assert_eq!(export_wrapper(&block, "main", &[3, 0]), Err(REFUSED));
    // A fallback location the block does not cover: unchanged, as for any
    // location with no output.
    assert_eq!(export_wrapper(&block, "main", &[1]).unwrap(), block);
    assert_eq!(export_wrapper(&block, "main", &[]).unwrap(), block);
    // The block at location 1 is not in the way of a fallback at 0.
    let high = Shader::new(V1_6, &[(1, Kind::MemberBlock)], vec![ret()]).words();
    assert_eq!(export_wrapper(&high, "main", &[0]).unwrap(), high);
    assert_eq!(export_wrapper(&high, "main", &[1]), Err(REFUSED));

    // The block at 0 next to a plain output at 1, which is the fallback: the
    // plain output is rewritten and the block's variable and member
    // decoration stay exactly as the shader wrote them.
    let outputs = [(0, Kind::MemberBlock), (1, Kind::Vec4)];
    let shader = Shader::new(V1_6, &outputs, vec![store(OUT + 1, VALUE), ret()]);
    let original = shader.words();
    let words = wrapped("member_block_native", &shader, &[1]);
    let (before, after) = (insts(&original), insts(&words));
    let block_variable = |module: &[Inst]| {
        module
            .iter()
            .find(|v| v.op == OP_VARIABLE && v.args[1] == OUT)
            .cloned()
    };
    assert_eq!(block_variable(&before), block_variable(&after));
    assert_eq!(block_variable(&after).unwrap().args[2], STORAGE_OUTPUT);
    let member = Inst::new(OP_MEMBER_DECORATE, &[STRUCT, 0, DECORATION_LOCATION, 0]);
    assert!(before.contains(&member) && after.contains(&member));
    // Either fallback set that reaches the block is refused whole.
    for locations in [&[0][..], &[0, 1], &[1, 0]] {
        assert_eq!(export_wrapper(&original, "main", locations), Err(REFUSED));
    }

    // Plain outputs still pass: the same two locations, both plain.
    let plain = Shader::new(
        V1_6,
        &[(0, Kind::Vec4), (1, Kind::Vec4)],
        vec![store(OUT, VALUE), store(OUT + 1, VALUE2), ret()],
    );
    wrapped("plain_pair", &plain, &[0, 1]);
}

/// Codex P2 #2 on #201: a `Location` that reaches an output through
/// `OpDecorationGroup`/`OpGroupDecorate` was recorded against the group's id,
/// so the output looked like it had no location, `export_wrapper` returned the
/// module unchanged and a fallback target stored the shader's red instead of
/// its alpha. The group's `Location` is now resolved onto each target: a
/// group-located output at a fallback location is refused (the wrapper cannot
/// move a decoration the group shares with its other targets), and one
/// elsewhere is left unchanged.
#[test]
fn a_group_located_output_is_refused_only_at_a_fallback_location() {
    const REFUSED: GpuError = GpuError::Unsupported("render target output");
    let body = vec![store(OUT, VALUE), ret()];

    // Location 0 comes only from the group.
    let at_zero = Shader::new(V1_6, &[(0, Kind::GroupVec4)], body.clone()).words();
    assert_eq!(export_wrapper(&at_zero, "main", &[0]), Err(REFUSED));
    assert_eq!(export_wrapper(&at_zero, "main", &[2, 0]), Err(REFUSED));
    // A fallback set that does not reach it, and an empty one, change nothing.
    assert_eq!(export_wrapper(&at_zero, "main", &[1]).unwrap(), at_zero);
    assert_eq!(export_wrapper(&at_zero, "main", &[]).unwrap(), at_zero);

    // The same output at location 1.
    let at_one = Shader::new(V1_6, &[(1, Kind::GroupVec4)], body).words();
    assert_eq!(export_wrapper(&at_one, "main", &[0]).unwrap(), at_one);
    assert_eq!(export_wrapper(&at_one, "main", &[1]), Err(REFUSED));
    assert_eq!(export_wrapper(&at_one, "main", &[0, 1]), Err(REFUSED));

    // A group-located output next to a plain one: the plain output at the
    // fallback location is rewritten, the group's output is untouched.
    let outputs = [(0, Kind::GroupVec4), (1, Kind::Vec4)];
    let shader = Shader::new(V1_6, &outputs, vec![store(OUT + 1, VALUE), ret()]);
    let original = shader.words();
    let words = wrapped("group_located_native", &shader, &[1]);
    let group_decoration = Inst::new(OP_GROUP_DECORATE, &[GROUP, OUT]);
    assert!(insts(&words).contains(&group_decoration));
    assert_eq!(export_wrapper(&original, "main", &[0, 1]), Err(REFUSED));

    // A member `Location` applied by `OpGroupMemberDecorate` is a block
    // member at that location, refused the same way.
    let block = Shader::new(V1_6, &[(0, Kind::GroupMemberBlock)], vec![ret()]).words();
    assert_eq!(export_wrapper(&block, "main", &[0]), Err(REFUSED));
    assert_eq!(export_wrapper(&block, "main", &[1]).unwrap(), block);
}

/// `Module::scan` resolves the same group, so `check_outputs` sees a
/// group-located output as it sees a direct one.
#[test]
fn the_scan_resolves_a_group_located_output() {
    let words = Shader::new(V1_6, &[(0, Kind::GroupVec4)], vec![ret()]).words();
    let scanned = Module::scan(&words).unwrap();
    assert_eq!(
        scanned.outputs,
        [Output {
            variable: OUT,
            location: 0,
            class: OutputClass::Float,
            components: 4
        }]
    );
    // A float output at an integer target is refused, as for a direct one.
    assert_eq!(
        scanned.check_outputs("main", &[RenderTargetState::new(Format::R8Uint)]),
        Err(GpuError::Unsupported("render target output"))
    );
    assert_eq!(
        scanned.check_outputs("main", &[RenderTargetState::new(Format::R16Uint)]),
        Err(GpuError::Unsupported("render target output"))
    );
    assert_eq!(
        scanned.check_outputs("main", &[RenderTargetState::new(Format::A8Unorm)]),
        Ok(())
    );
}

/// A group that carries no `Location` is no reason to refuse: one that only
/// says what the wrapper keeps (`RelaxedPrecision`) wraps the output it
/// decorates, a group on another output changes nothing, and one that says
/// something the wrapper cannot keep refuses the output it decorates.
#[test]
fn a_group_without_a_location_does_not_refuse_a_wrappable_output() {
    const REFUSED: GpuError = GpuError::Unsupported("render target output");
    let relaxed = vec![DECORATION_RELAXED_PRECISION];

    // The fallback output itself is in a `RelaxedPrecision` group.
    let mut shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    shader.decoration_group = Some((relaxed.clone(), vec![OUT]));
    let words = wrapped("relaxed_group", &shader, &[0]);
    assert_eq!(run(&words).unwrap()[&0], [0.125, 0.0, 0.0, 0.125]);

    // The group is on the other output; the fallback is the first.
    let mut shader = Shader::new(
        V1_6,
        &[(0, Kind::Vec4), (1, Kind::Vec4)],
        vec![store(OUT, VALUE), store(OUT + 1, VALUE2), ret()],
    );
    shader.decoration_group = Some((relaxed, vec![OUT + 1]));
    wrapped("relaxed_group_elsewhere", &shader, &[0]);

    // A group that says something the wrapper cannot keep (`Invariant`).
    let mut shader = Shader::new(V1_6, &[(0, Kind::Vec4)], whole(OUT));
    shader.decoration_group = Some((vec![18], vec![OUT]));
    assert_eq!(export_wrapper(&shader.words(), "main", &[0]), Err(REFUSED));
    // ... only where the output is a fallback location.
    let words = shader.words();
    assert_eq!(export_wrapper(&words, "main", &[1]).unwrap(), words);
}

#[test]
fn module_scan_accepts_aliased_2d_and_3d_sampled_images_on_binding_zero() {
    let mut parts: Vec<Vec<u32>> = Vec::new();
    let (main, var_2d, var_3d, label) = (1, 2, 3, 4);
    let (void, func, f32_ty) = (5, 6, 7);
    let (img_2d, arr_2d, ptr_2d) = (8, 9, 10);
    let (img_3d, arr_3d, ptr_3d) = (11, 12, 13);
    parts.push(ins(OP_CAPABILITY, &[1])); // Shader
    parts.push(ins(OP_CAPABILITY, &[5302])); // RuntimeDescriptorArray
    parts.push(ins(14, &[0, 1])); // Logical GLSL450
    let mut entry = vec![5, main]; // Compute
    entry.extend(name_words("main"));
    entry.extend([var_2d, var_3d]);
    parts.push(ins(OP_ENTRY_POINT, &entry));
    parts.push(ins(16, &[main, 17, 1, 1, 1])); // LocalSize 1 1 1
    for var in [var_2d, var_3d] {
        parts.push(ins(OP_DECORATE, &[var, 34, 0])); // DescriptorSet 0
        parts.push(ins(OP_DECORATE, &[var, 33, 0])); // Binding 0
    }
    parts.push(ins(19, &[void]));
    parts.push(ins(33, &[func, void]));
    parts.push(ins(OP_TYPE_FLOAT, &[f32_ty, 32]));
    parts.push(ins(25, &[img_2d, f32_ty, 1, 0, 0, 0, 1, 0])); // Dim=2D Sampled=1
    parts.push(ins(29, &[arr_2d, img_2d]));
    parts.push(ins(OP_TYPE_POINTER, &[ptr_2d, 0, arr_2d])); // UniformConstant
    parts.push(ins(OP_VARIABLE, &[ptr_2d, var_2d, 0]));
    parts.push(ins(25, &[img_3d, f32_ty, 2, 0, 0, 0, 1, 0])); // Dim=3D Sampled=1
    parts.push(ins(29, &[arr_3d, img_3d]));
    parts.push(ins(OP_TYPE_POINTER, &[ptr_3d, 0, arr_3d])); // UniformConstant
    parts.push(ins(OP_VARIABLE, &[ptr_3d, var_3d, 0]));
    parts.push(ins(OP_FUNCTION, &[void, main, 0, func]));
    parts.push(ins(OP_LABEL, &[label]));
    parts.push(ret());
    parts.push(ins(OP_FUNCTION_END, &[]));
    let mut words = vec![MAGIC, V1_6, 0, 14, 0];
    words.extend(parts.concat());

    let scanned = Module::scan(&words).expect("scan aliased 2D+3D sampled images");
    assert!(scanned.texture_set);
    assert!(scanned.bindings_fixed);
}

#[test]
fn module_scan_accepts_sampled_and_storage_1d_1darray_and_2darray() {
    let mut parts: Vec<Vec<u32>> = Vec::new();
    let (main, v_s1d, v_s1da, v_s2da, v_u1d, label) = (1, 2, 3, 4, 5, 6);
    let (void, func, f32_ty) = (7, 8, 9);
    let mut next_id = 10u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    parts.push(ins(OP_CAPABILITY, &[1])); // Shader
    parts.push(ins(OP_CAPABILITY, &[43])); // Sampled1D
    parts.push(ins(OP_CAPABILITY, &[44])); // Image1D
    parts.push(ins(OP_CAPABILITY, &[5302])); // RuntimeDescriptorArray
    parts.push(ins(14, &[0, 1])); // Logical GLSL450
    let mut entry = vec![5, main];
    entry.extend(name_words("main"));
    entry.extend([v_s1d, v_s1da, v_s2da, v_u1d]);
    parts.push(ins(OP_ENTRY_POINT, &entry));
    parts.push(ins(16, &[main, 17, 1, 1, 1]));
    for (var, binding) in [(v_s1d, 0), (v_s1da, 0), (v_s2da, 0), (v_u1d, 2)] {
        parts.push(ins(OP_DECORATE, &[var, 34, 0]));
        parts.push(ins(OP_DECORATE, &[var, 33, binding]));
    }
    parts.push(ins(19, &[void]));
    parts.push(ins(33, &[func, void]));
    parts.push(ins(OP_TYPE_FLOAT, &[f32_ty, 32]));
    for (var, dim, arrayed, sampled) in [
        (v_s1d, 0, 0, 1),
        (v_s1da, 0, 1, 1),
        (v_s2da, 1, 1, 1),
        (v_u1d, 0, 0, 2),
    ] {
        let img = alloc();
        let arr = alloc();
        let ptr = alloc();
        parts.push(ins(25, &[img, f32_ty, dim, 0, arrayed, 0, sampled, 0]));
        parts.push(ins(29, &[arr, img]));
        parts.push(ins(OP_TYPE_POINTER, &[ptr, 0, arr]));
        parts.push(ins(OP_VARIABLE, &[ptr, var, 0]));
    }
    parts.push(ins(OP_FUNCTION, &[void, main, 0, func]));
    parts.push(ins(OP_LABEL, &[label]));
    parts.push(ret());
    parts.push(ins(OP_FUNCTION_END, &[]));
    let mut words = vec![MAGIC, V1_6, 0, next_id, 0];
    words.extend(parts.concat());

    let scanned = Module::scan(&words).expect("scan 1D/1DArray/2DArray sampled+storage");
    assert!(scanned.texture_set);
    assert!(scanned.bindings_fixed);
}

// ── position-output capability and limit checks (#454) ───────────────────────

fn pos_caps() -> GraphicsCaps {
    GraphicsCaps {
        max_color_attachments: 8,
        max_vertex_attributes: 16,
        max_vertex_bindings: 16,
        max_vertex_offset: 2047,
        color_samples: vk::SampleCountFlags::TYPE_1,
        depth_samples: vk::SampleCountFlags::TYPE_1,
        stencil_samples: vk::SampleCountFlags::TYPE_1,
        no_attachments_samples: vk::SampleCountFlags::TYPE_1,
        depth_clamp: true,
        fill_mode_non_solid: true,
        independent_blend: true,
        depth_bounds: true,
        conservative_rasterization: true,
        conservative_point_and_line_rasterization: true,
        fragment_shader_barycentric: true,
        barycentric_tri_strip_independent: false,
        shader_clip_distance: true,
        shader_cull_distance: true,
        max_clip_distances: 8,
        max_cull_distances: 8,
        max_combined_clip_and_cull_distances: 8,
        shader_output_layer: true,
        shader_output_viewport_index: true,
        multi_viewport: true,
        large_points: true,
        point_size_range: [1.0, 64.0],
        depth_bias_clamp: true,
        dual_src_blend: true,
        max_fragment_dual_src_attachments: 1,
        geometry_shader: true,
        constant_alpha_color_blend_factors: true,
    }
}

#[derive(Clone, Copy)]
enum DistanceShape {
    Constant(u32),
    SpecConstant(u32),
    RuntimeArray,
}

#[derive(Default)]
struct PosModuleSpec {
    model: u32,
    caps: Vec<u32>,
    clip: Option<DistanceShape>,
    cull: Option<DistanceShape>,
    in_block: bool,
    layer_var: bool,
    viewport_var: bool,
}

fn build_pos_module(spec: &PosModuleSpec) -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let (void, func, main, label) = (alloc(), alloc(), alloc(), alloc());
    let (f32_ty, u32_ty, i32_ty, v4_ty) = (alloc(), alloc(), alloc(), alloc());
    let (pos_ptr, pos_var) = (alloc(), alloc());
    let mut interface = Vec::new();
    if spec.model != COMPUTE_MODEL {
        interface.push(pos_var);
    }

    let mut caps_parts: Vec<Vec<u32>> = vec![ins(OP_CAPABILITY, &[1])];
    for &cap in &spec.caps {
        caps_parts.push(ins(OP_CAPABILITY, &[cap]));
    }
    let mut decos: Vec<Vec<u32>> = Vec::new();
    let mut types_vars: Vec<Vec<u32>> = Vec::new();

    types_vars.push(ins(19, &[void])); // OpTypeVoid
    types_vars.push(ins(33, &[func, void])); // OpTypeFunction
    types_vars.push(ins(OP_TYPE_FLOAT, &[f32_ty, 32]));
    types_vars.push(ins(OP_TYPE_INT, &[u32_ty, 32, 0]));
    types_vars.push(ins(OP_TYPE_INT, &[i32_ty, 32, 1]));
    types_vars.push(ins(OP_TYPE_VECTOR, &[v4_ty, f32_ty, 4]));

    let mut make_distance_array = |shape: DistanceShape| -> u32 {
        let arr = alloc();
        match shape {
            DistanceShape::Constant(len) => {
                let c = alloc();
                types_vars.push(ins(OP_CONSTANT, &[u32_ty, c, len]));
                types_vars.push(ins(OP_TYPE_ARRAY, &[arr, f32_ty, c]));
            }
            DistanceShape::SpecConstant(len) => {
                let c = alloc();
                // OpSpecConstant = 50
                types_vars.push(ins(50, &[u32_ty, c, len]));
                types_vars.push(ins(OP_TYPE_ARRAY, &[arr, f32_ty, c]));
            }
            DistanceShape::RuntimeArray => {
                types_vars.push(ins(OP_TYPE_RUNTIME_ARRAY, &[arr, f32_ty]));
            }
        }
        arr
    };
    let clip_arr = spec.clip.map(&mut make_distance_array);
    let cull_arr = spec.cull.map(&mut make_distance_array);
    drop(make_distance_array);

    if spec.in_block {
        let block = alloc();
        let mut members = vec![v4_ty];
        decos.push(ins(OP_DECORATE, &[block, DECORATION_BLOCK]));
        decos.push(ins(OP_MEMBER_DECORATE, &[block, 0, DECORATION_BUILT_IN, 0]));
        if let Some(arr) = clip_arr {
            let idx = members.len() as u32;
            members.push(arr);
            decos.push(ins(
                OP_MEMBER_DECORATE,
                &[block, idx, DECORATION_BUILT_IN, 3],
            ));
        }
        if let Some(arr) = cull_arr {
            let idx = members.len() as u32;
            members.push(arr);
            decos.push(ins(
                OP_MEMBER_DECORATE,
                &[block, idx, DECORATION_BUILT_IN, 4],
            ));
        }
        let mut struct_args = vec![block];
        struct_args.extend(members);
        types_vars.push(ins(OP_TYPE_STRUCT, &struct_args));
        types_vars.push(ins(OP_TYPE_POINTER, &[pos_ptr, 3, block]));
        types_vars.push(ins(OP_VARIABLE, &[pos_ptr, pos_var, 3]));
    } else {
        if spec.model != COMPUTE_MODEL {
            decos.push(ins(OP_DECORATE, &[pos_var, DECORATION_BUILT_IN, 0]));
            types_vars.push(ins(OP_TYPE_POINTER, &[pos_ptr, 3, v4_ty]));
            types_vars.push(ins(OP_VARIABLE, &[pos_ptr, pos_var, 3]));
        }
        if let Some(arr) = clip_arr {
            let ptr = alloc();
            let var = alloc();
            decos.push(ins(OP_DECORATE, &[var, DECORATION_BUILT_IN, 3]));
            types_vars.push(ins(OP_TYPE_POINTER, &[ptr, 3, arr]));
            types_vars.push(ins(OP_VARIABLE, &[ptr, var, 3]));
            interface.push(var);
        }
        if let Some(arr) = cull_arr {
            let ptr = alloc();
            let var = alloc();
            decos.push(ins(OP_DECORATE, &[var, DECORATION_BUILT_IN, 4]));
            types_vars.push(ins(OP_TYPE_POINTER, &[ptr, 3, arr]));
            types_vars.push(ins(OP_VARIABLE, &[ptr, var, 3]));
            interface.push(var);
        }
    }

    if spec.layer_var {
        let ptr = alloc();
        let var = alloc();
        decos.push(ins(OP_DECORATE, &[var, DECORATION_BUILT_IN, 9]));
        types_vars.push(ins(OP_TYPE_POINTER, &[ptr, 3, i32_ty]));
        types_vars.push(ins(OP_VARIABLE, &[ptr, var, 3]));
        interface.push(var);
    }
    if spec.viewport_var {
        let ptr = alloc();
        let var = alloc();
        decos.push(ins(OP_DECORATE, &[var, DECORATION_BUILT_IN, 10]));
        types_vars.push(ins(OP_TYPE_POINTER, &[ptr, 3, i32_ty]));
        types_vars.push(ins(OP_VARIABLE, &[ptr, var, 3]));
        interface.push(var);
    }

    let mut parts: Vec<Vec<u32>> = Vec::new();
    parts.extend(caps_parts);
    parts.push(ins(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    let mut entry = vec![spec.model, main];
    entry.extend(name_words("main"));
    entry.extend(interface);
    parts.push(ins(OP_ENTRY_POINT, &entry));
    if spec.model == COMPUTE_MODEL {
        parts.push(ins(16, &[main, 17, 1, 1, 1]));
    }
    parts.extend(decos);
    parts.extend(types_vars);
    parts.push(ins(OP_FUNCTION, &[void, main, 0, func]));
    parts.push(ins(OP_LABEL, &[label]));
    parts.push(ret());
    parts.push(ins(OP_FUNCTION_END, &[]));

    let mut words = vec![MAGIC, V1_6, 0, next_id, 0];
    words.extend(parts.concat());
    words
}

#[test]
fn position_output_feature_gates_enforce_exact_refusal_names() {
    let caps = pos_caps();

    // ClipDistance (32)
    let clip = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32],
        clip: Some(DistanceShape::Constant(1)),
        ..Default::default()
    });
    dump("pos_clip_1", &clip);
    let clip_mod = Module::scan(&clip).unwrap();
    assert_eq!(
        clip_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    assert_eq!(
        clip_mod.check_position_output_caps(
            VERTEX_MODEL,
            "main",
            &GraphicsCaps {
                shader_clip_distance: false,
                ..caps
            }
        ),
        Err(GpuError::Unsupported("shader clip distance"))
    );

    // CullDistance (33)
    let cull = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![33],
        cull: Some(DistanceShape::Constant(1)),
        ..Default::default()
    });
    dump("pos_cull_1", &cull);
    let cull_mod = Module::scan(&cull).unwrap();
    assert_eq!(
        cull_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    assert_eq!(
        cull_mod.check_position_output_caps(
            VERTEX_MODEL,
            "main",
            &GraphicsCaps {
                shader_cull_distance: false,
                ..caps
            }
        ),
        Err(GpuError::Unsupported("shader cull distance"))
    );

    // ShaderLayer (69)
    let layer = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![69],
        layer_var: true,
        ..Default::default()
    });
    dump("pos_layer", &layer);
    let layer_mod = Module::scan(&layer).unwrap();
    assert_eq!(
        layer_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    assert_eq!(
        layer_mod.check_position_output_caps(
            VERTEX_MODEL,
            "main",
            &GraphicsCaps {
                shader_output_layer: false,
                ..caps
            }
        ),
        Err(GpuError::Unsupported("shader output layer"))
    );

    // ShaderViewportIndex (70): needs BOTH shader_output_viewport_index AND multi_viewport.
    let viewport = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![70],
        viewport_var: true,
        ..Default::default()
    });
    dump("pos_viewport", &viewport);
    let viewport_mod = Module::scan(&viewport).unwrap();
    assert_eq!(
        viewport_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    for (shader_output_viewport_index, multi_viewport) in
        [(false, true), (true, false), (false, false)]
    {
        assert_eq!(
            viewport_mod.check_position_output_caps(
                VERTEX_MODEL,
                "main",
                &GraphicsCaps {
                    shader_output_viewport_index,
                    multi_viewport,
                    ..caps
                }
            ),
            Err(GpuError::Unsupported("shader output viewport index"))
        );
    }

    // MultiViewport (57)
    let multi = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![57],
        ..Default::default()
    });
    let multi_mod = Module::scan(&multi).unwrap();
    assert_eq!(
        multi_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    assert_eq!(
        multi_mod.check_position_output_caps(
            VERTEX_MODEL,
            "main",
            &GraphicsCaps {
                multi_viewport: false,
                ..caps
            }
        ),
        Err(GpuError::Unsupported("multi viewport"))
    );

    // Legacy ShaderViewportIndexLayerEXT (5254): always refused.
    let legacy = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![5254],
        ..Default::default()
    });
    let legacy_mod = Module::scan(&legacy).unwrap();
    assert_eq!(
        legacy_mod.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Err(GpuError::Unsupported("shader viewport index layer ext"))
    );
}

#[test]
fn position_output_clip_and_cull_limits_enforce_boundaries_and_fail_closed() {
    let caps = pos_caps();

    // Standalone ClipDistance[8] vs [9]
    let clip8 = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32],
        clip: Some(DistanceShape::Constant(8)),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        clip8.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    let clip9 = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32],
        clip: Some(DistanceShape::Constant(9)),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        clip9.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Err(GpuError::Unsupported("clip distance limit"))
    );

    // Standalone CullDistance[8] vs [9]
    let cull8 = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![33],
        cull: Some(DistanceShape::Constant(8)),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        cull8.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    let cull9 = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![33],
        cull: Some(DistanceShape::Constant(9)),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        cull9.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Err(GpuError::Unsupported("cull distance limit"))
    );

    // Combined ClipDistance[4] + CullDistance[4] passes at 8; [5] + [4] refuses.
    let combined_ok_words = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32, 33],
        clip: Some(DistanceShape::Constant(4)),
        cull: Some(DistanceShape::Constant(4)),
        ..Default::default()
    });
    dump("pos_combined_4_4", &combined_ok_words);
    let combined_ok = Module::scan(&combined_ok_words).unwrap();
    assert_eq!(
        combined_ok.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    let combined_over = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32, 33],
        clip: Some(DistanceShape::Constant(5)),
        cull: Some(DistanceShape::Constant(4)),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        combined_over.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Err(GpuError::Unsupported(
            "combined clip and cull distance limit"
        ))
    );

    // Block struct (`gl_PerVertex` style) ClipDistance[5] + CullDistance[4] refuses combined limit.
    let block_ok_words = build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32, 33],
        clip: Some(DistanceShape::Constant(4)),
        cull: Some(DistanceShape::Constant(4)),
        in_block: true,
        ..Default::default()
    });
    dump("pos_block_4_4", &block_ok_words);
    assert_eq!(
        Module::scan(&block_ok_words)
            .unwrap()
            .check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Ok(())
    );
    let block_over = Module::scan(&build_pos_module(&PosModuleSpec {
        model: VERTEX_MODEL,
        caps: vec![32, 33],
        clip: Some(DistanceShape::Constant(5)),
        cull: Some(DistanceShape::Constant(4)),
        in_block: true,
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(
        block_over.check_position_output_caps(VERTEX_MODEL, "main", &caps),
        Err(GpuError::Unsupported(
            "combined clip and cull distance limit"
        ))
    );

    // SpecConstant and RuntimeArray lengths fail closed.
    for shape in [DistanceShape::SpecConstant(4), DistanceShape::RuntimeArray] {
        let spec_clip = Module::scan(&build_pos_module(&PosModuleSpec {
            model: VERTEX_MODEL,
            caps: vec![32],
            clip: Some(shape),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            spec_clip.check_position_output_caps(VERTEX_MODEL, "main", &caps),
            Err(GpuError::Unsupported("clip distance limit"))
        );

        let spec_cull = Module::scan(&build_pos_module(&PosModuleSpec {
            model: VERTEX_MODEL,
            caps: vec![33],
            cull: Some(shape),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            spec_cull.check_position_output_caps(VERTEX_MODEL, "main", &caps),
            Err(GpuError::Unsupported("cull distance limit"))
        );
    }
}

#[test]
fn compute_modules_refuse_position_output_capabilities() {
    let caps = pos_caps();
    for (cap, expected) in [
        (32, "shader clip distance"),
        (33, "shader cull distance"),
        (57, "multi viewport"),
        (69, "shader output layer"),
        (70, "shader output viewport index"),
        (5254, "shader viewport index layer ext"),
    ] {
        let words = build_pos_module(&PosModuleSpec {
            model: COMPUTE_MODEL,
            caps: vec![cap],
            ..Default::default()
        });
        let module = Module::scan(&words).unwrap();
        assert_eq!(
            module.check_position_output_caps(COMPUTE_MODEL, "main", &caps),
            Err(GpuError::Unsupported(expected)),
            "capability {cap} on Compute"
        );
    }
}

#[test]
fn storage_image_read_without_format_capability_is_scanned_and_gated() {
    let with_cap = Module::scan(&build_pos_module(&PosModuleSpec {
        model: COMPUTE_MODEL,
        caps: vec![55],
        ..Default::default()
    }))
    .unwrap();
    assert!(with_cap.uses_storage_image_read_without_format);
    assert_eq!(
        with_cap.check_image_caps(true, true, true, true, false),
        Err(GpuError::Unsupported("storage image read without format"))
    );
    assert_eq!(
        with_cap.check_image_caps(true, true, true, true, true),
        Ok(())
    );

    let without_cap = Module::scan(&build_pos_module(&PosModuleSpec {
        model: COMPUTE_MODEL,
        caps: vec![],
        ..Default::default()
    }))
    .unwrap();
    assert!(!without_cap.uses_storage_image_read_without_format);
    assert_eq!(
        without_cap.check_image_caps(true, true, true, true, false),
        Ok(())
    );
}
