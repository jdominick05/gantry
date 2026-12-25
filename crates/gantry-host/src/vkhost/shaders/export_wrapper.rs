use std::collections::{HashMap, HashSet};

use gantry_host_api::{GpuError, GpuResult};

use super::{
    string, DECORATION_LOCATION, DECORATION_RELAXED_PRECISION, FRAGMENT_MODEL, MAGIC, MAX_VERSION,
    OP_ACCESS_CHAIN, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT,
    OP_CONSTANT, OP_COPY_MEMORY, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_ENTRY_POINT,
    OP_EXT_INST, OP_FUNCTION, OP_FUNCTION_END, OP_GROUP_DECORATE, OP_GROUP_MEMBER_DECORATE,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_LINE, OP_LOAD, OP_LOOP_MERGE, OP_MEMBER_DECORATE, OP_RETURN,
    OP_SELECTION_MERGE, OP_SPEC_CONSTANT_OP, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY, OP_TYPE_FLOAT,
    OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_VARIABLE, OP_VECTOR_SHUFFLE,
    STORAGE_OUTPUT, STORAGE_PRIVATE,
};

const MALFORMED_MODULE: GpuError = GpuError::InvalidArgument("malformed spir-v");
const REFUSED_OUTPUT: GpuError = GpuError::Unsupported("render target output");

/// One instruction of a module being rewritten: its opcode and the operand
/// words that follow its first word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Inst {
    pub(super) op: u32,
    pub(super) args: Vec<u32>,
}

impl Inst {
    pub(super) fn new(op: u32, args: &[u32]) -> Self {
        Inst {
            op,
            args: args.to_vec(),
        }
    }

    fn encode(&self, out: &mut Vec<u32>) -> GpuResult<()> {
        let count = self.args.len() + 1;
        if count > 0xFFFF {
            return Err(MALFORMED_MODULE);
        }
        out.push(((count as u32) << 16) | self.op);
        out.extend_from_slice(&self.args);
        Ok(())
    }
}

/// The instructions after the five header words.
pub(super) fn split(words: &[u32]) -> GpuResult<Vec<Inst>> {
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(MALFORMED_MODULE);
        }
        insts.push(Inst::new(words[at] & 0xFFFF, &words[at + 1..at + count]));
        at += count;
    }
    Ok(insts)
}

/// Where the interface starts in an `OpEntryPoint`'s operands.
pub(super) fn interface_start(entry: &Inst) -> Option<usize> {
    let (_, used) = string(entry.args.get(2..)?)?;
    Some(2 + used)
}

/// The operand words of a function-body instruction that can be ids, so a
/// literal that happens to equal a variable's id is not taken for a use. The
/// literal-carrying instructions a fragment shader has are listed; every
/// other instruction's operands count whole, which can only over-refuse.
fn id_operands(inst: &Inst) -> Vec<u32> {
    let args = &inst.args;
    let head = |count: usize| args[..args.len().min(count)].to_vec();
    match inst.op {
        OP_LINE | OP_SWITCH => Vec::new(),
        OP_EXT_INST => args
            .iter()
            .enumerate()
            .filter(|&(at, _)| at != 3)
            .map(|(_, &word)| word)
            .collect(),
        OP_COMPOSITE_EXTRACT => head(3),
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => head(4),
        OP_LOOP_MERGE => head(2),
        OP_SELECTION_MERGE => head(1),
        // The function control and the storage class are literals.
        OP_FUNCTION => [args.get(..2), args.get(3..)]
            .into_iter()
            .flatten()
            .flatten()
            .copied()
            .collect(),
        OP_VARIABLE => args.get(3..).unwrap_or(&[]).to_vec(),
        OP_SPEC_CONSTANT_OP => args.get(3..).unwrap_or(&[]).to_vec(),
        _ => args.clone(),
    }
}

/// A fragment output the wrapper rewrites.
struct Fallback {
    location: u32,
    /// The original `Output` variable, its index and its `Output` pointer
    /// type.
    variable: u32,
    at: usize,
    pointer: u32,
    vector: u32,
    float: u32,
    /// The new `Output` variable that takes `Location`.
    output: u32,
}

/// A module being rewritten: its instructions as the module declared them,
/// and the insertions and removals that apply by their index.
struct Rewrite {
    insts: Vec<Inst>,
    /// Type id to the index of its declaration.
    types: HashMap<u32, usize>,
    next_id: u32,
    /// `Output` pointer type to the `Private` pointer type to the same type.
    private_of: HashMap<u32, u32>,
    dropped: HashSet<usize>,
    before: HashMap<usize, Vec<Inst>>,
    after: HashMap<usize, Vec<Inst>>,
}

impl Rewrite {
    fn id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    /// The operands of the type `id` when it is declared by `op`.
    fn type_args(&self, id: u32, op: u32) -> Option<&[u32]> {
        let inst = &self.insts[*self.types.get(&id)?];
        (inst.op == op).then_some(inst.args.as_slice())
    }

    /// The `Private` pointer type to the type `output_pointer` points to. A
    /// module may declare it already (types are not duplicated), and then
    /// it is reused: it moves up to just after `output_pointer` when it was
    /// declared later, so the variable the pointer types still follows it.
    /// Otherwise a new one is declared there. `output_pointer` itself, which
    /// other outputs share, is never edited.
    fn private_pointer(&mut self, output_pointer: u32) -> GpuResult<u32> {
        if let Some(&id) = self.private_of.get(&output_pointer) {
            return Ok(id);
        }
        let at = *self.types.get(&output_pointer).ok_or(MALFORMED_MODULE)?;
        let pointee = match self.type_args(output_pointer, OP_TYPE_POINTER) {
            Some(&[_, STORAGE_OUTPUT, pointee]) => pointee,
            _ => return Err(MALFORMED_MODULE),
        };
        let existing = self.insts.iter().position(|inst| {
            inst.op == OP_TYPE_POINTER
                && inst.args.get(1) == Some(&STORAGE_PRIVATE)
                && inst.args.get(2) == Some(&pointee)
        });
        let id = match existing {
            Some(found) => {
                let inst = self.insts[found].clone();
                if found > at {
                    self.dropped.insert(found);
                    self.after.entry(at).or_default().push(inst.clone());
                }
                inst.args[0]
            }
            None => {
                let id = self.id();
                self.after
                    .entry(at)
                    .or_default()
                    .push(Inst::new(OP_TYPE_POINTER, &[id, STORAGE_PRIVATE, pointee]));
                id
            }
        };
        self.private_of.insert(output_pointer, id);
        Ok(id)
    }
}

/// (RFC 0011 section 7.3) Rewrite the fragment entry point `entry_point` of
/// the module `words` so that each location in `fallback_locations`, which
/// holds an `A8Unorm` render target on the `R8_UNORM` fallback, writes the
/// alpha its shader produced into the red channel.
///
/// At each location `N` that has an `Output` variable:
///
/// 1. The variable must be a `vec4` of `f32`, not in a block or an array. It
///    becomes a `Private` variable: the `OpVariable`, every
///    `OpAccessChain`/`OpInBoundsAccessChain` rooted at it (directly or
///    through another chain) and their pointer types are retyped, a
///    `Private` pointer type is added when the module lacks one, and its
///    `Location` decoration is removed. A pointer type other outputs share
///    is never edited.
/// 2. A new `Output` `vec4` variable takes `Location N`. From SPIR-V 1.4 the
///    entry point's interface keeps the `Private` variable and lists the new
///    output too; before 1.4 the new output replaces it.
/// 3. Before every `OpReturn` of the entry function the private value `v` is
///    loaded and `(v.w, 0, 0, v.w)` is stored into the new output. A path
///    that discards writes nothing.
///
/// Every other location is untouched. The module comes back unchanged when
/// the list is empty or when no output sits at any listed location (a target
/// with no fragment output keeps its behaviour, RFC 0011 section 6.5).
///
/// Refused as `Unsupported("render target output")`: a variable that is not
/// a plain `vec4` of `f32`; one with a decoration other than `Location` and
/// `RelaxedPrecision` (a `Component`, an `Index`, a group decoration);
/// several variables at one location; a non-scalar, non-vector output at a
/// lower location, which may cover this one; an output another entry point
/// lists; and any use of a pointer into the variable other than `OpLoad`,
/// `OpStore` and `OpCopyMemory` through it and the chains above (an
/// `OpFunctionCall` argument, an `OpCopyObject`, a stored pointer, ...).
/// An entry point the module lacks is `InvalidArgument("shader entry
/// point")`; words that are not a module are `InvalidArgument("malformed
/// spir-v")`.
pub(crate) fn export_wrapper(
    words: &[u32],
    entry_point: &str,
    fallback_locations: &[u32],
) -> GpuResult<Vec<u32>> {
    if fallback_locations.is_empty() {
        return Ok(words.to_vec());
    }
    if words.len() < 5 || words[0] != MAGIC || words[1] > MAX_VERSION || words[1] & 0xFF00_00FF != 0
    {
        return Err(MALFORMED_MODULE);
    }
    let keeps_private = words[1] >= 0x0001_0400;
    let insts = split(words)?;
    let first_function = insts
        .iter()
        .position(|inst| inst.op == OP_FUNCTION)
        .ok_or(MALFORMED_MODULE)?;
    let mut types = HashMap::new();
    for (at, inst) in insts[..first_function].iter().enumerate() {
        if (19..=38).contains(&inst.op) {
            types.insert(*inst.args.first().ok_or(MALFORMED_MODULE)?, at);
        }
    }
    let mut rw = Rewrite {
        insts,
        types,
        next_id: words[3],
        private_of: HashMap::new(),
        dropped: HashSet::new(),
        before: HashMap::new(),
        after: HashMap::new(),
    };

    let (entry_at, function, interface_from) = rw
        .insts
        .iter()
        .enumerate()
        .find_map(|(at, inst)| {
            if inst.op != OP_ENTRY_POINT || inst.args.first() != Some(&FRAGMENT_MODEL) {
                return None;
            }
            let (name, used) = string(inst.args.get(2..)?)?;
            (name == entry_point).then(|| (at, inst.args[1], 2 + used))
        })
        .ok_or(GpuError::InvalidArgument("shader entry point"))?;
    let interface = rw.insts[entry_at].args[interface_from..].to_vec();

    // Locations and decorations.
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut decorations: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut indirect: HashSet<u32> = HashSet::new();
    // `(struct, member, Location)` of every member decorated with a location:
    // an `Output` block places its members by these, not by a `Location` on
    // its variable.
    let mut member_locations: Vec<(u32, u32, u32)> = Vec::new();
    // `OpGroupDecorate` and `OpGroupMemberDecorate`, resolved below.
    let mut group_decorate: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut group_members: Vec<(u32, Vec<u32>)> = Vec::new();
    for inst in &rw.insts[..first_function] {
        match inst.op {
            OP_MEMBER_DECORATE => {
                if let &[structure, member, DECORATION_LOCATION, place, ..] = inst.args.as_slice() {
                    member_locations.push((structure, member, place));
                }
            }
            OP_DECORATE => {
                let &[target, kind, ref rest @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                decorations.entry(target).or_default().push(kind);
                if kind == DECORATION_LOCATION {
                    location.insert(target, *rest.first().ok_or(MALFORMED_MODULE)?);
                }
            }
            OP_GROUP_DECORATE => {
                let &[group, ref targets @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                group_decorate.push((group, targets.to_vec()));
            }
            OP_GROUP_MEMBER_DECORATE => {
                let &[group, ref pairs @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                group_members.push((group, pairs.to_vec()));
            }
            OP_DECORATE_ID | OP_DECORATE_STRING => indirect.extend(inst.args.first()),
            _ => {}
        }
    }
    // A decoration group is an id decorated like any other (`OpDecorate
    // %group ...`) and applied to its targets by `OpGroupDecorate`. Resolve
    // what the group says onto each target, so a `Location` that arrives
    // through a group is a location of that variable (or block member), not
    // a location of an id nothing else names. The kinds join the target's, so
    // the decorations the wrapper cannot keep are refused as for a direct
    // one; a `Location` that came through a group is `grouped_location`,
    // which the wrapper refuses at a fallback location because it would have
    // to edit the group's decoration, shared with every other target.
    let mut grouped_location: HashSet<u32> = HashSet::new();
    for (group, targets) in &group_decorate {
        let kinds = decorations.get(group).cloned().unwrap_or_default();
        let place = location.get(group).copied();
        for &target in targets {
            decorations
                .entry(target)
                .or_default()
                .extend(kinds.iter().copied());
            if let Some(place) = place {
                location.entry(target).or_insert(place);
                grouped_location.insert(target);
            }
        }
    }
    for (group, pairs) in &group_members {
        if let Some(&place) = location.get(group) {
            for pair in pairs.chunks_exact(2) {
                member_locations.push((pair[0], pair[1], place));
            }
        }
    }

    // The entry point's `Output` variables: (index, id, pointer type).
    let outputs: Vec<(usize, u32, u32)> = rw.insts[..first_function]
        .iter()
        .enumerate()
        .filter(|(_, inst)| {
            inst.op == OP_VARIABLE
                && inst.args.get(2) == Some(&STORAGE_OUTPUT)
                && interface.contains(&inst.args[1])
        })
        .map(|(at, inst)| (at, inst.args[1], inst.args[0]))
        .collect();

    let mut fallbacks: Vec<Fallback> = Vec::new();
    let mut seen = HashSet::new();
    for &n in fallback_locations {
        if !seen.insert(n) {
            continue;
        }
        // An array, matrix or struct output at a lower location can cover
        // this one, and the scan does not follow it, so it is refused.
        for &(_, variable, pointer) in &outputs {
            if location.get(&variable).is_some_and(|&lower| lower < n) {
                let pointee = rw
                    .type_args(pointer, OP_TYPE_POINTER)
                    .and_then(|args| args.get(2).copied());
                let plain = pointee.is_some_and(|ty| {
                    rw.types.get(&ty).is_some_and(|&at| {
                        matches!(
                            rw.insts[at].op,
                            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
                        )
                    })
                });
                if !plain {
                    return Err(REFUSED_OUTPUT);
                }
            }
        }
        // An `Output` block (or an array of them) places its members with
        // member `Location`s. The wrapper retypes whole variables only, so a
        // member at this location, or a non-scalar member or an array of
        // blocks that can reach it from below, cannot be rewritten, and
        // skipping it as "no output here" would store the shader's red where
        // the fallback needs its alpha. A block that does not reach `n` is
        // left alone.
        for &(_, _, pointer) in &outputs {
            let mut ty = rw
                .type_args(pointer, OP_TYPE_POINTER)
                .and_then(|args| args.get(2).copied());
            let mut arrayed = false;
            while let Some(element) = ty.and_then(|ty| rw.type_args(ty, OP_TYPE_ARRAY)) {
                arrayed = true;
                ty = element.get(1).copied();
            }
            let Some(members) = ty.and_then(|ty| rw.type_args(ty, OP_TYPE_STRUCT)) else {
                continue;
            };
            let structure = ty.unwrap_or_default();
            for &(owner, member, place) in &member_locations {
                if owner != structure {
                    continue;
                }
                let plain = members.get(1 + member as usize).is_some_and(|&member_ty| {
                    rw.types.get(&member_ty).is_some_and(|&at| {
                        matches!(
                            rw.insts[at].op,
                            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
                        )
                    })
                });
                if place == n || (place < n && (arrayed || !plain)) {
                    return Err(REFUSED_OUTPUT);
                }
            }
        }
        let mut here = outputs
            .iter()
            .filter(|&&(_, variable, _)| location.get(&variable) == Some(&n));
        let Some(&(at, variable, pointer)) = here.next() else {
            continue;
        };
        if here.next().is_some() {
            return Err(REFUSED_OUTPUT);
        }
        // The variable is a plain `vec4` of `f32`.
        let pointee = rw
            .type_args(pointer, OP_TYPE_POINTER)
            .and_then(|args| args.get(2).copied())
            .ok_or(MALFORMED_MODULE)?;
        let component = match rw.type_args(pointee, OP_TYPE_VECTOR) {
            Some(&[_, component, 4]) => component,
            _ => return Err(REFUSED_OUTPUT),
        };
        if !matches!(rw.type_args(component, OP_TYPE_FLOAT), Some(&[_, 32])) {
            return Err(REFUSED_OUTPUT);
        }
        // Only `Location`, which moves, and `RelaxedPrecision` may stay.
        if indirect.contains(&variable)
            || grouped_location.contains(&variable)
            || decorations.get(&variable).is_some_and(|kinds| {
                kinds.iter().any(|&kind| {
                    !matches!(kind, DECORATION_LOCATION | DECORATION_RELAXED_PRECISION)
                })
            })
        {
            return Err(REFUSED_OUTPUT);
        }
        // Another entry point that lists it would need the same rewrite.
        for (other, inst) in rw.insts.iter().enumerate() {
            if inst.op == OP_ENTRY_POINT
                && other != entry_at
                && interface_start(inst).is_some_and(|from| inst.args[from..].contains(&variable))
            {
                return Err(REFUSED_OUTPUT);
            }
        }
        let output = rw.id();
        fallbacks.push(Fallback {
            location: n,
            variable,
            at,
            pointer,
            vector: pointee,
            float: component,
            output,
        });
    }
    if fallbacks.is_empty() {
        return Ok(words.to_vec());
    }

    // Every pointer into a variable: the variable and the access chains
    // rooted at it, found until no new one appears.
    let mut tracked: HashSet<u32> = fallbacks.iter().map(|fb| fb.variable).collect();
    let mut chains: Vec<usize> = Vec::new();
    loop {
        let known = chains.len();
        for (at, inst) in rw.insts.iter().enumerate().skip(first_function) {
            if matches!(inst.op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && inst.args.len() >= 3
                && tracked.contains(&inst.args[2])
                && tracked.insert(inst.args[1])
            {
                chains.push(at);
            }
        }
        if chains.len() == known {
            break;
        }
    }
    // A pointer into a variable is loaded from, stored through, copied from
    // or into, or the base of a chain; any other use is refused.
    for (at, inst) in rw.insts.iter().enumerate() {
        if at < first_function && inst.op != OP_SPEC_CONSTANT_OP {
            continue;
        }
        let others = match inst.op {
            OP_LOAD | OP_COPY_MEMORY => Vec::new(),
            OP_STORE => inst.args.get(1..2).unwrap_or(&[]).to_vec(),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                inst.args.get(3..).unwrap_or(&[]).to_vec()
            }
            _ => id_operands(inst),
        };
        if others.iter().any(|id| tracked.contains(id)) {
            return Err(REFUSED_OUTPUT);
        }
    }

    // Retype the variables and the chains.
    for fb in &fallbacks {
        let private = rw.private_pointer(fb.pointer)?;
        let variable = &mut rw.insts[fb.at].args;
        variable[0] = private;
        variable[2] = STORAGE_PRIVATE;
    }
    for &at in &chains {
        let result = rw.insts[at].args[0];
        let private = rw.private_pointer(result)?;
        rw.insts[at].args[0] = private;
    }

    // The new outputs, their locations, and the zero each export needs.
    let mut zero: HashMap<u32, u32> = HashMap::new();
    let mut globals: Vec<Inst> = Vec::new();
    for fb in &fallbacks {
        if !zero.contains_key(&fb.float) {
            let existing = rw.insts[..first_function]
                .iter()
                .find(|inst| {
                    inst.op == OP_CONSTANT
                        && inst.args.len() == 3
                        && inst.args[0] == fb.float
                        && inst.args[2] == 0
                })
                .map(|inst| inst.args[1]);
            let id = match existing {
                Some(id) => id,
                None => {
                    let id = rw.id();
                    globals.push(Inst::new(OP_CONSTANT, &[fb.float, id, 0]));
                    id
                }
            };
            zero.insert(fb.float, id);
        }
        globals.push(Inst::new(
            OP_VARIABLE,
            &[fb.pointer, fb.output, STORAGE_OUTPUT],
        ));
        let old = rw
            .insts
            .iter()
            .position(|inst| {
                inst.op == OP_DECORATE
                    && inst.args.first() == Some(&fb.variable)
                    && inst.args.get(1) == Some(&DECORATION_LOCATION)
            })
            .ok_or(MALFORMED_MODULE)?;
        rw.dropped.insert(old);
        rw.after.entry(old).or_default().push(Inst::new(
            OP_DECORATE,
            &[fb.output, DECORATION_LOCATION, fb.location],
        ));

        let interface = &mut rw.insts[entry_at].args;
        if keeps_private {
            interface.push(fb.output);
        } else {
            let slot = interface[interface_from..]
                .iter()
                .position(|&id| id == fb.variable)
                .ok_or(MALFORMED_MODULE)?;
            interface[interface_from + slot] = fb.output;
        }
    }
    rw.before.entry(first_function).or_default().extend(globals);

    // The exports, before every return of the entry function.
    let start = rw
        .insts
        .iter()
        .position(|inst| inst.op == OP_FUNCTION && inst.args.get(1) == Some(&function))
        .ok_or(MALFORMED_MODULE)?;
    let end = rw.insts[start..]
        .iter()
        .position(|inst| inst.op == OP_FUNCTION_END)
        .map(|offset| start + offset)
        .ok_or(MALFORMED_MODULE)?;
    let returns: Vec<usize> = (start..end)
        .filter(|&at| rw.insts[at].op == OP_RETURN)
        .collect();
    for at in returns {
        for fb in &fallbacks {
            let (value, alpha, packed) = (rw.id(), rw.id(), rw.id());
            let zero = zero[&fb.float];
            rw.before.entry(at).or_default().extend([
                Inst::new(OP_LOAD, &[fb.vector, value, fb.variable]),
                Inst::new(OP_COMPOSITE_EXTRACT, &[fb.float, alpha, value, 3]),
                Inst::new(
                    OP_COMPOSITE_CONSTRUCT,
                    &[fb.vector, packed, alpha, zero, zero, alpha],
                ),
                Inst::new(OP_STORE, &[fb.output, packed]),
            ]);
        }
    }

    let Rewrite {
        insts,
        next_id,
        dropped,
        mut before,
        mut after,
        ..
    } = rw;
    let mut out = words[..5].to_vec();
    out[3] = next_id;
    for (at, inst) in insts.iter().enumerate() {
        for added in before.remove(&at).iter().flatten() {
            added.encode(&mut out)?;
        }
        if !dropped.contains(&at) {
            inst.encode(&mut out)?;
        }
        for added in after.remove(&at).iter().flatten() {
            added.encode(&mut out)?;
        }
    }
    Ok(out)
}
