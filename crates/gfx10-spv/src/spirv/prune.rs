//! Removes `OpPhi` results and unreferenced pure `Function` `OpVariable`s
//! (along with their `OpLoad`s and `OpStore`s) that nothing consumes.
//!
//! The structurizer carries values across every merge and ladder header before
//! it knows which of them a later block reads. An `OpPhi` has no effect beyond
//! its result, and a scalar `Function` variable that is never addressed beyond
//! plain `OpLoad`/`OpStore` has no effect beyond its loads, so any that no
//! other instruction reaches, directly or through other phis/loads/stores, can
//! be deleted.

const OP_NAME: u32 = 5;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_PHI: u32 = 245;
const STORAGE_FUNCTION: u32 = 7;
const HEADER: usize = 5;

/// The instructions of a module after its header.
fn instructions(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut at = HEADER;
    std::iter::from_fn(move || {
        let length = (*words.get(at)? >> 16) as usize;
        let inst = words.get(at..at + length.max(1))?;
        at += inst.len();
        Some(inst)
    })
}

#[cfg(test)]
thread_local! {
    /// Lets a test emit a module as it was before the pass.
    pub(super) static KEEP_DEAD_PHIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `words` without the `OpPhi`s (and pure `Function` `OpVariable`s, loads, and
/// stores) nothing consumes.
pub(super) fn dead_phis(words: Vec<u32>) -> Vec<u32> {
    #[cfg(test)]
    if KEEP_DEAD_PHIS.get() {
        return words;
    }
    let bound = words.get(3).copied().unwrap_or(0) as usize;
    let mut phis: Vec<Option<&[u32]>> = vec![None; bound];
    let mut is_fn_var = vec![false; bound];
    let mut escaped = vec![false; bound];

    // Pass 1: collect all `OpPhi`s and uninitialized `Function` `OpVariable`s.
    for inst in instructions(&words) {
        let op = inst[0] & 0xFFFF;
        if op == OP_PHI
            && let Some(slot) = phis.get_mut(inst[2] as usize)
        {
            *slot = Some(inst);
        } else if op == OP_VARIABLE
            && inst.len() == 4
            && inst[3] == STORAGE_FUNCTION
            && let Some(slot) = is_fn_var.get_mut(inst[2] as usize)
        {
            *slot = true;
        }
    }

    // Pass 2: mark any `Function` variable that is used in any way other than
    // the pointer operand of a plain 3-word `OpStore` or 4-word `OpLoad`.
    let has_fn_vars = is_fn_var.iter().any(|&v| v);
    if has_fn_vars {
        for inst in instructions(&words) {
            let op = inst[0] & 0xFFFF;
            match op {
                OP_NAME | OP_DECORATE | OP_VARIABLE => continue,
                OP_STORE if inst.len() == 3 => {
                    // `inst[1]` is the destination pointer (allowed); `inst[2]` is the value.
                    if let Some(slot) = escaped.get_mut(inst[2] as usize) {
                        *slot = true;
                    }
                }
                OP_LOAD if inst.len() == 4 => {
                    // `inst[3]` is the source pointer (allowed); check type/result slots.
                    for &word in &inst[1..3] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
                OP_CONSTANT => {
                    for &word in &inst[1..3.min(inst.len())] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
                _ => {
                    for &word in &inst[1..] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
    }

    let is_pure_var = |id: usize| -> bool { id < bound && is_fn_var[id] && !escaped[id] };

    // Pass 3: index pure `OpLoad`s and pure `OpStore`s.
    let mut load_var: Vec<u32> = if has_fn_vars {
        vec![0; bound]
    } else {
        Vec::new()
    };
    let mut var_stores: Vec<Vec<u32>> = if has_fn_vars {
        vec![Vec::new(); bound]
    } else {
        Vec::new()
    };
    if has_fn_vars {
        for inst in instructions(&words) {
            let op = inst[0] & 0xFFFF;
            if op == OP_LOAD && inst.len() == 4 {
                let ptr = inst[3] as usize;
                let res = inst[2] as usize;
                if is_pure_var(ptr) && res < bound {
                    load_var[res] = inst[3];
                }
            } else if op == OP_STORE && inst.len() == 3 {
                let ptr = inst[1] as usize;
                if is_pure_var(ptr) {
                    var_stores[ptr].push(inst[2]);
                }
            }
        }
    }

    // Pass 4: mark live `OpPhi`s, pure `OpLoad`s, and pure `Function` variables.
    let mut live_phi = vec![false; bound];
    let mut live_load = vec![false; if has_fn_vars { bound } else { 0 }];
    let mut live_var = vec![false; if has_fn_vars { bound } else { 0 }];
    enum Item {
        Phi(usize),
        Load(usize),
        Var(usize),
    }
    let mut work: Vec<Item> = Vec::new();
    let mark = |id: u32,
                work: &mut Vec<Item>,
                phis: &[Option<&[u32]>],
                load_var: &[u32],
                live_phi: &mut [bool],
                live_load: &mut [bool]| {
        let id = id as usize;
        if id >= bound {
            return;
        }
        if phis[id].is_some() && !live_phi[id] {
            live_phi[id] = true;
            work.push(Item::Phi(id));
        } else if has_fn_vars && load_var[id] != 0 && !live_load[id] {
            live_load[id] = true;
            work.push(Item::Load(id));
        }
    };

    // Any operand word that equals a phi's or pure load's id counts as a use.
    // A literal that happens to do so only keeps the instruction live.
    for inst in instructions(&words) {
        let op = inst[0] & 0xFFFF;
        match op {
            OP_PHI | OP_NAME | OP_DECORATE => continue,
            OP_LOAD if has_fn_vars && inst.len() == 4 && is_pure_var(inst[3] as usize) => continue,
            OP_STORE if has_fn_vars && inst.len() == 3 && is_pure_var(inst[1] as usize) => continue,
            OP_CONSTANT => {
                for &word in &inst[1..3.min(inst.len())] {
                    mark(
                        word,
                        &mut work,
                        &phis,
                        &load_var,
                        &mut live_phi,
                        &mut live_load,
                    );
                }
            }
            _ => {
                for &word in &inst[1..] {
                    mark(
                        word,
                        &mut work,
                        &phis,
                        &load_var,
                        &mut live_phi,
                        &mut live_load,
                    );
                }
            }
        }
    }
    while let Some(item) = work.pop() {
        match item {
            Item::Phi(id) => {
                let inst = phis[id].expect("a marked phi");
                for pair in inst[3..].chunks(2) {
                    mark(
                        pair[0],
                        &mut work,
                        &phis,
                        &load_var,
                        &mut live_phi,
                        &mut live_load,
                    );
                }
            }
            Item::Load(id) => {
                let v = load_var[id] as usize;
                if v != 0 && !live_var[v] {
                    live_var[v] = true;
                    work.push(Item::Var(v));
                }
            }
            Item::Var(v) => {
                for &val in &var_stores[v] {
                    mark(
                        val,
                        &mut work,
                        &phis,
                        &load_var,
                        &mut live_phi,
                        &mut live_load,
                    );
                }
            }
        }
    }

    let mut dead_id = vec![false; bound];
    let mut any_dead = false;
    for id in 0..bound {
        if (phis[id].is_some() && !live_phi[id])
            || (has_fn_vars && load_var[id] != 0 && !live_load[id])
            || (has_fn_vars && is_pure_var(id) && !live_var[id])
        {
            dead_id[id] = true;
            any_dead = true;
        }
    }
    if !any_dead {
        return words;
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..HEADER]);
    for inst in instructions(&words) {
        let drop = match inst[0] & 0xFFFF {
            OP_PHI => inst
                .get(2)
                .is_some_and(|&id| dead_id.get(id as usize) == Some(&true)),
            OP_VARIABLE if has_fn_vars && inst.len() == 4 && inst[3] == STORAGE_FUNCTION => {
                dead_id.get(inst[2] as usize) == Some(&true)
            }
            OP_LOAD if has_fn_vars && inst.len() == 4 && is_pure_var(inst[3] as usize) => {
                dead_id.get(inst[2] as usize) == Some(&true)
            }
            OP_STORE if has_fn_vars && inst.len() == 3 && is_pure_var(inst[1] as usize) => {
                dead_id.get(inst[1] as usize) == Some(&true)
            }
            OP_NAME | OP_DECORATE => inst
                .get(1)
                .is_some_and(|&id| dead_id.get(id as usize) == Some(&true)),
            _ => false,
        };
        if !drop {
            out.extend_from_slice(inst);
        }
    }
    out
}
