//! Removes `OpPhi` results that nothing consumes.
//!
//! The structurizer carries values across every merge and ladder header before
//! it knows which of them a later block reads. An `OpPhi` has no effect beyond
//! its result, so one that no other instruction reaches, directly or through
//! other phis, can be deleted.

const OP_NAME: u32 = 5;
const OP_CONSTANT: u32 = 43;
const OP_DECORATE: u32 = 71;
const OP_PHI: u32 = 245;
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

/// `words` without the `OpPhi`s nothing consumes.
pub(super) fn dead_phis(words: Vec<u32>) -> Vec<u32> {
    #[cfg(test)]
    if KEEP_DEAD_PHIS.get() {
        return words;
    }
    let bound = words.get(3).copied().unwrap_or(0) as usize;
    let mut phis: Vec<Option<&[u32]>> = vec![None; bound];
    for inst in instructions(&words) {
        if inst[0] & 0xFFFF == OP_PHI
            && let Some(slot) = phis.get_mut(inst[2] as usize)
        {
            *slot = Some(inst);
        }
    }
    let mut live = vec![false; bound];
    let mut work = Vec::new();
    let mut mark = |id: u32, work: &mut Vec<usize>| {
        let id = id as usize;
        if phis.get(id).is_some_and(Option::is_some) && !live[id] {
            live[id] = true;
            work.push(id);
        }
    };
    // Any operand word that equals a phi's id counts as a use. A literal that
    // happens to do so only keeps a phi.
    for inst in instructions(&words) {
        let operands = match inst[0] & 0xFFFF {
            OP_PHI | OP_NAME | OP_DECORATE => continue,
            OP_CONSTANT => 1..3,
            _ => 1..inst.len(),
        };
        for &word in &inst[operands] {
            mark(word, &mut work);
        }
    }
    while let Some(id) = work.pop() {
        let inst = phis[id].expect("a marked phi");
        for pair in inst[3..].chunks(2) {
            mark(pair[0], &mut work);
        }
    }
    let dead: Vec<bool> = phis
        .iter()
        .zip(&live)
        .map(|(phi, &live)| phi.is_some() && !live)
        .collect();
    if !dead.contains(&true) {
        return words;
    }
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..HEADER]);
    for inst in instructions(&words) {
        let target = match inst[0] & 0xFFFF {
            OP_PHI => Some(inst[2]),
            OP_NAME | OP_DECORATE => Some(inst[1]),
            _ => None,
        };
        if !target.is_some_and(|id| dead.get(id as usize) == Some(&true)) {
            out.extend_from_slice(inst);
        }
    }
    out
}
