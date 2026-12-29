//! `vccz` (251) and `execz` (252) as source operands: sweep every opcode that
//! takes a scalar source and report which the emitter accepts.

use super::*;
use std::collections::BTreeMap;

/// One instruction with the source under test at one position.
fn forms(source: u32) -> Vec<(String, Vec<u32>)> {
    let s = source;
    let mut out = Vec::new();
    let other = 129u32;
    for op in 0..256 {
        out.push((
            format!("sop1 {op} src0"),
            vec![0xBE80_0000 | (4 << 16) | (op << 8) | s],
        ));
    }
    for op in 0..0x60 {
        let head = 0x8000_0000 | (op << 23) | (4 << 16);
        out.push((format!("sop2 {op} src0"), vec![head | (other << 8) | s]));
        out.push((format!("sop2 {op} src1"), vec![head | (s << 8) | other]));
    }
    for op in 0..128 {
        let head = 0xBF00_0000 | (op << 16);
        out.push((format!("sopc {op} src0"), vec![head | (other << 8) | s]));
        out.push((format!("sopc {op} src1"), vec![head | (s << 8) | other]));
    }
    for op in 0..256 {
        out.push((
            format!("vop1 {op} src0"),
            vec![0x7E00_0000 | (4 << 17) | (op << 9) | s],
        ));
        out.push((
            format!("vop1 {op} sdwa"),
            vec![
                0x7E00_0000 | (4 << 17) | (op << 9) | 249,
                s | (6 << 8) | (6 << 16) | (1 << 23),
            ],
        ));
    }
    for op in 0..62 {
        let head = (op << 25) | (4 << 17) | (1 << 9);
        out.push((format!("vop2 {op} src0"), vec![head | s]));
        out.push((format!("vop2 {op} src0 lit"), vec![head | s, 0x3F80_0000]));
        out.push((
            format!("vop2 {op} sdwa0"),
            vec![head | 249, s | (6 << 8) | (6 << 16) | (1 << 23) | (6 << 24)],
        ));
        out.push((
            format!("vop2 {op} sdwa1"),
            vec![
                (op << 25) | (4 << 17) | (s << 9) | 249,
                1 | (6 << 8) | (6 << 16) | (6 << 24) | (1 << 31),
            ],
        ));
    }
    for op in 0..256 {
        let head = 0x7C00_0000 | (op << 17) | (1 << 9);
        out.push((format!("vopc {op} src0"), vec![head | s]));
        out.push((
            format!("vopc {op} sdwa0"),
            vec![head | 249, s | (6 << 16) | (1 << 23) | (6 << 24)],
        ));
    }
    for op in 0..1024 {
        for (dst, sdst) in [(4u32, 0u32), (4, 106)] {
            let word0 = 0xD400_0000 | (op << 16) | (sdst << 8) | dst;
            for (position, third) in [(0, 258), (0, 106), (1, 258), (1, 106), (2, 0)] {
                let mut src = [257u32, 258, third];
                src[position] = s;
                out.push((
                    format!("vop3 {op} src{position}"),
                    vec![word0, src[0] | (src[1] << 9) | (src[2] << 18)],
                ));
            }
        }
    }
    for op in 0..128 {
        for offen in [0, 1u32 << 12] {
            out.push((
                format!("mubuf {op} soffset"),
                vec![0xE000_0000 | (op << 18) | offen, 1 | (4 << 8) | (s << 24)],
            ));
        }
    }
    for op in 0..16 {
        out.push((
            format!("mtbuf {op} soffset"),
            vec![
                0xE800_0000 | (op << 16) | (22 << 19),
                1 | (4 << 8) | (s << 24),
            ],
        ));
    }
    out
}

/// The instruction alone, and followed by a read of everything it can write.
fn programs(inst: &[u32]) -> [Vec<u32>; 2] {
    let setup = [0x7E02_0281, 0x7E04_0282]; // v1 = 1, v2 = 2
    let mut bare = setup.to_vec();
    bare.extend_from_slice(inst);
    let mut read = bare.clone();
    bare.push(0xBF81_0000);
    read.extend([
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E0C_0206, // v_mov_b32 v6, s6
        0x020E_1080, // v_cndmask_b32 v7, 0, v8, vcc
        0x7E12_0204, // v_mov_b32 v9, s4
        0x7E14_0205, // v_mov_b32 v10, s5
        0x7E16_0281, // v_mov_b32 v11, 1
    ]);
    for (i, data) in [4u32, 5, 6, 7, 9, 10, 11].into_iter().enumerate() {
        read.extend([0xDC70_8000 | (4 * i as u32), (data << 8) | 3]);
    }
    read.push(0xBF81_0000);
    [bare, read]
}

fn emits(words: &[u32], wave64: bool) -> Result<bool, &'static str> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let Ok(program) = crate::ir::build(&code, wave64, 256) else {
        return Err("undecodable");
    };
    match emit_compute(&program, &no_io(), 4, [1, 1, 1]) {
        Ok(_) => Ok(true),
        Err(ShaderError::Unsupported { what, .. }) => Err(what),
        Err(_) => Err("error"),
    }
}

#[test]
fn sweep() {
    let control = forms(129);
    let control_mask = forms(106);
    for (flag, name) in [(251, "vccz"), (252, "execz")] {
        let mut accepted = BTreeMap::new();
        let mut refusals = BTreeMap::<&str, usize>::new();
        let mut decoded = std::collections::BTreeSet::new();
        let mut controlled = std::collections::BTreeSet::new();
        for (index, (label, inst)) in forms(flag).iter().enumerate() {
            for wave64 in [false, true] {
                for (tail, words) in programs(inst).iter().enumerate() {
                    match emits(words, wave64) {
                        Ok(_) => _ = accepted.insert(label.clone(), (wave64, tail)),
                        Err("undecodable") => continue,
                        Err(what) => *refusals.entry(what).or_default() += 1,
                    }
                    decoded.insert(label.clone());
                    for other in [&control[index].1, &control_mask[index].1] {
                        if emits(&programs(other)[tail], wave64) == Ok(true) {
                            controlled.insert(label.clone());
                        }
                    }
                }
            }
        }
        println!(
            "== {name}: {} forms decode, {} emit with an ordinary source",
            decoded.len(),
            controlled.len()
        );
        println!("accepted with the flag: {accepted:?}");
        println!("refusals: {refusals:?}");
        let uncontrolled: Vec<&String> = decoded.difference(&controlled).collect();
        println!("never emitted even with an ordinary source: {uncontrolled:?}");
    }
}
