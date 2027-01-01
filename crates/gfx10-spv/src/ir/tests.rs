use crate::ShaderError;

use super::cfg::{
    link, remove_trivial_phis_steps, split_irreducible, split_shared_loop_exits,
    split_shared_selection_guards,
};
use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;

/// `buffer_load_dword v0, off, s[0:3], 0`, with `glc` or `dlc` as asked.
fn load(glc: bool, dlc: bool) -> [u32; 2] {
    let cache = (u32::from(glc) << 14) | (u32::from(dlc) << 15);
    [0xE030_0000 | cache, 0x7D00_0000]
}

fn build_result(words: &[u32]) -> Result<Program, ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    build(&code, false, 256)
}

/// `v_mov_b32 v1, 0 ; L: load v0 ; v_cmp_eq_u32 vcc_lo, 0, v0 ; <tail>`.
fn spin(load: [u32; 2], tail: &[u32]) -> Vec<u32> {
    let mut words = vec![0x7E02_0280, load[0], load[1], 0x7D84_0080];
    words.extend(tail);
    words.push(S_ENDPGM);
    words
}

/// `s_cbranch_vccnz L`.
const ON_VCC: [u32; 1] = [0xBF87_FFFC];
/// `s_andn2_b32 exec_lo, exec_lo, vcc_lo ; s_cbranch_execnz L`.
const ON_EXEC: [u32; 2] = [0x8A7E_6A7E, 0xBF89_FFFB];

#[test]
fn a_loop_waiting_on_a_coherent_load_is_found() {
    for (glc, dlc) in [(true, false), (false, true), (true, true)] {
        for tail in [&ON_VCC[..], &ON_EXEC[..]] {
            let program = build_result(&spin(load(glc, dlc), tail)).expect("accepted");
            let wait = coherent_wait_loads(&program).expect("wait analysis");
            assert_eq!(wait.len(), 1, "glc={glc} dlc={dlc}");
            let &(b, i) = wait.iter().next().unwrap();
            assert_eq!(program.blocks[b].insts[i].machine.offset, 4);
        }
    }
}

#[test]
fn a_plain_load_or_a_loop_that_does_not_wait_on_it_is_not_marked() {
    for tail in [&ON_VCC[..], &ON_EXEC[..]] {
        let p = build_result(&spin(load(false, false), tail)).expect("plain load");
        assert!(coherent_wait_loads(&p).expect("wait").is_empty());
    }
    // s_mov_b32 s4, 0 ; L: load glc ; s_add_i32 s4, s4, 1 ;
    // s_cmp_lg_u32 s4, 4 ; s_cbranch_scc1 L: the counter ends the loop.
    let [w0, w1] = load(true, true);
    let p = build_result(&[
        0xBE84_0380,
        w0,
        w1,
        0x8104_8104,
        0xBF07_8404,
        0xBF85_FFFB,
        S_ENDPGM,
    ])
    .expect("counted loop");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());
    // load glc ; v_cmp ; s_cbranch_vccnz over v_mov_b32: no loop.
    let p = build_result(&[w0, w1, 0x7D84_0080, 0xBF87_0001, 0x7E02_0280, S_ENDPGM])
        .expect("no loop");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());
}

fn build_words(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    build(&code, wave64, 256).unwrap()
}

/// Scalar destination codes can name constants rather than registers.
/// The parking search must handle them without indexing past its table.
#[test]
fn scalar_codes_past_the_registers_do_not_panic() {
    // v_writelane_b32 v1, s0, 0: make the scalar parking search run.
    const PARK: [u32; 2] = [0xD761_0001, 0x0001_0000];
    for (words, wave64) in [
        ([0xD4C5_A8D7, 0x9342_BFA0], true),
        ([0xD401_53FF, 0x0509_8D04], false),
        ([0xD4EC_FE8B, 0x1234_5678], false),
    ] {
        let words = [&PARK[..], &words[..], &[S_ENDPGM]].concat();
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = build(&code, wave64, 256);
    }
}

fn input(p: &Program, reg: Reg) -> Value {
    p.inputs.iter().find(|i| i.0 == reg).expect("input").1
}

/// `if (v0 < s0) { ... }` whose body changes s6: `body` are its words, `after` what
/// follows the join.
fn skip(body: &[u32], after: &[u32]) -> Program {
    let mut w = vec![
        0xBE94_0306,                     // s_mov_b32 s20, s6
        0x7D88_0000,                     // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                     // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    w.extend_from_slice(body);
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w.extend_from_slice(after);
    w.push(S_ENDPGM);
    build_words(&w, true)
}

fn skips(p: &Program) -> usize {
    p.blocks
        .iter()
        .filter(|b| b.insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .count()
}

#[test]
fn a_skip_is_left_out_when_the_scalars_it_changes_come_back_or_are_not_read() {
    const SET: u32 = 0xBE86_0385; // s_mov_b32 s6, 5
    const USE: u32 = 0x7E02_0206; // v_mov_b32 v1, s6
    const BACK: u32 = 0xBE86_0314; // s_mov_b32 s6, s20
    const READ: u32 = 0x7E04_0206; // v_mov_b32 v2, s6
    // s6 is changed in the body and read after the join: the branch stays
    let kept = skip(&[SET, USE], &[READ]);
    assert_eq!(skips(&kept), 1);
    assert!(without_skips(&kept, false).is_none());
    assert!(without_skips(&kept, true).is_none());
    // ... put back by a copy of what it held (as a scalar parked in a VGPR lane comes
    // back): every lane may walk the body
    let back = skip(&[SET, USE, BACK], &[READ]);
    assert!(without_skips(&back, false).is_none());
    assert_eq!(skips(&without_skips(&back, true).expect("left out")), 0);
    // ... or not read after the join at all
    let unread = skip(&[SET, USE], &[]);
    assert_eq!(skips(&without_skips(&unread, false).expect("left out")), 0);
    assert_eq!(skips(&without_skips(&unread, true).expect("left out")), 0);
    // ... or read only by a restore of EXEC that nothing uses before the next one
    // (s_mov_b64 exec, s[6:7]; s_mov_b64 exec, s[12:13]; v_mov_b32 v2, s0)
    let idle = skip(&[SET, USE], &[0xBEFE_0406, 0xBEFE_040C, 0x7E04_0200]);
    assert!(without_skips(&idle, false).is_none());
    assert_eq!(skips(&without_skips(&idle, true).expect("left out")), 0);
}

#[test]
fn joins_get_phis_only_where_values_differ() {
    let code = [
        0xBF06_0100, // s_cmp_eq_u32 s0, s1
        0xBF85_0001, // s_cbranch_scc1 -> 12
        0xBE82_0380, // s_mov_b32 s2, 0
        0x7E00_0202, // 12: v_mov_b32 v0, s2
        0x7E02_0200, // v_mov_b32 v1, s0
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let p = build_words(&code, wave64);
        let [b0, b1, b2] = &p.blocks[..] else {
            panic!("{:?}", p.blocks)
        };
        assert_eq!(
            b0.exit,
            Exit::Branch {
                taken: 2,
                not_taken: 1
            }
        );
        assert_eq!(b1.exit, Exit::Jump(2));
        assert_eq!(b2.preds, [0, 1]);
        assert_eq!(b0.insts[1].read(Reg::Scc), b0.insts[0].write(Reg::Scc));

        // s2 differs per path; s0, EXEC, v0 and v1 do not.
        let [phi] = &b2.phis[..] else {
            panic!("{:?}", b2.phis)
        };
        assert_eq!(phi.reg, Reg::S(2));
        assert_eq!(
            phi.args,
            [input(&p, Reg::S(2)), b1.insts[0].write(Reg::S(2)).unwrap()]
        );
        let [mov0, mov1, end] = &b2.insts[..] else {
            panic!()
        };
        assert_eq!(mov0.read(Reg::S(2)), Some(phi.value));
        assert_eq!(mov1.read(Reg::S(0)), Some(input(&p, Reg::S(0))));
        // The old v1 is read: lanes outside EXEC keep it.
        assert_eq!(mov1.read(Reg::V(1)), Some(input(&p, Reg::V(1))));
        assert_eq!(mov1.read(Reg::S(EXEC)), Some(input(&p, Reg::S(EXEC))));
        assert_eq!(mov1.read(Reg::S(EXEC + 1)).is_some(), wave64);
        assert_eq!((end.name(), b2.exit), ("s_endpgm", Exit::End));
    }
}

#[test]
fn in_place_scalar_ops_read_their_destination() {
    let p = build_words(
        &[
            0xBE8D_1D94, // s_bitset1_b32 s13, 20
            0xB78E_0010, // s_addk_i32 s14, 0x10
            0xBE8F_0380, // s_mov_b32 s15, 0
            S_ENDPGM,
        ],
        false,
    );
    let [bitset, addk, mov, _] = &p.blocks[0].insts[..] else {
        panic!("{:?}", p.blocks[0].insts)
    };
    assert_eq!(bitset.read(Reg::S(13)), Some(input(&p, Reg::S(13))));
    assert_eq!(addk.read(Reg::S(14)), Some(input(&p, Reg::S(14))));
    assert_eq!(mov.read(Reg::S(15)), None);
}

#[test]
fn loops_carry_values_through_phis() {
    let p = build_words(
        &[
            0xBE80_0380, // s_mov_b32 s0, 0
            0x8000_8100, // 4: s_add_u32 s0, s0, 1
            0xBF07_8400, // s_cmp_lg_u32 s0, 4
            0xBF85_FFFD, // s_cbranch_scc1 -> 4
            S_ENDPGM,
        ],
        true,
    );
    assert!(p.inputs.is_empty(), "{:?}", p.inputs);
    let [b0, b1, b2] = &p.blocks[..] else {
        panic!()
    };
    assert_eq!(b1.preds, [0, 1]);
    assert_eq!(
        b1.exit,
        Exit::Branch {
            taken: 1,
            not_taken: 2
        }
    );
    let [phi] = &b1.phis[..] else {
        panic!("{:?}", b1.phis)
    };
    let add = &b1.insts[0];
    assert_eq!(phi.reg, Reg::S(0));
    assert_eq!(
        phi.args,
        [
            b0.insts[0].write(Reg::S(0)).unwrap(),
            add.write(Reg::S(0)).unwrap()
        ]
    );
    assert_eq!(add.read(Reg::S(0)), Some(phi.value));
    assert_eq!(b1.insts[1].read(Reg::S(0)), add.write(Reg::S(0)));
    assert_eq!(b2.insts[0].name(), "s_endpgm");
}

#[test]
fn drops_scheduling_and_follows_far_jumps() {
    let p = build_words(
        &[
            0xBF80_0000, // s_nop 0
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            20,          // s_add_u32 s8, s8, 20  -> 8 + 20 = 28
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ],
        false,
    );
    let names: Vec<_> = p.blocks[0].insts.iter().map(Inst::name).collect();
    assert_eq!(
        names,
        ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"]
    );
    assert_eq!(p.blocks[0].exit, Exit::Jump(1));
    assert_eq!(p.blocks[1].offset, 28);
    // s_addc_u32 reads the carry s_add_u32 left in SCC.
    let i = &p.blocks[0].insts;
    assert_eq!(i[2].read(Reg::Scc), i[1].write(Reg::Scc));
}

#[test]
fn reports_what_it_cannot_express() {
    let code: Vec<u8> = [0xBE80_2E01_u32, S_ENDPGM] // s_movrels_b32 s0, s1
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(
        build(&code, false, 256),
        Err(ShaderError::Unsupported {
            offset: 0,
            what: "s_movrels_b32"
        })
    );
}

#[test]
fn relative_vgpr_access_spans_up_to_the_vgpr_count() {
    let code: Vec<u8> = [
        0x7E04_8501_u32, // v_movreld_b32 v2, v1: v[2 + m0] = v1
        0x7E00_8704,     // v_movrels_b32 v0, v4: v0 = v[4 + m0]
        S_ENDPGM,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let p = build(&code, false, 6).unwrap();
    let [movreld, movrels, _] = &p.blocks[0].insts[..] else {
        panic!()
    };
    let vgprs = |regs: &[(Reg, Value)]| -> Vec<u8> {
        regs.iter()
            .filter_map(|r| match r.0 {
                Reg::V(v) => Some(v),
                _ => None,
            })
            .collect()
    };
    assert_eq!(vgprs(&movreld.writes), [2, 3, 4, 5]);
    // v1 is the source; v2-v5 are read for the lanes and indices not written.
    assert_eq!(vgprs(&movreld.reads), [1, 2, 3, 4, 5]);
    assert!(movreld.read(Reg::S(M0)).is_some());
    assert_eq!(vgprs(&movrels.writes), [0]);
    assert_eq!(vgprs(&movrels.reads), [4, 5, 0]);
    assert_eq!(movrels.read(Reg::V(4)), movreld.write(Reg::V(4)));
    assert!(build(&code, false, 4).is_err(), "v4 is past 4 VGPRs");
}

const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | simm16 as u16 as u32
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | simm16 as u16 as u32
}

#[test]
fn reverse_order_diamond_chain_eliminates_trivial_phis() {
    const LAYERS: usize = 4096;
    let mut reverse = vec![
        0xBE81_0381, // s_mov_b32 s1, 1
        0xBE82_0382, // s_mov_b32 s2, 2
        s_branch(((LAYERS - 1) * 4) as i16),
    ];
    for k in 0..LAYERS {
        reverse.extend([
            0xBF06_0201, // s_cmp_eq_u32 s1, s2
            s_cbranch_scc1(1),
            0xBF80_0000, // s_nop 0
            if k == 0 {
                s_branch((LAYERS * 4 - 4) as i16)
            } else {
                s_branch(-8)
            },
        ]);
    }
    reverse.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

    let mut forward = vec![
        0xBE81_0381, // s_mov_b32 s1, 1
        0xBE82_0382, // s_mov_b32 s2, 2
        s_branch(0),
    ];
    for _ in 0..LAYERS {
        forward.extend([
            0xBF06_0201, // s_cmp_eq_u32 s1, s2
            s_cbranch_scc1(1),
            0xBF80_0000, // s_nop 0
            s_branch(0),
        ]);
    }
    forward.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

    let rev = build_words(&reverse, false);
    let fwd = build_words(&forward, false);
    assert!(rev.inputs.is_empty(), "{:?}", rev.inputs);
    assert!(fwd.inputs.is_empty(), "{:?}", fwd.inputs);
    assert!(rev.blocks.iter().all(|b| b.phis.is_empty()));
    assert!(fwd.blocks.iter().all(|b| b.phis.is_empty()));
    assert_eq!(rev.blocks.len(), fwd.blocks.len());

    let rev_s1 = rev.blocks[0].insts[0].write(Reg::S(1)).unwrap();
    let rev_s2 = rev.blocks[0].insts[1].write(Reg::S(2)).unwrap();
    let rev_exit = rev.blocks.last().unwrap();
    assert_eq!(rev_exit.insts[0].name(), "s_add_u32");
    assert_eq!(rev_exit.insts[0].read(Reg::S(1)), Some(rev_s1));
    assert_eq!(rev_exit.insts[0].read(Reg::S(2)), Some(rev_s2));

    let fwd_s1 = fwd.blocks[0].insts[0].write(Reg::S(1)).unwrap();
    let fwd_s2 = fwd.blocks[0].insts[1].write(Reg::S(2)).unwrap();
    let fwd_exit = fwd.blocks.last().unwrap();
    assert_eq!(fwd_exit.insts[0].name(), "s_add_u32");
    assert_eq!(fwd_exit.insts[0].read(Reg::S(1)), Some(fwd_s1));
    assert_eq!(fwd_exit.insts[0].read(Reg::S(2)), Some(fwd_s2));
}

#[test]
fn remove_trivial_phis_compresses_reverse_chain_in_bounded_steps() {
    const CHAIN: usize = 4096;
    let mut template = build_words(&[0xBE80_0380, S_ENDPGM], false).blocks[0].insts[0].clone();
    template.writes.clear();
    let mut blocks = Vec::with_capacity(CHAIN);
    for k in 0..CHAIN {
        let v1 = Value(2 + 2 * k as u32);
        let v2 = Value(3 + 2 * k as u32);
        let (n1, n2) = if k + 1 < CHAIN {
            (Value(2 + 2 * (k + 1) as u32), Value(3 + 2 * (k + 1) as u32))
        } else {
            (Value(0), Value(1))
        };
        let mut inst = template.clone();
        inst.reads = vec![(Reg::S(1), v1), (Reg::S(2), v2)];
        blocks.push(Block {
            offset: k * 4,
            preds: vec![],
            phis: vec![
                Phi {
                    reg: Reg::S(1),
                    value: v1,
                    args: vec![n1, n1],
                },
                Phi {
                    reg: Reg::S(2),
                    value: v2,
                    args: vec![n2, n2],
                },
            ],
            insts: vec![inst],
            exit: Exit::End,
        });
    }
    let steps = remove_trivial_phis_steps(&mut blocks, 2 + 2 * CHAIN as u32);
    assert!(blocks.iter().all(|b| b.phis.is_empty()));
    assert!(
        blocks
            .iter()
            .all(|b| b.insts[0].reads == [(Reg::S(1), Value(0)), (Reg::S(2), Value(1))])
    );
    assert!(steps < 100_000, "steps = {steps}");
}

#[test]
fn non_trivial_phis_preserve_compressed_representatives() {
    const LAYERS: usize = 4;
    let mut code = vec![
        0xBE81_0381, // s_mov_b32 s1, 1
        0xBE82_0382, // s_mov_b32 s2, 2
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        s_cbranch_scc1((2 + (LAYERS - 1) * 4) as i16),
        0xBE81_0383, // s_mov_b32 s1, 3
        s_branch((LAYERS * 4) as i16),
    ];
    for k in 0..LAYERS {
        code.extend([
            0xBF06_0201, // s_cmp_eq_u32 s1, s2
            s_cbranch_scc1(1),
            0xBF80_0000, // s_nop 0
            if k == 0 {
                s_branch((LAYERS * 4 - 4) as i16)
            } else {
                s_branch(-8)
            },
        ]);
    }
    code.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

    let p = build_words(&code, false);
    let entry_s1 = p.blocks[0].insts[0].write(Reg::S(1)).unwrap();
    let entry_s2 = p.blocks[0].insts[1].write(Reg::S(2)).unwrap();
    let arm_s1 = p.blocks[1].insts[0].write(Reg::S(1)).unwrap();
    let merge = p.blocks.last().unwrap();
    for b in &p.blocks[..p.blocks.len() - 1] {
        assert!(b.phis.is_empty(), "{:?}", b.phis);
    }
    let [phi] = &merge.phis[..] else {
        panic!("{:?}", merge.phis)
    };
    assert_eq!(phi.reg, Reg::S(1));
    assert_eq!(phi.args, [arm_s1, entry_s1]);
    assert_eq!(merge.insts[0].read(Reg::S(1)), Some(phi.value));
    assert_eq!(merge.insts[0].read(Reg::S(2)), Some(entry_s2));

    let mut loop_code = vec![
        0xBE81_0381, // s_mov_b32 s1, 1
        0xBE82_0382, // s_mov_b32 s2, 2
        s_branch(((LAYERS - 1) * 4) as i16),
    ];
    for k in 0..LAYERS {
        loop_code.extend([
            0xBF06_0201, // s_cmp_eq_u32 s1, s2
            s_cbranch_scc1(1),
            0xBF80_0000, // s_nop 0
            if k == 0 {
                s_branch((LAYERS * 4 - 4) as i16)
            } else {
                s_branch(-8)
            },
        ]);
    }
    loop_code.extend([
        0x8001_0201, // s_add_u32 s1, s1, s2
        0xBF07_8401, // s_cmp_lg_u32 s1, 4
        s_cbranch_scc1(-3),
        0x8000_0201, // s_add_u32 s0, s1, s2
        S_ENDPGM,
    ]);

    let lp = build_words(&loop_code, false);
    let lp_s1 = lp.blocks[0].insts[0].write(Reg::S(1)).unwrap();
    let lp_s2 = lp.blocks[0].insts[1].write(Reg::S(2)).unwrap();
    let header = &lp.blocks[lp.blocks.len() - 2];
    let exit = lp.blocks.last().unwrap();
    for b in &lp.blocks[..lp.blocks.len() - 2] {
        assert!(b.phis.is_empty(), "{:?}", b.phis);
    }
    assert!(exit.phis.is_empty(), "{:?}", exit.phis);
    let [loop_phi] = &header.phis[..] else {
        panic!("{:?}", header.phis)
    };
    let next_s1 = header.insts[0].write(Reg::S(1)).unwrap();
    assert_eq!(loop_phi.reg, Reg::S(1));
    assert_eq!(loop_phi.args, [lp_s1, next_s1]);
    assert_eq!(header.insts[0].read(Reg::S(1)), Some(loop_phi.value));
    assert_eq!(header.insts[0].read(Reg::S(2)), Some(lp_s2));
    assert_eq!(exit.insts[0].read(Reg::S(1)), Some(next_s1));
    assert_eq!(exit.insts[0].read(Reg::S(2)), Some(lp_s2));
}

#[test]
fn bounded_jump_table_lowers_to_balanced_branch_tree_and_preserves_code_intervals() {
    // 8-case .rodata displacement jump table with `s_nop` before case 0.
    let mut words = vec![
        0xBF09_8800, // 0: s_cmp_ge_u32 s0, 8
        s_cbranch_scc1(11), // 1 -> default (word 13)
        0x8F04_8200, // 2: s_lshl_b32 s4, s0, 2
        0xBE86_1F00, // 3: s_getpc_b64 s[6:7] (pc4 = 16)
        0x8006_FF06,
        0,           // 4..5: s_add_u32 s6, s6, <table_rel>
        0x8207_8007, // 6: s_addc_u32 s7, s7, 0
        0xF400_0203,
        0x0800_0000, // 7..8: s_load_dword s8, s[6:7], s4
        0xBE8A_1F00, // 9: s_getpc_b64 s[10:11] (pc4 = 40)
        0x800A_080A, // 10: s_add_u32 s10, s10, s8
        0x820B_090B, // 11: s_addc_u32 s11, s11, s9 (placeholder: fix to 0!)
        0xBE80_200A, // 12: s_setpc_b64 s[10:11]
        0xBE85_03BF, // 13: default: s_mov_b32 s5, 63
        S_ENDPGM,    // 14
    ];
    words[11] = 0x820B_800B; // s_addc_u32 s11, s11, 0
    let pc4_base = 10 * 4;
    let mut case_offsets = Vec::new();
    for k in 0..8u32 {
        if k == 0 {
            words.push(0xBF80_0000); // s_nop 0 inside case 0!
        }
        case_offsets.push((words.len() * 4 - if k == 0 { 4 } else { 0 }) as i32 - pc4_base);
        words.push(0xBE85_0380 | (128 + k)); // s_mov_b32 s5, k
        words.push(S_ENDPGM);
    }
    let table_off = words.len() * 4;
    words[5] = (table_off - 16) as u32;
    for d in &case_offsets {
        words.push(*d as u32);
    }

    let p = build_words(&words, false);
    assert!(
        p.blocks
            .iter()
            .all(|b| b.insts.iter().all(|i| i.name() != "s_setpc_b64")),
        "s_setpc_b64 must be lowered out of IR"
    );
    // Switch root is block 1 (after guard block 0); verify max tree depth == 3 (`ceil(log2(8))`).
    fn max_tree_depth(blocks: &[Block], b: usize) -> usize {
        if blocks[b]
            .insts
            .last()
            .is_some_and(|i| i.name() == "s_cbranch_scc1")
            && blocks[b].insts.len() >= 2
            && blocks[b].insts[blocks[b].insts.len() - 2].name() == "s_cmp_lt_u32"
            && blocks[b].offset == 12 * 4
            && let Exit::Branch { taken, not_taken } = blocks[b].exit
        {
            return 1 + max_tree_depth(blocks, taken).max(max_tree_depth(blocks, not_taken));
        }
        0
    }
    let switch_root = p
        .blocks
        .iter()
        .position(|b| b.offset == 2 * 4)
        .expect("switch root");
    // Root block starts at offset 8, while synthetic children start at offset 48 (`12 * 4`).
    let Exit::Branch { taken, not_taken } = p.blocks[switch_root].exit else {
        panic!("expected branch at switch root");
    };
    let depth = 1 + max_tree_depth(&p.blocks, taken).max(max_tree_depth(&p.blocks, not_taken));
    assert_eq!(depth, 3);
    // `code_intervals` must cover all instructions (including `s_nop`) and exclude the .rodata table.
    assert_eq!(p.code_intervals, vec![(0, table_off)]);
    assert!(crate::cfg::plan(&p).is_ok());

    // Uniform subtree collapse: [A, A, B, B] produces a single branch `s0 < 2`.
    let mut collapsed = vec![
        0x8704_8300, // 0: s_and_b32 s4, s0, 3
        0x8F04_8204, // 1: s_lshl_b32 s4, s4, 2
        0xBE86_1F00, // 2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_FF06,
        0,           // 3..4: s_add_u32 s6, s6, <table_rel>
        0x8207_8007, // 5: s_addc_u32 s7, s7, 0
        0xF400_0203,
        0x0800_0000, // 6..7: s_load_dword s8, s[6:7], s4
        0xBE8A_1F00, // 8: s_getpc_b64 s[10:11] (pc4 = 36)
        0x800A_080A, // 9: s_add_u32 s10, s10, s8
        0x820B_800B, // 10: s_addc_u32 s11, s11, 0
        0xBE80_200A, // 11: s_setpc_b64 s[10:11]
        0xBE85_0381, // 12 (byte 48): A: s_mov_b32 s5, 1
        S_ENDPGM,    // 13
        0xBE85_0382, // 14 (byte 56): B: s_mov_b32 s5, 2
        S_ENDPGM,    // 15
    ];
    let ctable = collapsed.len() * 4;
    collapsed[4] = (ctable - 12) as u32;
    collapsed.extend([12u32, 12, 20, 20]); // relative to pc4 = 36 -> 48, 48, 56, 56
    let cp = build_words(&collapsed, false);
    assert_eq!(cp.blocks.len(), 3, "collapsed [A, A, B, B] needs only root + A + B");
}

#[test]
fn split_preserves_rpo_on_tie_conflict_and_entry_block_zero() {
    let dummy_inst = build_words(&[0xBE84_0380, S_ENDPGM], false).blocks[0].insts[0].clone();
    let make_blocks = |specs: Vec<(usize, Exit)>| {
        let mut blocks: Vec<Block> = specs
            .into_iter()
            .enumerate()
            .map(|(offset, (n_insts, exit))| Block {
                offset,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![dummy_inst.clone(); n_insts],
                exit,
            })
            .collect();
        link(&mut blocks);
        blocks
    };
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };

    // 1. Tie (1 block / 1 inst each): preserve RPO choice (clone entry 2).
    let mut tie = make_blocks(vec![
        (0, branch(1, 2)),
        (1, Exit::Jump(2)),
        (1, branch(1, 3)),
        (0, Exit::End),
    ]);
    split_irreducible(&mut tie).unwrap();
    assert_eq!(tie.len(), 5);
    assert_eq!(tie[0].exit, branch(1, 4));
    assert_eq!(tie[4].offset, 2);

    // 2. Conflict (fewer blocks vs fewer instructions): preserve RPO choice (clone [2, 3]).
    let mut conflict = make_blocks(vec![
        (0, branch(1, 2)),
        (3, Exit::Jump(2)),
        (1, Exit::Jump(3)),
        (1, branch(1, 4)),
        (0, Exit::End),
    ]);
    split_irreducible(&mut conflict).unwrap();
    assert_eq!(conflict.len(), 7);
    assert_eq!(conflict[0].exit, branch(1, 5));
    assert_eq!(conflict[5].offset, 2);
    assert_eq!(conflict[6].offset, 3);

    // 3. Equal block count, strictly fewer instructions: clone cheaper entry 1.
    let mut fewer_insts = make_blocks(vec![
        (0, branch(1, 2)),
        (1, Exit::Jump(2)),
        (2, branch(1, 3)),
        (0, Exit::End),
    ]);
    split_irreducible(&mut fewer_insts).unwrap();
    assert_eq!(fewer_insts.len(), 5);
    assert_eq!(fewer_insts[0].exit, branch(4, 2));
    assert_eq!(fewer_insts[4].offset, 1);

    // 4. `entries[0] == 0` guard: entry block 0 is never cloned even when strictly cheaper.
    //    Blocks 4..=7 add a reachable irreducible loop so `irreducible_edge` triggers
    //    `multi_entry_loop`, which finds `{0, 1, 2}` first (entered from unreachable block 3).
    let mut entry_zero = make_blocks(vec![
        (0, Exit::Jump(1)),
        (1, Exit::Jump(2)),
        (1, branch(0, 4)),
        (0, branch(0, 1)),
        (0, branch(5, 6)),
        (1, Exit::Jump(6)),
        (1, branch(5, 7)),
        (0, Exit::End),
    ]);
    split_irreducible(&mut entry_zero).unwrap();
    assert_eq!(entry_zero[3].exit, branch(0, 8));
    assert_eq!(entry_zero[8].offset, 1);
    assert_eq!(entry_zero[9].offset, 2);
    assert!(entry_zero[8..].iter().all(|b| b.offset != 0));

    // 5. Shared-header cyclic latch avoidance (gantry#201): cloning the smaller
    //    {latch(3), back(4)} cycle would exit the region (to 5) and re-enter
    //    entry 2 (shared with 0 -> 2). Prefer cloning the larger acyclic
    //    {2, 6, 7} path instead so the split yields a single-exit loop at 3.
    let mut mirror = make_blocks(vec![
        (0, branch(2, 1)), // 0
        (0, Exit::Jump(3)), // 1 -> entry 3
        (1, Exit::Jump(6)), // 2 (entry 2)
        (1, branch(4, 5)), // 3 (entry 3, exits region to 5)
        (1, branch(3, 2)), // 4 (forms cycle with 3, re-enters 2)
        (0, Exit::End),    // 5
        (1, Exit::Jump(7)), // 6
        (1, Exit::Jump(3)), // 7
    ]);
    split_irreducible(&mut mirror).unwrap();
    assert_eq!(mirror.len(), 11);
    assert_eq!(mirror[0].exit, branch(8, 1));
    assert_eq!(mirror[8].offset, 2);
    assert_eq!(mirror[9].offset, 6);
    assert_eq!(mirror[10].offset, 7);
}

#[test]
fn split_shared_loop_exits_clones_bounded_tail_and_skips_unclonable() {
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let make_blocks = |exits: &[Exit]| -> Vec<Block> {
        let mut blocks: Vec<Block> = exits
            .iter()
            .enumerate()
            .map(|(offset, &exit)| Block {
                offset,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit,
            })
            .collect();
        link(&mut blocks);
        blocks
    };

    // 1. Observed live G-buffer multi-exit loop shape (#157):
    //    0(b30) -> {2(b33), 1(b31)}; 1(b31) -> 7(b56);
    //    2(b33) -> {3(b34), 4(b37)}; 3 -> 5(b39); 4 -> 5(b39);
    //    5(b39) -> {6(b32), 8(b40)}; 6(b32) -> {7(b56), 2(b33)};
    //    7(b56) -> 9(b41); 8(b40) -> 9(b41); 9(b41) end.
    let mut gbuf = make_blocks(&[
        branch(2, 1),
        Exit::Jump(7),
        branch(3, 4),
        Exit::Jump(5),
        Exit::Jump(5),
        branch(6, 8),
        branch(7, 2),
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::End,
    ]);
    split_shared_loop_exits(&mut gbuf);
    assert_eq!(gbuf.len(), 11);
    assert_eq!(gbuf[1].exit, Exit::Jump(7), "outside edge stays on original");
    assert_eq!(
        gbuf[6].exit,
        branch(10, 2),
        "in-loop exit retargets to clone"
    );
    assert_eq!(gbuf[10].offset, 7);
    assert_eq!(gbuf[10].exit, Exit::Jump(9));
    assert_eq!(gbuf[7].preds, vec![1]);
    assert_eq!(gbuf[10].preds, vec![6]);
    assert_eq!(gbuf[9].preds, vec![7, 8, 10]);

    // 2. Bounded multi-block acyclic diamond tail `S(3) -> {4, 5} -> J(6)`.
    let mut diamond_tail = make_blocks(&[
        branch(1, 3), // 0: P -> {H(1), S(3)}
        branch(2, 3), // 1: H -> {body(2), S(3)}
        branch(1, 6), // 2: body -> {H(1), J(6)}
        branch(4, 5), // 3: S -> {4, 5}
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    split_shared_loop_exits(&mut diamond_tail);
    assert_eq!(diamond_tail.len(), 10, "3-block diamond tail cloned");
    assert_eq!(diamond_tail[0].exit, branch(1, 3));
    assert_eq!(diamond_tail[1].exit, branch(2, 7));
    assert_eq!(diamond_tail[3].preds, vec![0]);
    assert_eq!(diamond_tail[7].preds, vec![1]);
    assert_eq!(diamond_tail[7].offset, 3);
    let cloned_succs = diamond_tail[7].exit.successors();
    assert!(cloned_succs.iter().all(|&s| s >= 8));
    for s in cloned_succs {
        assert_eq!(diamond_tail[s].exit, Exit::Jump(6));
    }

    // 3. Unclonable: shared successor is `Exit::End` -> left untouched.
    let mut end_succ = make_blocks(&[
        branch(1, 3),
        branch(2, 3),
        branch(1, 4),
        Exit::End,
        Exit::End,
    ]);
    let end_before: Vec<Exit> = end_succ.iter().map(|b| b.exit).collect();
    split_shared_loop_exits(&mut end_succ);
    assert_eq!(
        end_succ.iter().map(|b| b.exit).collect::<Vec<_>>(),
        end_before
    );

    // 4. Unclonable: shared successor is itself a loop header -> left untouched.
    let mut loop_succ = make_blocks(&[
        branch(1, 3),
        branch(2, 3),
        branch(1, 4),
        branch(3, 4), // 3 has self back-edge
        Exit::End,
    ]);
    let loop_before: Vec<Exit> = loop_succ.iter().map(|b| b.exit).collect();
    split_shared_loop_exits(&mut loop_succ);
    assert_eq!(
        loop_succ.iter().map(|b| b.exit).collect::<Vec<_>>(),
        loop_before
    );

    // 5. Unclonable: tail exceeds `MAX_SHARED_EXIT_CLONE_BLOCKS` (17-block chain).
    let mut long_exits = vec![
        branch(1, 3),  // 0: P -> {H, S(3)}
        branch(2, 3),  // 1: H -> {body, S(3)}
        branch(1, 20), // 2: body -> {H, J(20)}
    ];
    for i in 3..20 {
        long_exits.push(Exit::Jump(i + 1));
    }
    long_exits.push(Exit::End); // 20: J
    let mut long_tail = make_blocks(&long_exits);
    let long_len = long_tail.len();
    split_shared_loop_exits(&mut long_tail);
    assert_eq!(long_tail.len(), long_len);

    // 6. Past-the-join arm exit (`P -> Z`, `H -> A -> Z -> J`): A is not shared -> untouched.
    let mut past_join = make_blocks(&[
        branch(1, 4), // 0: P -> {H(1), Z(4)}
        branch(2, 3), // 1: H -> {body(2), A(3)}
        branch(1, 5), // 2: body -> {H(1), J(5)}
        Exit::Jump(4),
        Exit::Jump(5),
        Exit::End,
    ]);
    let past_before: Vec<Exit> = past_join.iter().map(|b| b.exit).collect();
    split_shared_loop_exits(&mut past_join);
    assert_eq!(
        past_join.iter().map(|b| b.exit).collect::<Vec<_>>(),
        past_before
    );
}

#[test]
fn split_shared_selection_guards_clones_bounded_shape_and_fails_closed() {
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let make_blocks = |exits: &[Exit]| -> Vec<Block> {
        let mut blocks: Vec<Block> = exits
            .iter()
            .enumerate()
            .map(|(offset, &exit)| Block {
                offset,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit,
            })
            .collect();
        link(&mut blocks);
        blocks
    };
    let dummy_inst = || -> Inst {
        let words = [0xBE80_0380u32, S_ENDPGM]; // s_mov_b32 s0, 0
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let machine = crate::gfx10::decode(&code).expect("decode").remove(0);
        let fields = machine.fields(false);
        Inst {
            machine,
            fields,
            reads: Vec::new(),
            writes: Vec::new(),
        }
    };

    // 1. Issue #158 shape with bare `Exit::End` at `b40` (11):
    //    b0->{b5,b1}, b1->{b8,b2}, b2->b3, b3->{b40,b4}, b4->b8,
    //    b5->{b9,b6}, b6->{b8,b7}, b7->b3, b8->b9, b9->{b40,b39},
    //    b39->end, b40->end.
    //    `b3` and `b4` are cloned for `b7`; bare `b40` stays shared.
    let mut bare = make_blocks(&[
        branch(5, 1),  // 0: b0
        branch(8, 2),  // 1: b1
        Exit::Jump(3), // 2: b2
        branch(11, 4), // 3: b3 (shared guard)
        Exit::Jump(8), // 4: b4 (exclusive continuation)
        branch(9, 6),  // 5: b5
        branch(8, 7),  // 6: b6
        Exit::Jump(3), // 7: b7
        Exit::Jump(9), // 8: b8 (shared continuation)
        branch(11, 10), // 9: b9..b38
        Exit::End,     // 10: b39
        Exit::End,     // 11: b40 (bare End)
    ]);
    split_shared_selection_guards(&mut bare);
    assert_eq!(bare.len(), 14, "guard + continuation cloned, bare exit shared");
    assert_eq!(bare[2].exit, Exit::Jump(3));
    assert_eq!(bare[3].exit, branch(11, 4));
    assert_eq!(bare[4].exit, Exit::Jump(8));
    assert_eq!(bare[7].exit, Exit::Jump(12));
    assert_eq!(bare[12].offset, 3);
    assert_eq!(bare[12].exit, branch(11, 13));
    assert_eq!(bare[13].offset, 4);
    assert_eq!(bare[13].exit, Exit::Jump(8));
    assert_eq!(bare[3].preds, vec![2]);
    assert_eq!(bare[12].preds, vec![7]);
    assert_eq!(bare[11].preds, vec![3, 9, 12], "bare exit stays shared");
    assert_eq!(bare[8].preds, vec![1, 4, 6, 13]);

    // 2. Same topology with instruction-bearing `b40` (11):
    //    `b40` is cloned once per guard copy while original `b40` remains on `b9`.
    let mut non_bare = make_blocks(&[
        branch(5, 1),
        branch(8, 2),
        Exit::Jump(3),
        branch(11, 4),
        Exit::Jump(8),
        branch(9, 6),
        branch(8, 7),
        Exit::Jump(3),
        Exit::Jump(9),
        branch(11, 10),
        Exit::End,
        Exit::End,
    ]);
    non_bare[11].insts.push(dummy_inst());
    split_shared_selection_guards(&mut non_bare);
    assert_eq!(non_bare.len(), 16, "guard + cont + 2 private exit copies");
    assert_eq!(non_bare[3].exit, branch(12, 4));
    assert_eq!(non_bare[12].offset, 11);
    assert_eq!(non_bare[12].insts.len(), 1);
    assert_eq!(non_bare[12].preds, vec![3]);
    assert_eq!(non_bare[7].exit, Exit::Jump(13));
    assert_eq!(non_bare[13].offset, 3);
    assert_eq!(non_bare[13].exit, branch(14, 15));
    assert_eq!(non_bare[14].offset, 11);
    assert_eq!(non_bare[14].insts.len(), 1);
    assert_eq!(non_bare[14].preds, vec![13]);
    assert_eq!(non_bare[15].offset, 4);
    assert_eq!(non_bare[15].exit, Exit::Jump(8));
    assert_eq!(non_bare[11].preds, vec![9], "external pred stays on original");

    // 3. Reversed polarity (`taken = cont, not_taken = early_exit`) + direct
    //    continuation (empty `cont_chain`: `b3 -> {b8, b40}`).
    let mut direct = make_blocks(&[
        branch(4, 1),  // 0: b0
        branch(7, 2),  // 1: b1
        Exit::Jump(3), // 2: b2
        branch(7, 10), // 3: b3 -> {b8(7), b40(10)}
        branch(8, 5),  // 4: b5
        branch(7, 6),  // 5: b6
        Exit::Jump(3), // 6: b7
        Exit::Jump(8), // 7: b8
        branch(10, 9), // 8: b9
        Exit::End,     // 9: b39
        Exit::End,     // 10: b40
    ]);
    split_shared_selection_guards(&mut direct);
    assert_eq!(direct.len(), 12);
    assert_eq!(direct[6].exit, Exit::Jump(11));
    assert_eq!(direct[11].exit, branch(7, 10));

    // 4. Multi-block exclusive jump-only continuation chain (`b4 -> b4b -> b8`).
    let mut two_hop = make_blocks(&[
        branch(6, 1),   // 0: b0
        branch(9, 2),   // 1: b1
        Exit::Jump(3),  // 2: b2
        branch(12, 4),  // 3: b3
        Exit::Jump(5),  // 4: b4
        Exit::Jump(9),  // 5: b4b
        branch(10, 7),  // 6: b5
        branch(9, 8),   // 7: b6
        Exit::Jump(3),  // 8: b7
        Exit::Jump(10), // 9: b8
        branch(12, 11), // 10: b9
        Exit::End,      // 11: b39
        Exit::End,      // 12: b40
    ]);
    split_shared_selection_guards(&mut two_hop);
    assert_eq!(two_hop.len(), 16, "guard + 2-block continuation cloned");
    assert_eq!(two_hop[8].exit, Exit::Jump(13));
    assert_eq!(two_hop[13].exit, branch(12, 14));
    assert_eq!(two_hop[14].exit, Exit::Jump(15));
    assert_eq!(two_hop[15].exit, Exit::Jump(9));

    // 5a. Cap/fail-closed: continuation chain exceeds `MAX_SHARED_GUARD_CONT_BLOCKS` (17).
    let mut long_exits = vec![
        branch(5, 1),   // 0
        branch(24, 2),  // 1
        Exit::Jump(3),  // 2
        branch(27, 4),  // 3: guard
        Exit::Jump(8),  // 4: cont[0]
        branch(25, 6),  // 5
        branch(24, 7),  // 6
        Exit::Jump(3),  // 7
    ];
    for i in 8..24 {
        long_exits.push(Exit::Jump(i + 1)); // cont[1..=16] -> 24 (17 blocks total)
    }
    long_exits.push(Exit::Jump(25)); // 24: shared_cont
    long_exits.push(branch(27, 26)); // 25: b9
    long_exits.push(Exit::End); // 26: b39
    long_exits.push(Exit::End); // 27: b40
    let mut long_chain = make_blocks(&long_exits);
    let long_before = long_chain.len();
    split_shared_selection_guards(&mut long_chain);
    assert_eq!(long_chain.len(), long_before, "over-cap continuation untouched");

    // 5b. Cap/fail-closed: high fan-in exceeding `MAX_SHARED_GUARD_ADDED_BLOCKS` (64).
    //     Build a binary-like chain producing 35 independent arm predecessors of `g`,
    //     so cloning `g + cont` would need 34 * 2 = 68 > 64 blocks.
    let arms = 35usize;
    let g_idx = 2 * arms;
    let cont_idx = g_idx + 1;
    let shared_idx = g_idx + 2;
    let tail_idx = g_idx + 3;
    let end_a = g_idx + 4;
    let end_b = g_idx + 5;
    let mut fan_exits = Vec::new();
    for i in 0..arms {
        let leaf = arms + i;
        let next = if i + 1 < arms { i + 1 } else { shared_idx };
        fan_exits.push(branch(leaf, next));
    }
    for _ in 0..arms {
        fan_exits.push(Exit::Jump(g_idx));
    }
    fan_exits.push(branch(end_b, cont_idx)); // g_idx
    fan_exits.push(Exit::Jump(shared_idx)); // cont_idx
    fan_exits.push(Exit::Jump(tail_idx)); // shared_idx
    fan_exits.push(branch(end_b, end_a)); // tail_idx
    fan_exits.push(Exit::End); // end_a
    fan_exits.push(Exit::End); // end_b
    let mut fan_in = make_blocks(&fan_exits);
    let fan_before = fan_in.len();
    split_shared_selection_guards(&mut fan_in);
    assert_eq!(fan_in.len(), fan_before, "over-cap fan-in untouched");

    // 6a. Cyclic shape untouched: guard inside a loop.
    let mut cyclic = make_blocks(&[
        Exit::Jump(1),  // 0
        branch(5, 2),   // 1: loop header
        branch(8, 3),   // 2
        Exit::Jump(4),  // 3
        branch(11, 10), // 4: guard inside loop
        branch(8, 6),   // 5
        Exit::Jump(4),  // 6
        Exit::Jump(1),  // 7
        branch(1, 9),   // 8: loop latch -> header(1) or exit(9)
        branch(11, 12), // 9
        Exit::Jump(8),  // 10: cont -> latch
        Exit::End,      // 11: shared exit
        Exit::End,      // 12
    ]);
    let cyclic_before = cyclic.len();
    split_shared_selection_guards(&mut cyclic);
    assert_eq!(cyclic.len(), cyclic_before, "cyclic guard untouched");

    // 6b. Dominating predecessor (short-circuit `0 -> {1, 2}, 1 -> 2`): untouched.
    let mut dom_pred = make_blocks(&[
        branch(2, 1),  // 0 dominates 1 and 2
        Exit::Jump(2), // 1
        branch(6, 3),  // 2
        Exit::Jump(4), // 3
        branch(6, 5),  // 4
        Exit::End,     // 5
        Exit::End,     // 6
    ]);
    let dom_before = dom_pred.len();
    split_shared_selection_guards(&mut dom_pred);
    assert_eq!(dom_pred.len(), dom_before, "dominated guard untouched");

    // 6c. Unshared early exit (`b40` has only `g` as predecessor): untouched.
    let mut unshared_exit = make_blocks(&[
        branch(5, 1),
        branch(8, 2),
        Exit::Jump(3),
        branch(10, 4), // 3 -> {10 (unshared End), 4}
        Exit::Jump(8),
        branch(9, 6),
        branch(8, 7),
        Exit::Jump(3),
        Exit::Jump(9),
        Exit::End, // 9
        Exit::End, // 10: only pred is 3
    ]);
    let unshared_before = unshared_exit.len();
    split_shared_selection_guards(&mut unshared_exit);
    assert_eq!(
        unshared_exit.len(),
        unshared_before,
        "unshared early exit untouched"
    );
}

#[test]
fn jump_table_refuses_live_scc_non_dominated_and_invalid_targets() {
    let check_unsupported = |words: &[u32], expected: &'static str| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let err = match build(&code, false, 256) {
            Ok(program) => crate::cfg::plan(&program).unwrap_err(),
            Err(e) => e,
        };
        match err {
            ShaderError::Unsupported { what, .. } => assert_eq!(what, expected),
            other => panic!("expected Unsupported({expected:?}), got {other:?}"),
        }
    };
    let check_isa = |words: &[u32], reason_expected: &'static str| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        match build(&code, false, 256) {
            Err(ShaderError::Isa { reason, .. }) => assert_eq!(reason, reason_expected),
            other => panic!("expected Isa({reason_expected:?}), got {other:?}"),
        }
    };

    // 1. Live SCC across jump table -> "indirect branch".
    let live_scc = [
        0x8704_8100, // 0: s_and_b32 s4, s0, 1
        0x8F04_8304, // 1: s_lshl_b32 s4, s4, 3 (stride 8)
        0xBE86_1F00, // 2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_9406, // 3: s_add_u32 s6, s6, 20 -> 32 (word 8)
        0x8207_8007, // 4: s_addc_u32 s7, s7, 0
        0x8006_0406, // 5: s_add_u32 s6, s6, s4
        0x8207_8007, // 6: s_addc_u32 s7, s7, 0
        0xBE80_2006, // 7: s_setpc_b64 s[6:7]
        s_cbranch_scc1(1), // 8: case 0 reads SCC across the jump table!
        S_ENDPGM,    // 9
        S_ENDPGM,    // 10: case 1
        S_ENDPGM,    // 11
    ];
    check_unsupported(&live_scc, "indirect branch");

    // 2. Non-dominated guard (an unguarded branch jumps into jt, bypassing guard) -> "indirect branch".
    let non_dom = [
        0xBF06_8001, // 0: s_cmp_eq_u32 s1, 0
        s_cbranch_scc1(2), // 1 -> jt (word 4)
        0xBF09_8200, // 2: s_cmp_ge_u32 s0, 2
        s_cbranch_scc1(8), // 3 -> default (word 12)
        0x8F04_8300, // 4: jt: s_lshl_b32 s4, s0, 3
        0xBE86_1F00, // 5: s_getpc_b64 s[6:7] (pc4 = 24)
        0x8006_9C06, // 6: s_add_u32 s6, s6, 28 -> 52 (word 13)
        0x8207_8007, // 7: s_addc_u32 s7, s7, 0
        0x8006_0406, // 8: s_add_u32 s6, s6, s4
        0x8207_8007, // 9: s_addc_u32 s7, s7, 0
        0xBE80_2006, // 10: s_setpc_b64 s[6:7]
        S_ENDPGM,    // 11
        S_ENDPGM,    // 12: default
        S_ENDPGM,    // 13: case 0
        S_ENDPGM,    // 14
        S_ENDPGM,    // 15: case 1
    ];
    check_unsupported(&non_dom, "indirect branch");

    // 3. OOB .rodata jump table target -> Isa("far jump target outside the code").
    let oob_entry = [
        0x8704_8100, // 0: s_and_b32 s4, s0, 1
        0x8F04_8204, // 1: s_lshl_b32 s4, s4, 2
        0xBE86_1F00, // 2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_A006, // 3: s_add_u32 s6, s6, 32 -> byte 44 (word 11)
        0x8207_8007, // 4: s_addc_u32 s7, s7, 0
        0xF400_0203,
        0x0800_0000, // 5..6: s_load_dword s8, s[6:7], s4
        0xBE8A_1F00, // 7: s_getpc_b64 s[10:11] (pc4 = 32)
        0x800A_080A, // 8: s_add_u32 s10, s10, s8
        0x820B_800B, // 9: s_addc_u32 s11, s11, 0
        0xBE80_200A, // 10: s_setpc_b64 s[10:11]
        20,          // 11: table[0] -> 32 + 20 = 52 (word 13)
        0x1000,      // 12: table[1] -> OOB!
        S_ENDPGM,    // 13
    ];
    check_isa(&oob_entry, "far jump target outside the code");

    // 4. Mid-instruction table entry (lands inside a 2-dword s_load_dword or unaligned) -> Isa.
    let mid_inst_word = [
        0x8704_8100, // 0: s_and_b32 s4, s0, 1
        0x8F04_8204, // 1: s_lshl_b32 s4, s4, 2
        0xBE86_1F00, // 2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_A406, // 3: s_add_u32 s6, s6, 36 -> byte 48 (word 12)
        0x8207_8007, // 4: s_addc_u32 s7, s7, 0
        0xF400_0203,
        0x0800_0000, // 5..6: 2-word instruction at bytes 20..28
        0xBE8A_1F00, // 7: s_getpc_b64 s[10:11] (pc4 = 32)
        0x9109_9F08, // 8: s_ashr_i32 s9, s8, 31
        0x800A_080A, // 9: s_add_u32 s10, s10, s8
        0x820B_090B, // 10: s_addc_u32 s11, s11, s9
        0xBE80_200A, // 11: s_setpc_b64 s[10:11]
        24,          // 12: table[0] -> 32 + 24 = 56 (word 14)
        (-8i32) as u32, // 13: table[1] -> 32 - 8 = 24 (word 6, mid-instruction!)
        S_ENDPGM,    // 14
    ];
    check_isa(&mid_inst_word, "a branch lands inside an instruction");

    let mid_inst_unaligned = [
        0x8704_8100, // 0: s_and_b32 s4, s0, 1
        0x8F04_8204, // 1: s_lshl_b32 s4, s4, 2
        0xBE86_1F00, // 2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_A006, // 3: s_add_u32 s6, s6, 32 -> byte 44 (word 11)
        0x8207_8007, // 4: s_addc_u32 s7, s7, 0
        0xF400_0203,
        0x0800_0000, // 5..6: s_load_dword
        0xBE8A_1F00, // 7: s_getpc_b64 s[10:11] (pc4 = 32)
        0x800A_080A, // 8: s_add_u32 s10, s10, s8
        0x820B_800B, // 9: s_addc_u32 s11, s11, 0
        0xBE80_200A, // 10: s_setpc_b64 s[10:11]
        20,          // 11: table[0] -> 52
        22,          // 12: table[1] -> 54 (unaligned!)
        S_ENDPGM,    // 13
    ];
    check_isa(&mid_inst_unaligned, "a branch lands inside an instruction");
}

/// `v_mov_b32 v1, 0 ; v_mov_b32 v3, 0 ; L: <body> ; s_cbranch_vccnz L`.
fn loop_over(body: &[u32]) -> Vec<u32> {
    let mut words = vec![0x7E02_0280, 0x7E06_0280];
    words.extend(body);
    let back = u16::try_from(body.len() + 1).unwrap().wrapping_neg();
    words.extend([0xBF87_0000 | u32::from(back), S_ENDPGM]);
    words
}

/// `ds_write_b32 v3, v0` and `ds_read_b32 v2, v3`.
const LDS_WRITE_V0: [u32; 2] = [0xD834_0000, 0x0000_0003];
const LDS_READ_V2: [u32; 2] = [0xD8D8_0000, 0x0200_0003];
/// `v_cmp_eq_u32 vcc_lo, 0, v2`.
const V2_IS_ZERO: u32 = 0x7D84_0480;

fn refused_at(offset: usize) -> Result<Program, ShaderError> {
    Err(ShaderError::Unsupported {
        offset,
        what: "coherent load in a wait loop",
    })
}

#[test]
fn a_wait_through_a_store_or_an_lds_write_is_found() {
    let [w0, w1] = load(true, false);
    // load v0 ; ds_write v0 ; ds_read v2 ; compare v2.
    let body = [&[w0, w1][..], &LDS_WRITE_V0, &LDS_READ_V2, &[V2_IS_ZERO]].concat();
    let p = build_result(&loop_over(&body)).expect("accepted");
    let wait = coherent_wait_loads(&p).expect("wait");
    assert_eq!(wait.len(), 1);
    let &(b, i) = wait.iter().next().unwrap();
    assert_eq!(p.blocks[b].insts[i].machine.offset, 8);
    // load v0 ; buffer_store_dword v0 ; buffer_load_dword v2 ; compare v2.
    let body = [w0, w1, 0xE070_0000, 0x7D00_0000, 0xE030_0000, 0x7D00_0200, V2_IS_ZERO];
    let p = build_result(&loop_over(&body)).expect("accepted");
    let wait = coherent_wait_loads(&p).expect("wait");
    assert_eq!(wait.len(), 1);
    let &(b, i) = wait.iter().next().unwrap();
    assert_eq!(p.blocks[b].insts[i].machine.offset, 8);
}

#[test]
fn a_coherent_load_into_lds_in_a_loop_is_refused() {
    // buffer_load_dword lds glc ; ds_read v2 ; compare v2.
    let [w0, w1] = load(true, false);
    let body = [&[w0 | 1 << 16, w1][..], &LDS_READ_V2, &[V2_IS_ZERO]].concat();
    assert_eq!(build_result(&loop_over(&body)), refused_at(8));
}

#[test]
fn a_coherent_image_load_in_a_wait_loop_is_refused() {
    // image_load v0, v1, s[0:7] dmask:0x1 dim:2D unorm glc
    let img_load: [u32; 2] = [0xF000_3108, 0x0000_0001];
    assert_eq!(build_result(&spin(img_load, &ON_VCC)), refused_at(4));
    // Counted loop with no stores: image load does not decide the exit, accepted.
    let p = build_result(&[
        0xBE84_0380,
        img_load[0],
        img_load[1],
        0x8104_8104,
        0xBF07_8404,
        0xBF85_FFFB,
        S_ENDPGM,
    ])
    .expect("counted image loop");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());
}

#[test]
fn a_branch_on_the_loaded_value_that_guards_a_store_is_found() {
    // load v0 ; v_cmp_eq_u32 vcc_lo, 0, v0 ; s_cbranch_vccz over ds_write v1 ;
    // ds_read v2 ; compare v2.
    let [w0, w1] = load(true, false);
    let body = [
        &[w0, w1, 0x7D84_0080, 0xBF86_0002, 0xD834_0000, 0x0000_0103][..],
        &LDS_READ_V2,
        &[V2_IS_ZERO],
    ]
    .concat();
    let p = build_result(&loop_over(&body)).expect("accepted");
    let wait = coherent_wait_loads(&p).expect("wait");
    assert_eq!(wait.len(), 1);
    let &(b, i) = wait.iter().next().unwrap();
    assert_eq!(p.blocks[b].insts[i].machine.offset, 8);
}

#[test]
fn a_branch_on_the_loaded_value_that_guards_a_load_into_lds_is_found() {
    // As above, with a plain buffer_load_dword into LDS instead of ds_write.
    let [w0, w1] = load(true, false);
    let [plain, resource] = load(false, false);
    let body = [
        &[w0, w1, 0x7D84_0080, 0xBF86_0002, plain | 1 << 16, resource][..],
        &LDS_READ_V2,
        &[V2_IS_ZERO],
    ]
    .concat();
    let p = build_result(&loop_over(&body)).expect("accepted");
    let wait = coherent_wait_loads(&p).expect("wait");
    assert_eq!(wait.len(), 1);
    let &(b, i) = wait.iter().next().unwrap();
    assert_eq!(p.blocks[b].insts[i].machine.offset, 8);
}

#[test]
fn partial_writes_carry_wait_load_dependence() {
    let [w0, w1] = load(true, false);
    // 1. Overwrite under all-active EXEC does NOT depend on the load.
    let full_overwrite = [w0, w1, 0x7E00_0281, 0x7D84_0080];
    let p = build_result(&loop_over(&full_overwrite)).expect("full overwrite");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());

    // 2. Vector write under narrowed EXEC keeps disabled lanes.
    let exec_partial = [
        w0,
        w1,
        0xBEFE_0300, // s_mov_b32 exec_lo, s0 (narrowed)
        0x7E00_0281, // v_mov_b32 v0, 1 (preserves disabled lanes)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0x7D84_0080, // v_cmp_eq_u32 vcc_lo, 0, v0
    ];
    let p = build_result(&loop_over(&exec_partial)).expect("exec partial");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 3. SDWA with UNUSED_PRESERVE keeps untouched bytes; UNUSED_PAD does not.
    let sdwa_preserve = [
        w0,
        w1,
        0x7E00_02F9, // v_mov_b32_sdwa v0, v1
        (6 << 16) | (2 << 11) | 1, // dst_sel:BYTE_0 dst_unused:PRESERVE src0_sel:DWORD v1
        0x7D84_0080,
    ];
    let p = build_result(&loop_over(&sdwa_preserve)).expect("sdwa preserve");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    let sdwa_pad = [
        w0,
        w1,
        0x7E00_02F9,
        (6 << 16) | 1, // dst_sel:BYTE_0 dst_unused:PAD
        0x7D84_0080,
    ];
    let p = build_result(&loop_over(&sdwa_pad)).expect("sdwa pad");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());

    // 4. 16-bit load (`buffer_load_short_d16`) keeps the upper half of v0.
    let d16_load = [
        w0,
        w1,
        0xE000_0000 | (0x24 << 18), // buffer_load_short_d16 v0, off, s[0:3], null
        0x7D00_0000,
        0x7D84_0080,
    ];
    let p = build_result(&loop_over(&d16_load)).expect("d16 load");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 5. 16-bit VALU (`v_add_nc_u16`) keeps the upper half of v0.
    let val16 = [
        w0,
        w1,
        0xD703_0000,        // v_add_nc_u16 v0, 1, v1
        (257 << 9) | 129,
        0x7D84_0080,
    ];
    let p = build_result(&loop_over(&val16)).expect("16-bit valu");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 6. `v_writelane_b32` writes only one lane, keeping all others.
    let writelane = [
        w0,
        w1,
        0xD761_0000,        // v_writelane_b32 v0, s0, 0
        (128 << 9) | 0,
        0x7D84_0080,
    ];
    let p = build_result(&loop_over(&writelane)).expect("writelane");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 7. `s_bitset1_b32` preserves the other 31 bits of a scalar load.
    let smem_bitset = [
        0xBE85_0380, // s_mov_b32 s5, 0 (block 0 entry, not branch target)
        0xF421_0100, // L: s_buffer_load_dword s4, s[0:3], 0 glc
        0xFA00_0000,
        0xBE84_1D81, // s_bitset1_b32 s4, 1
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0xBF85_FFFB, // s_cbranch_scc1 -5 (back to L at word 1)
        S_ENDPGM,
    ];
    let p = build_result(&smem_bitset).expect("s_bitset");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);
}

#[test]
fn entry_exec_and_saveexec_restore_are_full_overwrites() {
    // image_load v0, v1, s[0:7] dmask:0x1 dim:2D unorm glc
    let img: [u32; 2] = [0xF000_3108, 0x0000_0001];

    // 1. Counted loop under unmodified entry EXEC overwriting v0 with v2, plus
    //    an unrelated `s_and_saveexec_b32` after the loop: must NOT be refused.
    let entry_exec_loop = [
        0x7E04_0280, // 0: v_mov_b32 v2, 0
        img[0],      // 1..=2 (L): image_load v0, v1, s[0:7] glc
        img[1],
        0x7E00_0302, // 3: v_mov_b32 v0, v2 (full overwrite under entry EXEC)
        0x7D84_0080, // 4: v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF87_FFFB, // 5: s_cbranch_vccnz -5 (back to L at word 1)
        0xBE80_3C6A, // 6: s_and_saveexec_b32 s0, vcc_lo
        0xBEFE_0300, // 7: s_mov_b32 exec_lo, s0
        S_ENDPGM,
    ];
    let p = build_result(&entry_exec_loop).expect("entry EXEC overwrite must not be refused");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());

    // 2. Loop after `s_and_saveexec_b32 s0, vcc_lo` + `s_mov_b32 exec_lo, s0`
    //    restores full entry EXEC: full overwrite, must NOT be refused.
    let restored_exec_loop = [
        0xBE80_3C6A, // 0: s_and_saveexec_b32 s0, vcc_lo
        0xBEFE_0300, // 1: s_mov_b32 exec_lo, s0
        img[0],      // 2..=3 (L): image_load v0, v1, s[0:7] glc
        img[1],
        0x7E00_0302, // 4: v_mov_b32 v0, v2 (full overwrite under restored EXEC)
        0x7D84_0080, // 5: v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF87_FFFB, // 6: s_cbranch_vccnz -5 (back to L at word 2)
        S_ENDPGM,
    ];
    let p = build_result(&restored_exec_loop).expect("restored EXEC overwrite must not be refused");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());

    // 3. Inside narrowed `s_and_saveexec_b32` (before restore), `v_mov_b32`
    //    keeps disabled lanes, so the coherent image load IS refused.
    let narrowed_exec_loop = [
        0xBE80_3C6A, // 0: s_and_saveexec_b32 s0, vcc_lo (narrowed)
        img[0],      // 1..=2 (L): image_load v0, v1, s[0:7] glc
        img[1],
        0x7E00_0302, // 3: v_mov_b32 v0, v2 (partial under narrowed EXEC)
        0x7D84_0080, // 4: v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF87_FFFB, // 5: s_cbranch_vccnz -5 (back to L at word 1)
        0xBEFE_0300, // 6: s_mov_b32 exec_lo, s0
        S_ENDPGM,
    ];
    assert_eq!(build_result(&narrowed_exec_loop), refused_at(4));

    // 4. Wave64 saveexec + restore preserves full 64-bit entry EXEC.
    let wave64_restored = [
        0xBE80_246A, // 0: s_and_saveexec_b64 s[0:1], vcc
        0xBEFE_0400, // 1: s_mov_b64 exec, s[0:1]
        img[0],      // 2..=3 (L): image_load v0, v1, s[0:7] glc
        img[1],
        0x7E00_0302, // 4: v_mov_b32 v0, v2
        0x7D84_0080, // 5: v_cmp_eq_u32 vcc, 0, v0
        0xBF87_FFFB, // 6: s_cbranch_vccnz -5 (back to L at word 2)
        S_ENDPGM,
    ];
    let bytes: Vec<u8> = wave64_restored.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p64 = build(&bytes, true, 256).expect("wave64 restored EXEC must not be refused");
    assert!(coherent_wait_loads(&p64).expect("wait").is_empty());

    // 5. Standard if/else/merge (`s_and_saveexec_b32` / `s_xor_b32` / `s_or_b32`)
    //    never widens EXEC, so restored EXEC still counts as a full overwrite.
    let if_else_merge = [
        0xBE80_3C6A, // 0: s_and_saveexec_b32 s0, vcc_lo
        0x897E_007E, // 1: s_xor_b32 exec_lo, exec_lo, s0
        0x887E_007E, // 2: s_or_b32 exec_lo, exec_lo, s0
        img[0],      // 3..=4 (L): image_load v0, v1, s[0:7] glc
        img[1],
        0x7E00_0302, // 5: v_mov_b32 v0, v2
        0x7D84_0080, // 6: v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF87_FFFB, // 7: s_cbranch_vccnz -5 (back to L at word 3)
        S_ENDPGM,
    ];
    let p_merge = build_result(&if_else_merge).expect("if/else/merge restored EXEC");
    assert!(coherent_wait_loads(&p_merge).expect("wait").is_empty());
}

#[test]
fn wave64_cross_half_exec_copy_keeps_old_lanes() {
    let [w0, w1] = load(true, false);
    let img: [u32; 2] = [0xF000_3108, 0x0000_0001];
    let build64 = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build(&bytes, true, 256)
    };

    // 1. `s_mov_b32 exec_lo, exec_hi` copies high half into low half: must NOT
    //    treat `exec_lo` as covering all low lanes.
    let lo_from_hi = [
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        w0,          // 1..=2 (L): buffer_load_dword v0, ... glc
        w1,
        0xBEFE_037F, // 3: s_mov_b32 exec_lo, exec_hi
        0x7E00_0281, // 4: v_mov_b32 v0, 1 (partial on low lanes)
        0xBEFE_04C1, // 5: s_mov_b64 exec, -1
        0x7D8A_0081, // 6: v_cmp_ne_u32 vcc, 1, v0
        0xBF87_FFF9, // 7: s_cbranch_vccnz -7 (back to L at word 1)
        S_ENDPGM,
    ];
    let p = build64(&lo_from_hi).expect("wave64 lo_from_hi");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 2. Via saved pair: `s_mov_b64 s[4:5], exec; s_mov_b32 exec_lo, s5`.
    let via_saved = [
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        w0,          // 1..=2 (L)
        w1,
        0xBE84_047E, // 3: s_mov_b64 s[4:5], exec
        0xBEFE_0305, // 4: s_mov_b32 exec_lo, s5
        0x7E00_0281, // 5: v_mov_b32 v0, 1
        0xBEFE_04C1, // 6: s_mov_b64 exec, -1
        0x7D8A_0081, // 7: v_cmp_ne_u32 vcc, 1, v0
        0xBF87_FFF8, // 8: s_cbranch_vccnz -8 (back to L at word 1)
        S_ENDPGM,
    ];
    let p = build64(&via_saved).expect("wave64 via_saved");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 3. `s_and_b32 exec_lo, exec_lo, exec_hi` narrows `exec_lo`.
    let and_halves = [
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        w0,          // 1..=2 (L)
        w1,
        0x877E_7F7E, // 3: s_and_b32 exec_lo, exec_lo, exec_hi
        0x7E00_0281, // 4: v_mov_b32 v0, 1
        0xBEFE_04C1, // 5: s_mov_b64 exec, -1
        0x7D8A_0081, // 6: v_cmp_ne_u32 vcc, 1, v0
        0xBF87_FFF9, // 7: s_cbranch_vccnz -7 (back to L at word 1)
        S_ENDPGM,
    ];
    let p = build64(&and_halves).expect("wave64 and_halves");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 4. Symmetric: `s_mov_b32 exec_hi, exec_lo` keeps old high lanes.
    let hi_from_lo = [
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        w0,          // 1..=2 (L)
        w1,
        0xBEFF_037E, // 3: s_mov_b32 exec_hi, exec_lo
        0x7E00_0281, // 4: v_mov_b32 v0, 1
        0xBEFE_04C1, // 5: s_mov_b64 exec, -1
        0x7D8A_0081, // 6: v_cmp_ne_u32 vcc, 1, v0
        0xBF87_FFF9, // 7: s_cbranch_vccnz -7 (back to L at word 1)
        S_ENDPGM,
    ];
    let p = build64(&hi_from_lo).expect("wave64 hi_from_lo");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // 5. Same cross-half copy with a coherent `image_load` is refused.
    let img_lo_from_hi = [
        0x7E02_0280,
        img[0],
        img[1],
        0xBEFE_037F,
        0x7E00_0281,
        0xBEFE_04C1,
        0x7D8A_0081,
        0xBF87_FFF9,
        S_ENDPGM,
    ];
    assert_eq!(build64(&img_lo_from_hi), refused_at(4));
}

#[test]
fn widened_exec_prevents_entry_exec_full_overwrite() {
    let [w0, w1] = load(true, false);
    let img: [u32; 2] = [0xF000_3108, 0x0000_0001];

    // Fragment WQM pattern: save entry EXEC, widen with `s_wqm_b32`, restore
    // entry EXEC before `v_mov_b32 v0, 1` (helper lanes keep the loaded flag),
    // then widen again and test `v0`.
    let wqm_buf = [
        0xBE84_037E, // 0: s_mov_b32 s4, exec_lo
        0xBEFE_097E, // 1: s_wqm_b32 exec_lo, exec_lo
        w0,          // 2..=3 (L): buffer_load_dword v0, ... glc
        w1,
        0xBEFE_0304, // 4: s_mov_b32 exec_lo, s4 (entry EXEC; helper lanes off)
        0x7E00_0281, // 5: v_mov_b32 v0, 1 (helper lanes keep loaded flag)
        0xBEFE_097E, // 6: s_wqm_b32 exec_lo, exec_lo
        0x7D8A_0081, // 7: v_cmp_ne_u32 vcc_lo, 1, v0
        0xBF87_FFF9, // 8: s_cbranch_vccnz -7 (back to L at word 2)
        S_ENDPGM,
    ];
    let p = build_result(&wqm_buf).expect("wqm buffer wait loop");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    let wqm_img = [
        0xBE84_037E,
        0xBEFE_097E,
        img[0],
        img[1],
        0xBEFE_0304,
        0x7E00_0281,
        0xBEFE_097E,
        0x7D8A_0081,
        0xBF87_FFF9,
        S_ENDPGM,
    ];
    assert_eq!(build_result(&wqm_img), refused_at(8));
}

#[test]
fn d16_image_load_with_dmask_zero_keeps_upper_half() {
    let [w0, w1] = load(true, false);
    // `image_load v0, v1, s[0:7] dmask:0x0 dim:2D unorm d16`: decodes as 1
    // component (one 16-bit half), keeping the upper 16 bits of v0.
    let img_dmask0_d16: [u32; 2] = [0xF000_1008, 0x8000_0001];
    let body = [w0, w1, img_dmask0_d16[0], img_dmask0_d16[1], 0x7D84_0080];
    let p = build_result(&loop_over(&body)).expect("d16 dmask 0");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);
}

#[test]
fn v_interp_p2_f32_carries_wait_load_dependence() {
    let [w0, w1] = load(true, false);
    // v_interp_p2_f32 v0, v1, attr0.x accumulates old v0.
    let interp_p2 = [w0, w1, 0xC801_0001, 0x7D84_0080];
    let p = build_result(&loop_over(&interp_p2)).expect("v_interp_p2_f32");
    assert_eq!(coherent_wait_loads(&p).expect("wait").len(), 1);

    // v_interp_p1_f32 v0, v1, attr0.x overwrites v0 without reading old v0.
    let interp_p1 = [w0, w1, 0xC800_0001, 0x7D84_0080];
    let p = build_result(&loop_over(&interp_p1)).expect("v_interp_p1_f32");
    assert!(coherent_wait_loads(&p).expect("wait").is_empty());
}

#[test]
fn d16_loads_with_tfe_or_lwe_pick_payload_vgpr() {
    let load_into = |vdata: u32| [0xE030_4000u32, 0x7D00_0000 | (vdata << 8)];
    let cmp_zero = |vsrc1: u32| 0x7D84_0080u32 | (vsrc1 << 9);

    // `buffer_load_format_d16_xyz v[0:2], off, s[0:3], null tfe` writes:
    //   v0 (full x,y), v1 (half z, keeps upper 16 bits), v2 (full tfe status).
    let d16_xyz_tfe: [u32; 2] = [0xE208_0000, 0x7D80_0000];
    let [l1_0, l1_1] = load_into(1);
    let p_payload = build_result(&loop_over(&[l1_0, l1_1, d16_xyz_tfe[0], d16_xyz_tfe[1], cmp_zero(1)]))
        .expect("d16_xyz tfe payload");
    assert_eq!(
        coherent_wait_loads(&p_payload).expect("wait").len(),
        1,
        "v1 keeps its upper half even when tfe appends v2"
    );

    let [l2_0, l2_1] = load_into(2);
    let p_status = build_result(&loop_over(&[l2_0, l2_1, d16_xyz_tfe[0], d16_xyz_tfe[1], cmp_zero(2)]))
        .expect("d16_xyz tfe status");
    assert!(
        coherent_wait_loads(&p_status).expect("wait").is_empty(),
        "tfe status VGPR v2 is a full 32-bit overwrite"
    );

    // `image_load v[0:1], v4, s[0:7] dmask:0x1 dim:2D unorm d16 lwe` writes:
    //   v0 (half r, keeps upper 16 bits), v1 (full lwe status).
    let img_d16_lwe: [u32; 2] = [0xF002_1108, 0x8000_0004];
    let [l0_0, l0_1] = load_into(0);
    let p_img_payload =
        build_result(&loop_over(&[l0_0, l0_1, img_d16_lwe[0], img_d16_lwe[1], cmp_zero(0)]))
            .expect("image d16 lwe payload");
    assert_eq!(
        coherent_wait_loads(&p_img_payload).expect("wait").len(),
        1,
        "v0 keeps its upper half even when lwe appends v1"
    );

    let p_img_status =
        build_result(&loop_over(&[l1_0, l1_1, img_d16_lwe[0], img_d16_lwe[1], cmp_zero(1)]))
            .expect("image d16 lwe status");
    assert!(
        coherent_wait_loads(&p_img_status).expect("wait").is_empty(),
        "lwe status VGPR v1 is a full 32-bit overwrite"
    );
}

#[test]
fn a_loop_that_stores_something_else_still_translates() {
    // s_mov_b32 s4, 0 ; L: load v0 glc ; buffer_store_dword v1 ;
    // s_add_i32 s4, s4, 1 ; s_cmp_lg_u32 s4, 4 ; s_cbranch_scc1 L ;
    // buffer_store_dword v0, after the loop.
    let [w0, w1] = load(true, true);
    build_result(&[
        0x7E02_0280,
        0xBE84_0380,
        w0,
        w1,
        0xE070_0000,
        0x7D00_0100,
        0x8104_8104,
        0xBF07_8404,
        0xBF85_FFF9,
        0xE070_0000,
        0x7D00_0000,
        S_ENDPGM,
    ])
    .expect("the loaded value reaches no store in the loop and no exit");
}

#[test]
fn rotated_header_lowers_via_selector_without_cloning_and_falls_back() {
    let br_inst = build_words(&[0xBF86_0001, S_ENDPGM, S_ENDPGM], false).blocks[0]
        .insts
        .pop()
        .expect("s_cbranch_vccz");
    let nop_inst = Inst {
        machine: crate::gfx10::Instruction::new(
            0,
            crate::gfx10::Encoding::Sopp,
            0x000,
            vec![0xBF80_0000],
        ),
        fields: crate::gfx10::Fields::Sopp { imm: 0 },
        reads: Vec::new(),
        writes: Vec::new(),
    };
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let make_block = |offset, insts, exit| Block {
        offset,
        preds: Vec::new(),
        phis: Vec::new(),
        insts,
        exit,
    };

    // Positive: 2-entry rotated header with explicit s_nop bridge on T -> A.
    // 0 -> {1(A), 2(B)}; 1 -> 3(join); 2 -> 3(join); 3 -> {4(T), 6(exit)};
    // 4(T) -> {2(B), 5(bridge)}; 5(bridge, s_nop) -> 1(A); 6 -> End.
    let mut rotated = vec![
        make_block(0, vec![br_inst.clone()], branch(1, 2)),
        make_block(1, vec![], Exit::Jump(3)),
        make_block(2, vec![], Exit::Jump(3)),
        make_block(3, vec![br_inst.clone()], branch(4, 6)),
        make_block(4, vec![br_inst.clone()], branch(2, 5)),
        make_block(5, vec![nop_inst], Exit::Jump(1)),
        make_block(6, vec![], Exit::End),
    ];
    link(&mut rotated);
    split_irreducible(&mut rotated).unwrap();
    let uses_parked = |blocks: &[Block]| {
        blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                i.reads
                    .iter()
                    .chain(&i.writes)
                    .any(|&(r, _)| matches!(r, Reg::S(c) if c >= PARKED))
            })
        })
    };
    assert!(uses_parked(&rotated), "expected synthetic selector register");
    assert_eq!(rotated[1].preds, rotated[2].preds);
    let h = rotated[1].preds[0];
    let order = reverse_postorder(&rotated);
    let mut index = vec![usize::MAX; rotated.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    assert!(
        irreducible_edge(&rotated, &order, &index).is_none(),
        "graph must be reducible after lowering"
    );
    let idom = idoms(&rotated, &order, &index);
    let dominates = |ancestor: usize, mut node: usize| {
        while node != ancestor && node != 0 {
            node = idom[node];
        }
        node == ancestor
    };
    for target in [1, 2, 3, 4] {
        assert!(dominates(h, target), "H must dominate block {target}");
    }

    // Negative 1: an internal back-edge bypasses T directly into A -> must fall back.
    let mut bypass = vec![
        make_block(0, vec![br_inst.clone()], branch(1, 2)),
        make_block(1, vec![], Exit::Jump(3)),
        make_block(2, vec![], Exit::Jump(3)),
        make_block(3, vec![br_inst.clone()], branch(4, 5)),
        make_block(4, vec![br_inst.clone()], branch(2, 1)),
        make_block(5, vec![br_inst.clone()], branch(1, 6)),
        make_block(6, vec![], Exit::End),
    ];
    link(&mut bypass);
    split_irreducible(&mut bypass).unwrap();
    assert!(
        !uses_parked(&bypass),
        "bypassing internal edge must fall back to node cloning"
    );

    // Negative 2: T exits the region instead of targeting {A, B} -> must fall back.
    let mut t_exits = vec![
        make_block(0, vec![br_inst.clone()], branch(1, 2)),
        make_block(1, vec![], Exit::Jump(3)),
        make_block(2, vec![], Exit::Jump(3)),
        make_block(3, vec![br_inst.clone()], branch(4, 1)),
        make_block(4, vec![br_inst.clone()], branch(2, 5)),
        make_block(5, vec![], Exit::End),
    ];
    link(&mut t_exits);
    split_irreducible(&mut t_exits).unwrap();
    assert!(
        !uses_parked(&t_exits),
        "trampoline exiting region must fall back to node cloning"
    );
}
