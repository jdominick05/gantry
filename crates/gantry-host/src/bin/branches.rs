//! S4: a selection with a join phi, then a loop with an SCC branch, plus
//! non-dominated acyclic short-circuit and shared-tail selections (#226).
//!
//! The first console program is
//! ```text
//!   if (s0 == 0) s4 = 9 else s4 = 5 ;             // OpSelectionMerge + phi
//!   s5 = 0 ; 28: v2 = 1 ; s5 += 1 ;
//!   scc = (s5 != s4) ; if (scc) goto 28 ;         // OpLoopMerge + phi
//!   store s5 at s[2:3] ; store v2 at s[2:3]+4
//!   if (s0 == 1) goto end ; v0 = 7 ; goto end      // terminal join
//! ```
//! so with s0 = 1 the loop runs five times and the dwords are [5, 1].
//!
//! The second console program runs two consecutive non-dominated selection
//! DAGs (a short-circuit `&&` and a shared-tail diamond) across all four
//! `(s0, s1)` pairs, checking phis at every non-dominated merge.
//!
//! The third console program is a loop whose header chooses between two body
//! blocks (a diamond), around an inner loop whose header is an if-then
//! (#336): each header is both a loop header and a selection header, so the
//! emitter splits it, and the latch's phi names the half that holds the
//! conditional. The outer loop runs three times and adds 1 or 2 to `s5`
//! (`s0 == 0` or not); the inner loop runs twice per outer iteration and adds
//! 1 to `s6` when `s1 != 0`, so the four `(s0, s1)` pairs store `[3, 0]`,
//! `[3, 6]`, `[6, 0]` and `[6, 6]`.
//!
//! The fourth console program is a loop whose block after the loop is also
//! reached by skipping the loop (#342): `if (s0 != 0) goto M; do { s5 += 2;
//! s4 += 1; if (s1 == 0) break; } while (s4 != 3); M: s5 += 50`. The loop has
//! two exits to `M` (the break test and the latch condition) plus the skip
//! edge, so `M`'s `s5` phi takes three values and the loop's exits go through
//! a synthetic merge block in front of `M`. The three dispatches store
//! `[50, 0]` (skipped), `[52, 0]` (break on the first pass) and `[56, 0]`
//! (three passes). The same program is `several_loop_exits_into_a_shared_block_execute`
//! in `spirv/tests/cfg.rs`.
//!
//! The fifth console program is a loop with two outside successors
//! (#349): `do { if (s1 == 0) goto B; s5 += 2; s4 += 1; } while (s4 != 3);
//! M: s5 += 50; store s5; B: s5 += 50 -> M`. Every exit branches to one
//! synthetic merge whose selector dispatch reaches `B` or `M`; the two
//! dispatches store `[100, 0]` (break arm: `B`'s 50 then `M`'s 50) and
//! `[56, 0]` (three passes then `M`'s 50). The same program is
//! `two_outside_successors_dispatch_and_execute` in `spirv/tests/cfg.rs`.
//!
//! The sixth console program is a selection ladder inside a synthetic
//! loop (#354): `if (s0 != 0) goto M; do { s5 += 1; if (s1 == 0) goto L;
//! if (s4 == 1) s5 += 10; L: s4 += 1; } while (s4 != 3); M: store s5`. The
//! block after the loop is also the skip target, so the loop's merge is
//! synthetic, and the inner selection's arms reconverge at the latch,
//! which the block before it also reaches. The four dispatches store
//! `[3, 0]`, `[13, 0]`, `[0, 0]` and `[0, 0]`. The same program is
//! `a_ladder_inside_a_synthetic_loop_to_the_latch_executes` in
//! `spirv/tests/cfg.rs`.
//! The seventh console program is that multi-exit loop in front of a
//! selection whose merge is also reached from before the loop (#355):
//! `if (s0 == 0) goto M; do { if (s1 == 0) goto arm; s5 += 2; s4 += 1; }
//! while (s4 != 3); B4: if (s4 == 3) goto B6; M: s5 += 50; store s5;
//! arm: s5 += 7 -> B4; B6: s5 += 30 -> M`. The loop dispatches to its
//! arm or to `B4`, whose selection merges at `M` through a synthetic
//! merge in front of it; the dispatches store `[50, 0]` (the direct
//! edge), `[57, 0]` (the break arm) and `[86, 0]` (three passes through
//! `B6`). The same program is
//! `a_selection_merge_in_front_of_a_shared_merge_after_a_multi_exit_loop_executes`
//! in `spirv/tests/cfg.rs`.
//!
//! The eighth console program is a selection whose arm is a synthetic
//! loop exiting straight to the selection's shared merge (#368 B1):
//! `if (s0 == 0) goto M; if (s1 == 0) goto LH; s5 += 30 -> M;
//! LH: do { s5 += 2; s4 += 1; } while (s4 != 3); M: s5 += 50; store s5`.
//! The loop merge chains into the synthetic selection merge in front
//! of `M`; the dispatches store `[50, 0]` (the direct edge), `[56, 0]`
//! (the loop arm) and `[80, 0]` (the other arm). The same program is
//! `a_selection_whose_arm_loop_exits_to_the_merge_executes` in
//! `spirv/tests/cfg.rs`.
//!
//! The ninth console program is a selection whose arm contains a
//! synthetic loop exiting to a block inside the arm (#368 B2):
//! `if (s0 == 0) goto M; if (s1 != 0) { s5 += 30 -> M } else
//! { if (s0 != 1) goto A; do { s5 += 2; s4 += 1; } while (s4 != 3);
//! A: s5 += 10 -> M }; M: s5 += 50; store s5`. The loop is synthetic
//! because `A` is also reached by skipping it; `A` takes the arm edge
//! to `M`. The dispatches store `[50, 0]`, `[66, 0]` (three passes),
//! `[60, 0]` (skipped loop) and `[80, 0]` (the other arm). The same
//! program is `a_selection_whose_arm_loop_exits_inside_the_arm_executes`
//! in `spirv/tests/cfg.rs`.
//!
//! The tenth console program is two nested selections behind a
//! multi-exit loop sharing one merge also reached from the entry
//! (#375): `if (s0 == 0) goto M; do { if (s1 == 0) goto arm;
//! s5 += 2; s4 += 1; } while (s4 != 3); Pre: if (s4 == 3) goto Mid;
//! s5 += 3 -> M; M: s5 += 50; store s5; arm: s5 += 7 -> Pre;
//! Mid: if (s0 == 1) goto T1; s5 += 20 -> M; T1: s5 += 10 -> M`.
//! Neither selection dominates `M` and no ladder structures either,
//! so each gets a synthetic merge chained in front of the other's:
//! `Mid`'s in front of `Pre`'s. The dispatches store `[50, 0]` (the
//! direct edge), `[60, 0]` (the break arm through `B`), `[66, 0]`
//! (three passes through `T1`) and `[76, 0]` (three passes through
//! `T2`). The same program is
//! `nested_selections_sharing_an_arm_exit_chain_merges_and_execute`
//! in `spirv/tests/cfg.rs`.
//!
//! The eleventh console program is a selection whose arms never
//! reconverge at a real block (#369): `if (s0 == 0) goto B5;
//! if (s1 == 0) goto Own; do { s5 += 2; s4 += 1; } while (s4 != 3);
//! Shared: s5 += 50; store s5; Own: s5 += 30; store s5; B5: s5 += 7
//! -> Shared`. The loop is synthetic (its exit is the shared end),
//! so no ladder structures the header; the shared end branches to a
//! returning synthetic merge in front of the virtual exit, and the
//! own end (in block 1's arm) keeps its own return. The dispatches
//! store `[57, 0]` (the `B5` arm), `[30, 0]` (block 1 to Own) and
//! `[56, 0]` (three passes to Shared). The same program is
//! `a_selection_whose_merge_is_the_virtual_exit_executes` in
//! `spirv/tests/cfg.rs`.
//!
//! The twelfth console program is an outer ladder stepping through a
//! loop whose body holds a synthetic selection merge in front of an
//! inner ladder entry (#370): `if (s0 == 0) goto E; s5 = 3;
//! if (s0 == 1) goto E; do { if (s1 == 0) { if (s4 == 1) s5 += 10; }
//! s5 += 1; if (s1 != 2) { s5 += 20; if (s4 != 0) s5 += 40; }
//! s4 += 1; } while (s4 != 3); s5 += 15; E: s5 += 50; store s5`.
//! The dispatches store `[50, 0]`, `[53, 0]`, `[71, 0]`, `[211, 0]`
//! and `[221, 0]`. The same program is
//! `a_selection_merge_in_a_ladder_loop_before_an_inner_ladder_executes`
//! in `spirv/tests/cfg.rs`.
//!
//! The thirteenth console program tests #389 Part 1: a nested multi-exit
//! synthetic loop inside `LadderStep::Loop(0)` defining `s8` in its
//! non-header body, used after the ladder and in `E`'s phi (`[5, 0]`,
//! `[8, 0]`, `[41, 0]`, `[69, 0]`), matching
//! `a_nested_multi_exit_loop_inside_a_ladder_loop_step_with_carried_value_executes`.
//!
//! The fourteenth console program tests #389 Part 2a: a multi-exit loop
//! defining `s8` in its non-header body, read at the dispatch join `J`
//! and in `PostJ` across iteration counts 1..=3 and both exits
//! (`[72, 0]`, `[42, 0]`, `[44, 0]`, `[46, 0]`), matching
//! `a_loop_body_value_used_at_join_and_post_join_across_iterations_executes`.
//!
//! The fifteenth console program tests #389 Part 2b: a multi-target
//! ladder inside a multi-exit loop targeting both `S0` and `S1` plus
//! `Continue(lp)` with ladder-step-defined `merge.carried` (`[60, 0]`,
//! `[31, 0]`, `[21, 0]`, `[24, 0]`), matching
//! `a_multi_target_ladder_with_continue_and_carried_value_executes`.
//!
//! The sixteenth console program tests #389 Part 2c: two sibling
//! multi-exit loops sharing join `J` with phis in `J` receiving distinct
//! values from all four arms (`[60, 0]`, `[74, 0]`, `[80, 0]`,
//! `[96, 0]`), matching
//! `two_sibling_multi_exit_loops_sharing_a_join_with_phis_execute`.
//!
//! Programs 17-20 test #435 (S1-S4 shared-merge ladders): S1
//! non-dominated short-circuit behind a multi-exit loop (`[114, 0]`,
//! `[65, 0]`, `[85, 0]`, `[65, 0]`, `[85, 0]`), S2 single-exit synthetic
//! loop inside `if (a && b) { loop } else { S }` (`[60, 0]`, `[60, 0]`,
//! `[56, 0]`), S3 split loop header ladder (`[32, 0]`, `[32, 0]`,
//! `[52, 0]`), and S4 early-return continuing-join frontier before a
//! synthetic loop (`[66, 0]`, `[66, 0]`, `[60, 0]`, `[30, 0]`).
//!
//! Program 21 tests SW-C1 (#485): forward commuted `s_getpc_b64` /
//! `s_add_u32` / `s_addc_u32` / `s_setpc_b64` jump over poison data followed
//! by a backward `s_sub_u32` / `s_subb_u32` / `s_setpc_b64` jump back to the
//! join (`[53, 0]`, `[61, 0]`).
//!
//! Programs 22 and 23 test SW-C3 (#493): a 4-case `.rodata` displacement
//! jump table guarded by `s_cmp_ge_u32` (with fallthrough, backward target,
//! default arm, and merge: `[130, 11]`, `[120, 11]`, `[140, 11]`, `[170, 11]`,
//! `[199, 11]`, `[199, 8]`) and a 4-case fixed-stride inline jump sled masked
//! by `s_and_b32` (`[16, 5]`, `[27, 5]`, `[38, 5]`, `[49, 5]`, `[16, 5]`,
//! `[49, 5]`).
//!
//! Program 24 tests CFG-1 (#500): a multi-latch natural loop combining a direct
//! early continue (`L_early`) with a tail-duplicated continue ladder (`S ->
//! {L_a, L_b}`, both branching back to the header), verifying `[34, 4]`,
//! `[64, 4]`, `[29, 4]`, `[49, 4]`.
//!
//! Programs 25 and 26 test S5 (#501): a multi-exit synthetic loop inside a
//! shared-arm DAG (`[60, 0]`, `[60, 0]`, `[50, 0]`, `[72, 0]`, `[54, 0]`) and
//! an internal-join S5 DAG with a non-header `carried` value read in `J`
//! (`[60, 0]`, `[60, 0]`, `[101, 0]`, `[76, 0]`).
//!
//! Programs 27 and 28 test CFG-3 (#502): (27) a deferred split loop header
//! with an arm breaking out of an unconditional-latch loop (`[20, 2]`,
//! `[26, 2]`, `[30, 3]`, `[36, 3]`), and (28) two separated short-circuit
//! early-return ladders across a synthetic loop sharing one bare `s_endpgm`
//! block (`[43, 2]`, `[53, 2]`, `[0, 0]`, `[73, 2]`, `[83, 2]`).
//!
//! `cargo run --release --bin branches -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, Buffer, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const EXPECTED: [u32; 2] = [5, 1];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context)?;
    context.finish()
}

fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    let mem = unsafe {
        context
            .instance
            .get_physical_device_memory_properties(context.pd)
    };
    let allocator = Allocator::new(
        context.device.clone(),
        mem,
        context.limits.buffer_image_granularity as u64,
    );
    let mut frames = Frames::new(device, context.family, 2)?;

    let zeros =
        allocator.create_buffer(8, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        8,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(8, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;
    unsafe { zeros.allocation.write(&[0u8; 8]) }
        .ok_or_else(|| anyhow!("zero buffer is not mapped"))?;

    let words = [
        0xBE84_0387u32, // s_mov_b32 s4, 7 (dead on both paths)
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> 20
        0xBE84_0385,    // s_mov_b32 s4, 5
        0xBF82_0001,    // s_branch -> 24
        0xBE84_0389,    // 20: s_mov_b32 s4, 9
        0xBE85_0380,    // 24: s_mov_b32 s5, 0
        0x7E04_0281,    // 28: v_mov_b32 v2, 1
        0x8005_8105,    // 32: s_add_u32 s5, s5, 1
        0xBF07_0405,    // 36: s_cmp_lg_u32 s5, s4
        0xBF85_FFFC,    // 40: s_cbranch_scc1 -> 28
        0x7E00_0205,    // 44: v_mov_b32 v0, s5
        0x7E02_0280,    // 48: v_mov_b32 v1, 0
        0xDC70_8000,    // 52: global_store_dword v1, v0, s[2:3]
        0x0002_0001,
        0x7E02_0284, // 60: v_mov_b32 v1, 4
        0xDC70_8000, // 64: global_store_dword v1, v2, s[2:3]
        0x0002_0201,
        0xBF06_8100, // 72: s_cmp_eq_u32 s0, 1
        0xBF85_0002, // 76: s_cbranch_scc1 -> 88
        0x7E00_0287, // 80: v_mov_b32 v0, 7
        0xBF82_0000, // 84: s_branch -> 88
        0xBF81_0000, // 88: s_endpgm (the join of the final if/then)
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 256)?;
    let io = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 4, [1, 1, 1])?;

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        16,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let (got, value) = dispatch(
        context,
        &mut frames,
        &pipeline,
        [&zeros, &target, &readback],
        [1, 0], // s0: take the s4 = 5 arm
    )?;
    if got != EXPECTED {
        return Err(anyhow!("branches produced {got:?}, expected {EXPECTED:?}"));
    }

    let non_dominated_words: [u32; 34] = [
        0xBE84_038A, //  0: B0: s_mov_b32 s4, 10
        0xBF06_8000, //  1: s_cmp_eq_u32 s0, 0
        0xBF84_0004, //  2: s_cbranch_scc0 -> Y (7)
        0xBE84_0394, //  3: B1: s_mov_b32 s4, 20
        0xBF06_8001, //  4: s_cmp_eq_u32 s1, 0
        0xBF84_0001, //  5: s_cbranch_scc0 -> Y (7)
        0xBF82_0002, //  6: s_branch -> X (9)
        0x8005_8104, //  7: Y: s_add_u32 s5, s4, 1
        0xBF82_0001, //  8: s_branch -> M (10)
        0xBE85_03BC, //  9: X: s_mov_b32 s5, 60
        0x8006_8705, // 10: M: s_add_u32 s6, s5, 7
        0xBF06_8000, // 11: s_cmp_eq_u32 s0, 0
        0xBF84_0005, // 12: s_cbranch_scc0 -> B (18)
        0xBE88_038A, // 13: A: s_mov_b32 s8, 10
        0xBF06_8001, // 14: s_cmp_eq_u32 s1, 0
        0xBF85_0007, // 15: s_cbranch_scc1 -> T (23)
        0xBE87_03B2, // 16: s_mov_b32 s7, 50
        0xBF82_0007, // 17: s_branch -> Z (25)
        0xBE88_0394, // 18: B: s_mov_b32 s8, 20
        0xBF06_8101, // 19: s_cmp_eq_u32 s1, 1
        0xBF85_0002, // 20: s_cbranch_scc1 -> T (23)
        0xBE87_03BC, // 21: s_mov_b32 s7, 60
        0xBF82_0002, // 22: s_branch -> Z (25)
        0x8007_8308, // 23: T: s_add_u32 s7, s8, 3
        0xBF82_0000, // 24: s_branch -> Z (25)
        0x7E00_0206, // 25: Z: v_mov_b32 v0, s6
        0x7E02_0280, // 26: v_mov_b32 v1, 0
        0xDC70_8000, // 27: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 28
        0x7E00_0207, // 29: v_mov_b32 v0, s7
        0x7E02_0284, // 30: v_mov_b32 v1, 4
        0xDC70_8000, // 31: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 32
        0xBF81_0000, // 33: s_endpgm
    ];
    let nd_code: Vec<u8> = non_dominated_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let nd_program = gfx10_spv::ir::build(&nd_code, false, 256)?;
    let nd_spirv = gfx10_spv::spirv::emit_compute(&nd_program, &io, 4, [1, 1, 1])?;
    let nd_pipeline = ComputePipeline::new(
        context,
        None,
        &nd_spirv.words,
        16,
        context.limits.max_push_constants_size,
        nd_spirv.required_subgroup_size,
        nd_spirv.lds_array_bytes,
        false,
    )?;

    let mut nd_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [67u32, 13u32]),
        (0, 1, [28, 50]),
        (1, 0, [18, 60]),
        (1, 1, [18, 23]),
    ] {
        let (nd_got, _) = dispatch(
            context,
            &mut frames,
            &nd_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if nd_got != expected {
            return Err(anyhow!(
                "non-dominated branches ({s0}, {s1}) produced {nd_got:?}, expected {expected:?}"
            ));
        }
        nd_results.push(nd_got);
    }

    let header_words: [u32; 27] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE86_0380, //  1: s_mov_b32 s6, 0
        0xBE87_0380, //  2: s_mov_b32 s7, 0
        0xBF06_8000, //  3: O: s_cmp_eq_u32 s0, 0 (outer header: a diamond)
        0xBF85_0002, //  4: s_cbranch_scc1 -> OB (7)
        0x8005_8205, //  5: OA: s_add_u32 s5, s5, 2
        0xBF82_0001, //  6: s_branch -> P (8)
        0x8005_8105, //  7: OB: s_add_u32 s5, s5, 1
        0xBE84_0380, //  8: P: s_mov_b32 s4, 0
        0xBF06_8001, //  9: I: s_cmp_eq_u32 s1, 0 (inner header: an if-then)
        0xBF85_0001, // 10: s_cbranch_scc1 -> Q (12)
        0x8006_8106, // 11: Ia: s_add_u32 s6, s6, 1
        0x8004_8104, // 12: Q: s_add_u32 s4, s4, 1
        0xBF07_8204, // 13: s_cmp_lg_u32 s4, 2
        0xBF85_FFFA, // 14: s_cbranch_scc1 -> I (9)
        0x8007_8107, // 15: R: s_add_u32 s7, s7, 1
        0xBF07_8307, // 16: s_cmp_lg_u32 s7, 3
        0xBF85_FFF1, // 17: s_cbranch_scc1 -> O (3)
        0x7E00_0205, // 18: v_mov_b32 v0, s5
        0x7E02_0280, // 19: v_mov_b32 v1, 0
        0xDC70_8000, // 20: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 21
        0x7E00_0206, // 22: v_mov_b32 v0, s6
        0x7E02_0284, // 23: v_mov_b32 v1, 4
        0xDC70_8000, // 24: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 25
        0xBF81_0000, // 26: s_endpgm
    ];
    let header_code: Vec<u8> = header_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let header_program = gfx10_spv::ir::build(&header_code, false, 256)?;
    let header_spirv = gfx10_spv::spirv::emit_compute(&header_program, &io, 4, [1, 1, 1])?;
    let header_pipeline = ComputePipeline::new(
        context,
        None,
        &header_spirv.words,
        16,
        context.limits.max_push_constants_size,
        header_spirv.required_subgroup_size,
        header_spirv.lds_array_bytes,
        false,
    )?;
    let mut header_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [3u32, 0u32]),
        (0, 1, [3, 6]),
        (1, 0, [6, 0]),
        (1, 1, [6, 6]),
    ] {
        let (header_got, _) = dispatch(
            context,
            &mut frames,
            &header_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if header_got != expected {
            return Err(anyhow!(
                "loop-header selections ({s0}, {s1}) produced {header_got:?}, expected {expected:?}"
            ));
        }
        header_results.push(header_got);
    }

    let exit_words: [u32; 16] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF84_0006, //  3: s_cbranch_scc0 -> M (10)
        0x8005_8205, //  4: H: s_add_u32 s5, s5, 2
        0x8004_8104, //  5: s_add_u32 s4, s4, 1
        0xBF06_8001, //  6: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  7: s_cbranch_scc1 -> M (10)
        0xBF07_8304, //  8: L: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> H (4)
        0x8005_B205, // 10: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 11: v_mov_b32 v0, s5
        0x7E02_0280, // 12: v_mov_b32 v1, 0
        0xDC70_8000, // 13: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 14
        0xBF81_0000, // 15: s_endpgm
    ];
    let exit_code: Vec<u8> = exit_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let exit_program = gfx10_spv::ir::build(&exit_code, false, 256)?;
    let exit_spirv = gfx10_spv::spirv::emit_compute(&exit_program, &io, 4, [1, 1, 1])?;
    let exit_pipeline = ComputePipeline::new(
        context,
        None,
        &exit_spirv.words,
        16,
        context.limits.max_push_constants_size,
        exit_spirv.required_subgroup_size,
        exit_spirv.lds_array_bytes,
        false,
    )?;
    let mut exit_results = Vec::new();
    for (s0, s1, expected) in [
        (1u32, 0u32, [50u32, 0u32]),
        (0, 0, [52, 0]),
        (0, 1, [56, 0]),
    ] {
        let (exit_got, _) = dispatch(
            context,
            &mut frames,
            &exit_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if exit_got != expected {
            return Err(anyhow!(
                "shared loop exits ({s0}, {s1}) produced {exit_got:?}, expected {expected:?}"
            ));
        }
        exit_results.push(exit_got);
    }

    let two_words: [u32; 16] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8001, //  2: H: s_cmp_eq_u32 s1, 0
        0xBF85_000A, //  3: s_cbranch_scc1 -> B (14)
        0x8005_8205, //  4: L: s_add_u32 s5, s5, 2
        0x8004_8104, //  5: s_add_u32 s4, s4, 1
        0xBF07_8304, //  6: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, //  7: s_cbranch_scc1 -> H (2)
        0x8005_B205, //  8: M: s_add_u32 s5, s5, 50
        0x7E00_0205, //  9: v_mov_b32 v0, s5
        0x7E02_0280, // 10: v_mov_b32 v1, 0
        0xDC70_8000, // 11: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 12
        0xBF81_0000, // 13: s_endpgm
        0x8005_B205, // 14: B: s_add_u32 s5, s5, 50
        0xBF82_FFF8, // 15: s_branch -> M (8)
    ];
    let two_code: Vec<u8> = two_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let two_program = gfx10_spv::ir::build(&two_code, false, 256)?;
    let two_spirv = gfx10_spv::spirv::emit_compute(&two_program, &io, 4, [1, 1, 1])?;
    let two_pipeline = ComputePipeline::new(
        context,
        None,
        &two_spirv.words,
        16,
        context.limits.max_push_constants_size,
        two_spirv.required_subgroup_size,
        two_spirv.lds_array_bytes,
        false,
    )?;
    let mut two_results = Vec::new();
    for (s0, s1, expected) in [(0u32, 0u32, [100u32, 0u32]), (0, 1, [56, 0])] {
        let (two_got, _) = dispatch(
            context,
            &mut frames,
            &two_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if two_got != expected {
            return Err(anyhow!(
                "two-successor loop exits ({s0}, {s1}) produced {two_got:?}, expected {expected:?}"
            ));
        }
        two_results.push(two_got);
    }

    let sel_words: [u32; 22] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: s_cmp_eq_u32 s0, 0
        0xBF85_0008, //  3: s_cbranch_scc1 -> M (12)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_000C, //  5: s_cbranch_scc1 -> arm (18)
        0x8005_8205, //  6: s_add_u32 s5, s5, 2
        0x8004_8104, //  7: s_add_u32 s4, s4, 1
        0xBF07_8304, //  8: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> H (4)
        0xBF06_8304, // 10: B4: s_cmp_eq_u32 s4, 3
        0xBF85_0008, // 11: s_cbranch_scc1 -> B6 (20)
        0x8005_B205, // 12: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 13: v_mov_b32 v0, s5
        0x7E02_0280, // 14: v_mov_b32 v1, 0
        0xDC70_8000, // 15: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 16
        0xBF81_0000, // 17: s_endpgm
        0x8005_8705, // 18: arm: s_add_u32 s5, s5, 7
        0xBF82_FFF6, // 19: s_branch -> B4 (10)
        0x8005_9E05, // 20: B6: s_add_u32 s5, s5, 30
        0xBF82_FFF6, // 21: s_branch -> M (12)
    ];
    let sel_code: Vec<u8> = sel_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let sel_program = gfx10_spv::ir::build(&sel_code, false, 256)?;
    let sel_spirv = gfx10_spv::spirv::emit_compute(&sel_program, &io, 4, [1, 1, 1])?;
    let sel_pipeline = ComputePipeline::new(
        context,
        None,
        &sel_spirv.words,
        16,
        context.limits.max_push_constants_size,
        sel_spirv.required_subgroup_size,
        sel_spirv.lds_array_bytes,
        false,
    )?;
    let mut sel_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [50u32, 0u32]),
        (0, 1, [50, 0]),
        (1, 0, [57, 0]),
        (1, 1, [86, 0]),
    ] {
        let (sel_got, _) = dispatch(
            context,
            &mut frames,
            &sel_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if sel_got != expected {
            return Err(anyhow!(
                "synthetic selection merges ({s0}, {s1}) produced {sel_got:?}, expected {expected:?}"
            ));
        }
        sel_results.push(sel_got);
    }

    let ladder_words: [u32; 21] = [
        0xBE85_0380, // 0: s_mov_b32 s5, 0
        0xBE84_0380, // 1: s_mov_b32 s4, 0
        0xBF06_8000, // 2: s_cmp_eq_u32 s0, 0
        0xBF84_000C, // 3: s_cbranch_scc0 -> 16 (M)
        0x8005_8105, // 4: H: s_add_u32 s5, s5, 1
        0xBF82_0000, // 5: s_branch -> 6 (B2)
        0xBF06_8001, // 6: s_cmp_eq_u32 s1, 0
        0xBF85_0005, // 7: s_cbranch_scc1 -> 13 (L)
        0xBF06_8104, // 8: s_cmp_eq_u32 s4, 1
        0xBF85_0001, // 9: s_cbranch_scc1 -> 11 (B4)
        0xBF82_0002, // 10: s_branch -> 13 (L)
        0x8005_8A05, // 11: B4: s_add_u32 s5, s5, 10
        0xBF82_0000, // 12: s_branch -> 13 (L)
        0x8004_8104, // 13: L: s_add_u32 s4, s4, 1
        0xBF07_8304, // 14: s_cmp_lg_u32 s4, 3
        0xBF85_FFF4, // 15: s_cbranch_scc1 -> 4 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0xBF81_0000, // 20: s_endpgm
    ];
    let ladder_code: Vec<u8> = ladder_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ladder_program = gfx10_spv::ir::build(&ladder_code, false, 256)?;
    let ladder_spirv = gfx10_spv::spirv::emit_compute(&ladder_program, &io, 4, [1, 1, 1])?;
    let ladder_pipeline = ComputePipeline::new(
        context,
        None,
        &ladder_spirv.words,
        16,
        context.limits.max_push_constants_size,
        ladder_spirv.required_subgroup_size,
        ladder_spirv.lds_array_bytes,
        false,
    )?;
    let mut ladder_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [3u32, 0u32]),
        (0, 1, [13, 0]),
        (1, 0, [0, 0]),
        (1, 1, [0, 0]),
    ] {
        let (ladder_got, _) = dispatch(
            context,
            &mut frames,
            &ladder_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if ladder_got != expected {
            return Err(anyhow!(
                "synthetic-loop ladder ({s0}, {s1}) produced {ladder_got:?}, expected {expected:?}"
            ));
        }
        ladder_results.push(ladder_got);
    }

    let nested_words: [u32; 18] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0008, //  3: s_cbranch_scc1 -> M (12)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  5: s_cbranch_scc1 -> LH (8)
        0x8005_9E05, //  6: B: s_add_u32 s5, s5, 30
        0xBF82_0004, //  7: s_branch -> M (12)
        0x8005_8205, //  8: LH: s_add_u32 s5, s5, 2
        0x8004_8104, //  9: s_add_u32 s4, s4, 1
        0xBF07_8304, // 10: s_cmp_lg_u32 s4, 3
        0xBF85_FFFC, // 11: s_cbranch_scc1 -> LH (8)
        0x8005_B205, // 12: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 13: v_mov_b32 v0, s5
        0x7E02_0280, // 14: v_mov_b32 v1, 0
        0xDC70_8000, // 15: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 16
        0xBF81_0000, // 17: s_endpgm
    ];
    let nested_code: Vec<u8> = nested_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let nested_program = gfx10_spv::ir::build(&nested_code, false, 256)?;
    let nested_spirv = gfx10_spv::spirv::emit_compute(&nested_program, &io, 4, [1, 1, 1])?;
    let nested_pipeline = ComputePipeline::new(
        context,
        None,
        &nested_spirv.words,
        16,
        context.limits.max_push_constants_size,
        nested_spirv.required_subgroup_size,
        nested_spirv.lds_array_bytes,
        false,
    )?;
    let mut nested_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [50u32, 0u32]),
        (0, 1, [50, 0]),
        (1, 0, [56, 0]),
        (2, 0, [56, 0]),
        (1, 1, [80, 0]),
    ] {
        let (nested_got, _) = dispatch(
            context,
            &mut frames,
            &nested_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if nested_got != expected {
            return Err(anyhow!(
                "selection arm loop to merge ({s0}, {s1}) produced {nested_got:?}, expected {expected:?}"
            ));
        }
        nested_results.push(nested_got);
    }

    let arm_loop_words: [u32; 22] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_000C, //  3: s_cbranch_scc1 -> M (16)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  5: s_cbranch_scc1 -> Pre (8)
        0x8005_9E05, //  6: B: s_add_u32 s5, s5, 30
        0xBF82_0008, //  7: s_branch -> M (16)
        0xBF06_8100, //  8: Pre: s_cmp_eq_u32 s0, 1
        0xBF84_0004, //  9: s_cbranch_scc0 -> A (14)
        0x8005_8205, // 10: LH: s_add_u32 s5, s5, 2
        0x8004_8104, // 11: s_add_u32 s4, s4, 1
        0xBF07_8304, // 12: s_cmp_lg_u32 s4, 3
        0xBF85_FFFC, // 13: s_cbranch_scc1 -> LH (10)
        0x8005_8A05, // 14: A: s_add_u32 s5, s5, 10
        0xBF82_0000, // 15: s_branch -> M (16)
        0x8005_B205, // 16: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 17: v_mov_b32 v0, s5
        0x7E02_0280, // 18: v_mov_b32 v1, 0
        0xDC70_8000, // 19: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 20
        0xBF81_0000, // 21: s_endpgm
    ];
    let arm_loop_code: Vec<u8> = arm_loop_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let arm_loop_program = gfx10_spv::ir::build(&arm_loop_code, false, 256)?;
    let arm_loop_spirv = gfx10_spv::spirv::emit_compute(&arm_loop_program, &io, 4, [1, 1, 1])?;
    let arm_loop_pipeline = ComputePipeline::new(
        context,
        None,
        &arm_loop_spirv.words,
        16,
        context.limits.max_push_constants_size,
        arm_loop_spirv.required_subgroup_size,
        arm_loop_spirv.lds_array_bytes,
        false,
    )?;
    let mut arm_loop_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [50u32, 0u32]),
        (0, 1, [50, 0]),
        (1, 0, [66, 0]),
        (2, 0, [60, 0]),
        (1, 1, [80, 0]),
        (2, 1, [80, 0]),
    ] {
        let (arm_loop_got, _) = dispatch(
            context,
            &mut frames,
            &arm_loop_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if arm_loop_got != expected {
            return Err(anyhow!(
                "selection arm loop inside arm ({s0}, {s1}) produced {arm_loop_got:?}, expected {expected:?}"
            ));
        }
        arm_loop_results.push(arm_loop_got);
    }

    let chained_words: [u32; 28] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_000A, //  3: s_cbranch_scc1 -> M (14)
        0xBF06_8001, //  4: LH: s_cmp_eq_u32 s1, 0
        0xBF85_000E, //  5: s_cbranch_scc1 -> arm (20)
        0x8005_8205, //  6: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  7: s_add_u32 s4, s4, 1
        0xBF07_8304, //  8: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> LH (4)
        0xBF06_8304, // 10: Pre: s_cmp_eq_u32 s4, 3
        0xBF85_000A, // 11: s_cbranch_scc1 -> Mid (22)
        0x8005_8305, // 12: B: s_add_u32 s5, s5, 3
        0xBF82_0000, // 13: s_branch -> M (14)
        0x8005_B205, // 14: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 15: v_mov_b32 v0, s5
        0x7E02_0280, // 16: v_mov_b32 v1, 0
        0xDC70_8000, // 17: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 18
        0xBF81_0000, // 19: s_endpgm
        0x8005_8705, // 20: arm: s_add_u32 s5, s5, 7
        0xBF82_FFF4, // 21: s_branch -> Pre (10)
        0xBF06_8100, // 22: Mid: s_cmp_eq_u32 s0, 1
        0xBF85_0002, // 23: s_cbranch_scc1 -> T1 (26)
        0x8005_9405, // 24: T2: s_add_u32 s5, s5, 20
        0xBF82_FFF4, // 25: s_branch -> M (14)
        0x8005_8A05, // 26: T1: s_add_u32 s5, s5, 10
        0xBF82_FFF2, // 27: s_branch -> M (14)
    ];
    let chained_code: Vec<u8> = chained_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let chained_program = gfx10_spv::ir::build(&chained_code, false, 256)?;
    let chained_spirv = gfx10_spv::spirv::emit_compute(&chained_program, &io, 4, [1, 1, 1])?;
    let chained_pipeline = ComputePipeline::new(
        context,
        None,
        &chained_spirv.words,
        16,
        context.limits.max_push_constants_size,
        chained_spirv.required_subgroup_size,
        chained_spirv.lds_array_bytes,
        false,
    )?;
    let mut chained_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [50u32, 0u32]),
        (0, 1, [50, 0]),
        (1, 0, [60, 0]),
        (2, 0, [60, 0]),
        (1, 1, [66, 0]),
        (2, 1, [76, 0]),
    ] {
        let (chained_got, _) = dispatch(
            context,
            &mut frames,
            &chained_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if chained_got != expected {
            return Err(anyhow!(
                "nested selection merges ({s0}, {s1}) produced {chained_got:?}, expected {expected:?}"
            ));
        }
        chained_results.push(chained_got);
    }

    let virt_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: B0: s_cmp_eq_u32 s0, 0
        0xBF85_0007, //  3: s_cbranch_scc1 -> B5 (11)
        0xBF06_8001, //  4: P: s_cmp_eq_u32 s1, 0
        0xBF85_000D, //  5: s_cbranch_scc1 -> Own (19)
        0x8005_8205, //  6: LH: s_add_u32 s5, s5, 2
        0x8004_8104, //  7: s_add_u32 s4, s4, 1
        0xBF06_8304, //  8: s_cmp_eq_u32 s4, 3
        0xBF85_0003, //  9: s_cbranch_scc1 -> Shared (13)
        0xBF82_FFFB, // 10: latch: s_branch -> LH (6)
        0x8005_8705, // 11: B5: s_add_u32 s5, s5, 7
        0xBF82_0000, // 12: s_branch -> Shared (13)
        0x8005_B205, // 13: Shared: s_add_u32 s5, s5, 50
        0x7E00_0205, // 14: v_mov_b32 v0, s5
        0x7E02_0280, // 15: v_mov_b32 v1, 0
        0xDC70_8000, // 16: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 17
        0xBF81_0000, // 18: s_endpgm
        0x8005_9E05, // 19: Own: s_add_u32 s5, s5, 30
        0x7E00_0205, // 20: v_mov_b32 v0, s5
        0x7E02_0280, // 21: v_mov_b32 v1, 0
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let virt_code: Vec<u8> = virt_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let virt_program = gfx10_spv::ir::build(&virt_code, false, 256)?;
    let virt_spirv = gfx10_spv::spirv::emit_compute(&virt_program, &io, 4, [1, 1, 1])?;
    let virt_pipeline = ComputePipeline::new(
        context,
        None,
        &virt_spirv.words,
        16,
        context.limits.max_push_constants_size,
        virt_spirv.required_subgroup_size,
        virt_spirv.lds_array_bytes,
        false,
    )?;
    let mut virt_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [57u32, 0u32]),
        (0, 1, [57, 0]),
        (1, 0, [30, 0]),
        (1, 1, [56, 0]),
    ] {
        let (virt_got, _) = dispatch(
            context,
            &mut frames,
            &virt_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if virt_got != expected {
            return Err(anyhow!(
                "virtual-exit selection ({s0}, {s1}) produced {virt_got:?}, expected {expected:?}"
            ));
        }
        virt_results.push(virt_got);
    }

    let ladder_entry_words: [u32; 31] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0015, //  3: s_cbranch_scc1 -> E (25)
        0xBE85_0383, //  4: B1: s_mov_b32 s5, 3
        0xBF06_8100, //  5: s_cmp_eq_u32 s0, 1
        0xBF85_0012, //  6: s_cbranch_scc1 -> E (25)
        0xBF06_8001, //  7: LH: s_cmp_eq_u32 s1, 0
        0xBF85_0001, //  8: s_cbranch_scc1 -> H (10)
        0xBF82_0004, //  9: s_branch -> M_in (14)
        0xBF06_8104, // 10: H: s_cmp_eq_u32 s4, 1
        0xBF85_0001, // 11: s_cbranch_scc1 -> T (13)
        0xBF82_0001, // 12: s_branch -> M_in (14)
        0x8005_8A05, // 13: T: s_add_u32 s5, s5, 10
        0x8005_8105, // 14: M_in: s_add_u32 s5, s5, 1
        0xBF06_8201, // 15: s_cmp_eq_u32 s1, 2
        0xBF85_0004, // 16: s_cbranch_scc1 -> Latch (21)
        0x8005_9405, // 17: S_in: s_add_u32 s5, s5, 20
        0xBF06_8004, // 18: s_cmp_eq_u32 s4, 0
        0xBF85_0001, // 19: s_cbranch_scc1 -> Latch (21)
        0x8005_A805, // 20: Y_in: s_add_u32 s5, s5, 40
        0x8004_8104, // 21: Latch: s_add_u32 s4, s4, 1
        0xBF07_8304, // 22: s_cmp_lg_u32 s4, 3
        0xBF85_FFEF, // 23: s_cbranch_scc1 -> LH (7)
        0x8005_8F05, // 24: C_after: s_add_u32 s5, s5, 15
        0x8005_B205, // 25: E: s_add_u32 s5, s5, 50
        0x7E00_0205, // 26: v_mov_b32 v0, s5
        0x7E02_0280, // 27: v_mov_b32 v1, 0
        0xDC70_8000, // 28: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 29
        0xBF81_0000, // 30: s_endpgm
    ];
    let le_code: Vec<u8> = ladder_entry_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let le_program = gfx10_spv::ir::build(&le_code, false, 256)?;
    let le_spirv = gfx10_spv::spirv::emit_compute(&le_program, &io, 4, [1, 1, 1])?;
    let le_pipeline = ComputePipeline::new(
        context,
        None,
        &le_spirv.words,
        16,
        context.limits.max_push_constants_size,
        le_spirv.required_subgroup_size,
        le_spirv.lds_array_bytes,
        false,
    )?;
    let mut le_results = Vec::new();
    for (s0, s1, expected) in [
        (0u32, 0u32, [50u32, 0u32]),
        (1, 0, [53, 0]),
        (2, 2, [71, 0]),
        (2, 1, [211, 0]),
        (2, 0, [221, 0]),
    ] {
        let (le_got, _) = dispatch(
            context,
            &mut frames,
            &le_pipeline,
            [&zeros, &target, &readback],
            [s0, s1],
        )?;
        if le_got != expected {
            return Err(anyhow!(
                "ladder-entry selection merge ({s0}, {s1}) produced {le_got:?}, expected {expected:?}"
            ));
        }
        le_results.push(le_got);
    }

    let p1_words: [u32; 32] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE88_0385, //  2: s_mov_b32 s8, 5
        0xBF06_8000, //  3: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0015, //  4: s_cbranch_scc1 -> E (26)
        0xBE85_0383, //  5: B1: s_mov_b32 s5, 3
        0xBF06_8100, //  6: s_cmp_eq_u32 s0, 1
        0xBF85_0012, //  7: s_cbranch_scc1 -> E (26)
        0xBE86_0380, //  8: LH_c: s_mov_b32 s6, 0
        0x8005_8105, //  9: LH_d_hdr: s_add_u32 s5, s5, 1
        0xBF82_0000, // 10: s_branch -> LH_d_body (11)
        0x8008_8A04, // 11: LH_d_body: s_add_u32 s8, s4, 10
        0xBF06_8001, // 12: s_cmp_eq_u32 s1, 0
        0xBF85_0005, // 13: s_cbranch_scc1 -> D_arm (19)
        0x8006_8106, // 14: LH_d_latch: s_add_u32 s6, s6, 1
        0xBF07_8206, // 15: s_cmp_lg_u32 s6, 2
        0xBF85_FFF8, // 16: s_cbranch_scc1 -> LH_d_hdr (9)
        0x8005_9405, // 17: J_d: s_add_u32 s5, s5, 20
        0xBF82_0002, // 18: s_branch -> M_in (21)
        0x8005_8705, // 19: D_arm: s_add_u32 s5, s5, 7
        0xBF82_0000, // 20: s_branch -> M_in (21)
        0x8004_8104, // 21: M_in: s_add_u32 s4, s4, 1
        0xBF07_8204, // 22: s_cmp_lg_u32 s4, 2
        0xBF85_FFF0, // 23: s_cbranch_scc1 -> LH_c (8)
        0x8005_0805, // 24: C_after: s_add_u32 s5, s5, s8
        0xBF82_0000, // 25: s_branch -> E (26)
        0x8005_0805, // 26: E: s_add_u32 s5, s5, s8
        0x7E00_0205, // 27: v_mov_b32 v0, s5
        0x7E02_0280, // 28: v_mov_b32 v1, 0
        0xDC70_8000, // 29: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 30
        0xBF81_0000, // 31: s_endpgm
    ];
    let p1_pipeline = build_pipeline(context, &p1_words, &io)?;
    let p1_results = run_cases(
        context,
        &mut frames,
        &p1_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [5, 0]),
            (1, 0, [8, 0]),
            (2, 0, [41, 0]),
            (2, 1, [69, 0]),
        ],
        "part 1 nested multi-exit in ladder step",
    )?;

    let p2a_words: [u32; 21] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0x8004_8104, //  2: H: s_add_u32 s4, s4, 1
        0xBF82_0000, //  3: s_branch -> Body (4)
        0x8008_8A04, //  4: Body: s_add_u32 s8, s4, 10
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0004, //  6: s_cbranch_scc1 -> A (11)
        0xBF0A_0004, //  7: Latch: s_cmp_lt_u32 s4, s0
        0xBF85_FFF9, //  8: s_cbranch_scc1 -> H (2)
        0x8005_9405, //  9: B: s_add_u32 s5, s5, 20
        0xBF82_0002, // 10: s_branch -> J (13)
        0x8005_B205, // 11: A: s_add_u32 s5, s5, 50
        0xBF82_0000, // 12: s_branch -> J (13)
        0x8005_0805, // 13: J: s_add_u32 s5, s5, s8
        0xBF82_0000, // 14: s_branch -> PostJ (15)
        0x8005_0805, // 15: PostJ: s_add_u32 s5, s5, s8
        0x7E00_0205, // 16: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0xBF81_0000, // 20: s_endpgm
    ];
    let p2a_pipeline = build_pipeline(context, &p2a_words, &io)?;
    let p2a_results = run_cases(
        context,
        &mut frames,
        &p2a_pipeline,
        [&zeros, &target, &readback],
        &[
            (1, 0, [72, 0]),
            (1, 1, [42, 0]),
            (2, 1, [44, 0]),
            (3, 1, [46, 0]),
        ],
        "part 2a carried body value at join",
    )?;

    let p2b_words: [u32; 27] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE88_0380, //  2: s_mov_b32 s8, 0
        0x8004_8104, //  3: H: s_add_u32 s4, s4, 1
        0xBF82_0000, //  4: s_branch -> b0 (5)
        0xBF06_8000, //  5: b0: s_cmp_eq_u32 s0, 0
        0xBF85_0001, //  6: s_cbranch_scc1 -> step_A (8)
        0xBF82_0004, //  7: s_branch -> step_B (12)
        0x8005_8A05, //  8: step_A: s_add_u32 s5, s5, 10
        0xBF06_8001, //  9: s_cmp_eq_u32 s1, 0
        0xBF85_0009, // 10: s_cbranch_scc1 -> S0 (20)
        0xBF82_0000, // 11: s_branch -> step_B (12)
        0x8008_9404, // 12: step_B: s_add_u32 s8, s4, 20
        0xBF06_8101, // 13: s_cmp_eq_u32 s1, 1
        0xBF85_0003, // 14: s_cbranch_scc1 -> S1 (18)
        0x8005_8105, // 15: Latch: s_add_u32 s5, s5, 1
        0xBF07_8204, // 16: s_cmp_lg_u32 s4, 2
        0xBF85_FFF1, // 17: s_cbranch_scc1 -> H (3)
        0x8005_0805, // 18: S1: s_add_u32 s5, s5, s8
        0xBF82_0002, // 19: s_branch -> J (22)
        0x8005_B205, // 20: S0: s_add_u32 s5, s5, 50
        0xBF82_0000, // 21: s_branch -> J (22)
        0x7E00_0205, // 22: J: v_mov_b32 v0, s5
        0x7E02_0280, // 23: v_mov_b32 v1, 0
        0xDC70_8000, // 24: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 25
        0xBF81_0000, // 26: s_endpgm
    ];
    let p2b_pipeline = build_pipeline(context, &p2b_words, &io)?;
    let p2b_results = run_cases(
        context,
        &mut frames,
        &p2b_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [60, 0]),
            (0, 1, [31, 0]),
            (1, 1, [21, 0]),
            (1, 2, [24, 0]),
        ],
        "part 2b multi-target ladder to dispatch",
    )?;

    let p2c_words: [u32; 32] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF84_000B, //  3: s_cbranch_scc0 -> L2_H (15)
        0x8004_8104, //  4: L1_H: s_add_u32 s4, s4, 1
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0004, //  6: s_cbranch_scc1 -> L1_A (11)
        0x8005_8205, //  7: L1_latch: s_add_u32 s5, s5, 2
        0xBF07_8204, //  8: s_cmp_lg_u32 s4, 2
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> L1_H (4)
        0xBF82_0002, // 10: s_branch -> L1_B (13)
        0x8005_8A05, // 11: L1_A: s_add_u32 s5, s5, 10
        0xBF82_000D, // 12: s_branch -> J (26)
        0x8005_9405, // 13: L1_B: s_add_u32 s5, s5, 20
        0xBF82_000B, // 14: s_branch -> J (26)
        0x8004_8104, // 15: L2_H: s_add_u32 s4, s4, 1
        0xBF06_8001, // 16: s_cmp_eq_u32 s1, 0
        0xBF85_0004, // 17: s_cbranch_scc1 -> L2_A (22)
        0x8005_8305, // 18: L2_latch: s_add_u32 s5, s5, 3
        0xBF07_8204, // 19: s_cmp_lg_u32 s4, 2
        0xBF85_FFFA, // 20: s_cbranch_scc1 -> L2_H (15)
        0xBF82_0002, // 21: s_branch -> L2_B (24)
        0x8005_9E05, // 22: L2_A: s_add_u32 s5, s5, 30
        0xBF82_0002, // 23: s_branch -> J (26)
        0x8005_A805, // 24: L2_B: s_add_u32 s5, s5, 40
        0xBF82_0000, // 25: s_branch -> J (26)
        0x8005_B205, // 26: J: s_add_u32 s5, s5, 50
        0x7E00_0205, // 27: v_mov_b32 v0, s5
        0x7E02_0280, // 28: v_mov_b32 v1, 0
        0xDC70_8000, // 29: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 30
        0xBF81_0000, // 31: s_endpgm
    ];
    let p2c_pipeline = build_pipeline(context, &p2c_words, &io)?;
    let p2c_results = run_cases(
        context,
        &mut frames,
        &p2c_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [60, 0]),
            (0, 1, [74, 0]),
            (1, 0, [80, 0]),
            (1, 1, [96, 0]),
        ],
        "part 2c sibling dispatches sharing join",
    )?;

    let arm_ladder_words: [u32; 30] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0008, //  3: s_cbranch_scc1 -> M (12)
        0xBF06_8001, //  4: LH: s_cmp_eq_u32 s1, 0
        0xBF85_000C, //  5: s_cbranch_scc1 -> arm (18)
        0x8005_8205, //  6: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  7: s_add_u32 s4, s4, 1
        0xBF07_8304, //  8: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> LH (4)
        0xBF06_8304, // 10: B4: s_cmp_eq_u32 s4, 3
        0xBF85_0008, // 11: s_cbranch_scc1 -> R (20)
        0x8005_B205, // 12: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 13: v_mov_b32 v0, s5
        0x7E02_0280, // 14: v_mov_b32 v1, 0
        0xDC70_8000, // 15: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 16
        0xBF81_0000, // 17: s_endpgm
        0x8005_8705, // 18: arm: s_add_u32 s5, s5, 7
        0xBF82_FFF6, // 19: s_branch -> B4 (10)
        0xBF06_8101, // 20: R: s_cmp_eq_u32 s1, 1
        0xBF84_0004, // 21: s_cbranch_scc0 -> M2 (26)
        0xBF06_8200, // 22: F: s_cmp_eq_u32 s0, 2
        0xBF85_0004, // 23: s_cbranch_scc1 -> T1 (28)
        0x8005_9E05, // 24: T2: s_add_u32 s5, s5, 30
        0xBF82_0000, // 25: s_branch -> M2 (26)
        0x8005_9405, // 26: M2: s_add_u32 s5, s5, 20
        0xBF82_FFF0, // 27: s_branch -> M (12)
        0x8005_8A05, // 28: T1: s_add_u32 s5, s5, 10
        0xBF82_FFFC, // 29: s_branch -> M2 (26)
    ];
    let arm_ladder_pipeline = build_pipeline(context, &arm_ladder_words, &io)?;
    let arm_ladder_results = run_cases(
        context,
        &mut frames,
        &arm_ladder_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [50, 0]),
            (1, 0, [57, 0]),
            (1, 2, [76, 0]),
            (2, 1, [86, 0]),
            (1, 1, [106, 0]),
        ],
        "direct arm ladder in selection_x",
    )?;

    let ord_arm_words: [u32; 41] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE86_0380, //  2: s_mov_b32 s6, 0
        0xBF06_8000, //  3: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0008, //  4: s_cbranch_scc1 -> M (13)
        0xBF06_8001, //  5: LH_multi: s_cmp_eq_u32 s1, 0
        0xBF85_000C, //  6: s_cbranch_scc1 -> arm (19)
        0x8005_8205, //  7: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  8: s_add_u32 s4, s4, 1
        0xBF07_8304, //  9: s_cmp_lg_u32 s4, 3
        0xBF85_FFFA, // 10: s_cbranch_scc1 -> LH_multi (5)
        0xBF06_8304, // 11: B4: s_cmp_eq_u32 s4, 3
        0xBF85_0008, // 12: s_cbranch_scc1 -> L_ord (21)
        0x8005_B205, // 13: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 14: v_mov_b32 v0, s5
        0x7E02_0280, // 15: v_mov_b32 v1, 0
        0xDC70_8000, // 16: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 17
        0xBF81_0000, // 18: s_endpgm
        0x8005_8705, // 19: arm: s_add_u32 s5, s5, 7
        0xBF82_FFF6, // 20: s_branch -> B4 (11)
        0x8006_8106, // 21: L_ord: s_add_u32 s6, s6, 1
        0xBF82_0000, // 22: s_branch -> b0 (23)
        0xBF06_8100, // 23: b0: s_cmp_eq_u32 s0, 1
        0xBF85_0001, // 24: s_cbranch_scc1 -> Step1 (26)
        0xBF82_0006, // 25: s_branch -> Step2 (32)
        0x8005_8A05, // 26: Step1: s_add_u32 s5, s5, 10
        0xBF06_8101, // 27: s_cmp_eq_u32 s1, 1
        0xBF85_0001, // 28: s_cbranch_scc1 -> B_body (30)
        0xBF82_0002, // 29: s_branch -> Step2 (32)
        0x8005_8305, // 30: B_body: s_add_u32 s5, s5, 3
        0xBF82_0003, // 31: s_branch -> Latch (35)
        0x8005_9405, // 32: Step2: s_add_u32 s5, s5, 20
        0xBF06_8106, // 33: s_cmp_eq_u32 s6, 1
        0xBF84_0004, // 34: s_cbranch_scc0 -> M_ord (39)
        0x8005_8105, // 35: Latch: s_add_u32 s5, s5, 1
        0xBF06_8206, // 36: s_cmp_eq_u32 s6, 2
        0xBF85_0001, // 37: s_cbranch_scc1 -> M_ord (39)
        0xBF82_FFEE, // 38: s_branch -> L_ord (21)
        0x8005_A805, // 39: M_ord: s_add_u32 s5, s5, 40
        0xBF82_FFE4, // 40: s_branch -> M (13)
    ];
    let ord_arm_pipeline = build_pipeline(context, &ord_arm_words, &io)?;
    let ord_arm_results = run_cases(
        context,
        &mut frames,
        &ord_arm_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [50, 0]),
            (1, 0, [57, 0]),
            (1, 1, [124, 0]),
            (1, 2, [157, 0]),
            (2, 1, [137, 0]),
        ],
        "ordinary-loop arm ladder in selection_x",
    )?;

    let s1_words: [u32; 30] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: entry: s_cmp_eq_u32 s0, 0
        0xBF85_0012, //  3: s_cbranch_scc1 -> B0_M (22)
        0x8004_8104, //  4: LH: s_add_u32 s4, s4, 1
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0005, //  6: s_cbranch_scc1 -> E1 (12)
        0x8005_8205, //  7: body: s_add_u32 s5, s5, 2
        0xBF07_8204, //  8: s_cmp_lg_u32 s4, 2
        0xBF85_FFFA, //  9: s_cbranch_scc1 -> LH (4)
        0x8005_8105, // 10: E2: s_add_u32 s5, s5, 1
        0xBF82_0002, // 11: s_branch -> P (14)
        0x8005_8505, // 12: E1: s_add_u32 s5, s5, 5
        0xBF82_0000, // 13: s_branch -> P (14)
        0xBF06_8100, // 14: P: s_cmp_eq_u32 s0, 1
        0xBF85_0004, // 15: s_cbranch_scc1 -> S (20)
        0xBF06_8101, // 16: H: s_cmp_eq_u32 s1, 1
        0xBF85_0002, // 17: s_cbranch_scc1 -> S (20)
        0x8005_9E05, // 18: A: s_add_u32 s5, s5, 30
        0xBF82_0004, // 19: s_branch -> M (24)
        0x8005_8A05, // 20: S: s_add_u32 s5, s5, 10
        0xBF82_0002, // 21: s_branch -> M (24)
        0xBE85_03C0, // 22: B0_M: s_mov_b32 s5, 64
        0xBF82_0000, // 23: s_branch -> M (24)
        0x8005_B205, // 24: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 25: v_mov_b32 v0, s5
        0x7E02_0280, // 26: v_mov_b32 v1, 0
        0xDC70_8000, // 27: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 28
        0xBF81_0000, // 29: s_endpgm
    ];
    let s1_pipeline = build_pipeline(context, &s1_words, &io)?;
    let s1_results = run_cases(
        context,
        &mut frames,
        &s1_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [114, 0]),
            (1, 0, [65, 0]),
            (2, 0, [85, 0]),
            (2, 1, [65, 0]),
            (2, 2, [85, 0]),
        ],
        "S1 non-dominated short-circuit behind multi-exit loop",
    )?;

    let s2_words: [u32; 19] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0007, //  3: s_cbranch_scc1 -> S (11)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0005, //  5: s_cbranch_scc1 -> S (11)
        0x8005_8205, //  6: LH: s_add_u32 s5, s5, 2
        0x8004_8104, //  7: s_add_u32 s4, s4, 1
        0xBF06_8304, //  8: s_cmp_eq_u32 s4, 3
        0xBF85_0003, //  9: s_cbranch_scc1 -> M (13)
        0xBF82_FFFB, // 10: s_branch -> LH (6)
        0x8005_8A05, // 11: S: s_add_u32 s5, s5, 10
        0xBF82_0000, // 12: s_branch -> M (13)
        0x8005_B205, // 13: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 14: v_mov_b32 v0, s5
        0x7E02_0280, // 15: v_mov_b32 v1, 0
        0xDC70_8000, // 16: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 17
        0xBF81_0000, // 18: s_endpgm
    ];
    let s2_pipeline = build_pipeline(context, &s2_words, &io)?;
    let s2_results = run_cases(
        context,
        &mut frames,
        &s2_pipeline,
        [&zeros, &target, &readback],
        &[(0, 0, [60, 0]), (1, 0, [60, 0]), (1, 1, [56, 0])],
        "S2 single-exit synthetic loop in shared-arm DAG",
    )?;

    let s3_words: [u32; 19] = [
        0xBE85_038A, //  0: s_mov_b32 s5, 10
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0x8005_8105, //  2: L_hdr: s_add_u32 s5, s5, 1
        0xBF06_8000, //  3: s_cmp_eq_u32 s0, 0
        0xBF85_0004, //  4: s_cbranch_scc1 -> S (9)
        0xBF06_8001, //  5: H: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  6: s_cbranch_scc1 -> S (9)
        0x8005_9405, //  7: A: s_add_u32 s5, s5, 20
        0xBF82_0002, //  8: s_branch -> M (11)
        0x8005_8A05, //  9: S: s_add_u32 s5, s5, 10
        0xBF82_0000, // 10: s_branch -> M (11)
        0x8004_8104, // 11: M: s_add_u32 s4, s4, 1
        0xBF07_8204, // 12: s_cmp_lg_u32 s4, 2
        0xBF85_FFF4, // 13: s_cbranch_scc1 -> L_hdr (2)
        0x7E00_0205, // 14: v_mov_b32 v0, s5
        0x7E02_0280, // 15: v_mov_b32 v1, 0
        0xDC70_8000, // 16: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 17
        0xBF81_0000, // 18: s_endpgm
    ];
    let s3_pipeline = build_pipeline(context, &s3_words, &io)?;
    let s3_results = run_cases(
        context,
        &mut frames,
        &s3_pipeline,
        [&zeros, &target, &readback],
        &[(0, 0, [32, 0]), (1, 0, [32, 0]), (1, 1, [52, 0])],
        "S3 split loop header ladder",
    )?;

    let s4_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0008, //  3: s_cbranch_scc1 -> S (12)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0006, //  5: s_cbranch_scc1 -> S (12)
        0x8005_9E05, //  6: EarlyRet: s_add_u32 s5, s5, 30
        0x7E00_0205, //  7: v_mov_b32 v0, s5
        0x7E02_0280, //  8: v_mov_b32 v1, 0
        0xDC70_8000, //  9: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 10
        0xBF81_0000, // 11: s_endpgm
        0x8005_8A05, // 12: S: s_add_u32 s5, s5, 10
        0xBF06_8200, // 13: M: s_cmp_eq_u32 s0, 2
        0xBF85_0004, // 14: s_cbranch_scc1 -> After (19)
        0x8005_8205, // 15: LH: s_add_u32 s5, s5, 2
        0x8004_8104, // 16: s_add_u32 s4, s4, 1
        0xBF07_8304, // 17: s_cmp_lg_u32 s4, 3
        0xBF85_FFFC, // 18: s_cbranch_scc1 -> LH (15)
        0x8005_B205, // 19: After: s_add_u32 s5, s5, 50
        0x7E00_0205, // 20: v_mov_b32 v0, s5
        0x7E02_0280, // 21: v_mov_b32 v1, 0
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let s4_pipeline = build_pipeline(context, &s4_words, &io)?;
    let s4_results = run_cases(
        context,
        &mut frames,
        &s4_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [66, 0]),
            (1, 0, [66, 0]),
            (2, 0, [60, 0]),
            (1, 1, [30, 0]),
        ],
        "S4 early-return continuing-join frontier before synthetic loop",
    )?;

    let far_jump_words: [u32; 21] = [
        0xBF06_8000, //  0: s_cmp_eq_u32 s0, 0
        0xBF85_0005, //  1: s_cbranch_scc1 -> 7
        0xBE88_1F00, //  2: s_getpc_b64 s[8:9] (pc4 = 12)
        0x8008_08B0, //  3: s_add_u32 s8, 48, s8 -> 60 (word 15)
        0x8209_8009, //  4: s_addc_u32 s9, s9, 0
        0xBE80_2008, //  5: s_setpc_b64 s[8:9]
        0xDEAD_BEEF, //  6: skipped poison word
        0xBE85_0383, //  7: s_mov_b32 s5, 3
        0x8005_B205, //  8: join: s_add_u32 s5, s5, 50
        0x7E00_0205, //  9: v_mov_b32 v0, s5
        0x7E02_0280, // 10: v_mov_b32 v1, 0
        0xDC70_8000, // 11: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 12
        0xBF81_0000, // 13: s_endpgm
        0xBAD0_C0DE, // 14: skipped poison word
        0xBE85_038B, // 15: s_mov_b32 s5, 11
        0xBE88_1F00, // 16: s_getpc_b64 s[8:9] (pc4 = 68)
        0xBF80_0000, // 17: s_nop 0
        0x808A_A408, // 18: s_sub_u32 s10, s8, 36 -> 32 (word 8)
        0x828B_8009, // 19: s_subb_u32 s11, s9, 0
        0xBE80_200A, // 20: s_setpc_b64 s[10:11]
    ];
    let far_jump_pipeline = build_pipeline(context, &far_jump_words, &io)?;
    let far_jump_results = run_cases(
        context,
        &mut frames,
        &far_jump_pipeline,
        [&zeros, &target, &readback],
        &[(0, 0, [53, 0]), (1, 0, [61, 0])],
        "SW-C1 forward+backward s_getpc_b64/s_setpc_b64 far jump",
    )?;

    let switch_rodata_words: [u32; 42] = [
        0xBE85_0380,     //  0: s_mov_b32 s5, 0
        0xBF09_8400,     //  1: s_cmp_ge_u32 s0, 4
        0xBF85_000F,     //  2: s_cbranch_scc1 -> 18 (default)
        0xBF82_0002,     //  3: s_branch -> 6 (jt)
        0xBE85_03A8,     //  4: case2: s_mov_b32 s5, 40 (backward target!)
        0xBF82_0014,     //  5: s_branch -> 26 (join)
        0x8F04_8200,     //  6: jt: s_lshl_b32 s4, s0, 2
        0xBE86_1F00,     //  7: s_getpc_b64 s[6:7] (pc4 = 32)
        0x8006_FF06,     //  8: s_add_u32 s6, s6, 120 -> 152 (word 38)
        120,             //  9
        0x8207_8007,     // 10: s_addc_u32 s7, s7, 0
        0xF400_0203,     // 11: s_load_dword s8, s[6:7], s4
        0x0800_0000,     // 12
        0xBE8A_1F00,     // 13: s_getpc_b64 s[10:11] (pc4 = 56)
        0x9109_9F08,     // 14: s_ashr_i32 s9, s8, 31
        0x800A_080A,     // 15: s_add_u32 s10, s10, s8
        0x820B_090B,     // 16: s_addc_u32 s11, s11, s9
        0xBE80_200A,     // 17: s_setpc_b64 s[10:11]
        0xBE85_03FF,     // 18: default: s_mov_b32 s5, 99
        99,              // 19
        0xBF82_0005,     // 20: s_branch -> 26 (join)
        0xBE85_038A,     // 21: case0: s_mov_b32 s5, 10 (falls through to case1)
        0x8005_9405,     // 22: case1: s_add_u32 s5, s5, 20
        0xBF82_0002,     // 23: s_branch -> 26 (join)
        0xBE85_03FF,     // 24: case3: s_mov_b32 s5, 70
        70,              // 25
        0x8005_FF05,     // 26: join: s_add_u32 s5, s5, 100
        100,             // 27
        0x8006_8101,     // 28: s_add_u32 s6, s1, 1
        0x7E00_0205,     // 29: v_mov_b32 v0, s5
        0x7E02_0280,     // 30: v_mov_b32 v1, 0
        0xDC70_8000,     // 31: global_store_dword v1, v0, s[2:3]
        0x0002_0001,     // 32
        0x7E00_0206,     // 33: v_mov_b32 v0, s6
        0x7E02_0284,     // 34: v_mov_b32 v1, 4
        0xDC70_8000,     // 35: global_store_dword v1, v0, s[2:3]
        0x0002_0001,     // 36
        0xBF81_0000,     // 37: s_endpgm
        28,              // 38: table[0] -> 56 + 28 = 84 (word 21)
        32,              // 39: table[1] -> 56 + 32 = 88 (word 22)
        (-40i32) as u32, // 40: table[2] -> 56 - 40 = 16 (word 4)
        40,              // 41: table[3] -> 56 + 40 = 96 (word 24)
    ];
    let switch_rodata_pipeline = build_pipeline(context, &switch_rodata_words, &io)?;
    let switch_rodata_results = run_cases(
        context,
        &mut frames,
        &switch_rodata_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 10, [130, 11]),
            (1, 10, [120, 11]),
            (2, 10, [140, 11]),
            (3, 10, [170, 11]),
            (4, 10, [199, 11]),
            (99, 7, [199, 8]),
        ],
        "SW-C3 .rodata jump table",
    )?;

    let switch_sled_words: [u32; 26] = [
        0x8704_8300, //  0: s_and_b32 s4, s0, 3
        0x8F04_8304, //  1: s_lshl_b32 s4, s4, 3
        0xBE86_1F00, //  2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_9406, //  3: s_add_u32 s6, s6, 20 -> 32 (word 8)
        0x8207_8007, //  4: s_addc_u32 s7, s7, 0
        0x8006_0406, //  5: s_add_u32 s6, s6, s4
        0x8207_8007, //  6: s_addc_u32 s7, s7, 0
        0xBE80_2006, //  7: s_setpc_b64 s[6:7]
        0xBE85_038B, //  8: case0: s_mov_b32 s5, 11
        0xBF82_0006, //  9: s_branch -> 16 (join)
        0xBE85_0396, // 10: case1: s_mov_b32 s5, 22
        0xBF82_0004, // 11: s_branch -> 16 (join)
        0xBE85_03A1, // 12: case2: s_mov_b32 s5, 33
        0xBF82_0002, // 13: s_branch -> 16 (join)
        0xBE85_03AC, // 14: case3: s_mov_b32 s5, 44
        0xBF82_0000, // 15: s_branch -> 16 (join)
        0x8005_0105, // 16: join: s_add_u32 s5, s5, s1
        0x7E00_0205, // 17: v_mov_b32 v0, s5
        0x7E02_0280, // 18: v_mov_b32 v1, 0
        0xDC70_8000, // 19: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 20
        0x7E00_0201, // 21: v_mov_b32 v0, s1
        0x7E02_0284, // 22: v_mov_b32 v1, 4
        0xDC70_8000, // 23: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 24
        0xBF81_0000, // 25: s_endpgm
    ];
    let switch_sled_pipeline = build_pipeline(context, &switch_sled_words, &io)?;
    let switch_sled_results = run_cases(
        context,
        &mut frames,
        &switch_sled_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 5, [16, 5]),
            (1, 5, [27, 5]),
            (2, 5, [38, 5]),
            (3, 5, [49, 5]),
            (4, 5, [16, 5]),
            (7, 5, [49, 5]),
        ],
        "SW-C3 fixed-stride jump sled",
    )?;

    let multi_latch_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0x8004_8104, //  2: H: s_add_u32 s4, s4, 1
        0x8005_8105, //  3: s_add_u32 s5, s5, 1
        0xBF06_8404, //  4: s_cmp_eq_u32 s4, 4
        0xBF85_000A, //  5: s_cbranch_scc1 -> 16 (M)
        0xBF06_0400, //  6: Body1: s_cmp_eq_u32 s0, s4
        0xBF85_0006, //  7: s_cbranch_scc1 -> 14 (L_early)
        0xBF06_8001, //  8: S: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  9: s_cbranch_scc1 -> 12 (L_a)
        0x8005_9405, // 10: L_b: s_add_u32 s5, s5, 20
        0xBF82_FFF6, // 11: s_branch -> 2 (H)
        0x8005_8A05, // 12: L_a: s_add_u32 s5, s5, 10
        0xBF82_FFF4, // 13: s_branch -> 2 (H)
        0x8005_8505, // 14: L_early: s_add_u32 s5, s5, 5
        0xBF82_FFF2, // 15: s_branch -> 2 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let multi_latch_pipeline = build_pipeline(context, &multi_latch_words, &io)?;
    let multi_latch_results = run_cases(
        context,
        &mut frames,
        &multi_latch_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [34, 4]),
            (0, 1, [64, 4]),
            (1, 0, [29, 4]),
            (1, 1, [49, 4]),
        ],
        "CFG-1 multi-continue + tail-duplicated continue ladder",
    )?;

    let s5_v1_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_000B, //  3: s_cbranch_scc1 -> S (15)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0009, //  5: s_cbranch_scc1 -> S (15)
        0xBF06_8100, //  6: LH: s_cmp_eq_u32 s0, 1
        0xBF85_000B, //  7: s_cbranch_scc1 -> M (19)
        0x8005_8205, //  8: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  9: s_add_u32 s4, s4, 1
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0005, // 11: s_cbranch_scc1 -> E1 (17)
        0xBF07_8204, // 12: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 13: s_cbranch_scc1 -> LH (6)
        0xBF82_0004, // 14: s_branch -> M (19)
        0x8005_8A05, // 15: S: s_add_u32 s5, s5, 10
        0xBF82_0002, // 16: s_branch -> M (19)
        0x8005_9405, // 17: E1: s_add_u32 s5, s5, 20
        0xBF82_0000, // 18: s_branch -> M (19)
        0x8005_B205, // 19: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 20: v_mov_b32 v0, s5
        0x7E02_0280, // 21: v_mov_b32 v1, 0
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let s5_v1_pipeline = build_pipeline(context, &s5_v1_words, &io)?;
    let s5_v1_results = run_cases(
        context,
        &mut frames,
        &s5_v1_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [60, 0]),
            (2, 0, [60, 0]),
            (1, 1, [50, 0]),
            (2, 1, [72, 0]),
            (2, 2, [54, 0]),
        ],
        "S5 multi-exit synthetic loop in shared-arm DAG",
    )?;

    let s5_v3_words: [u32; 28] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE88_0380, //  2: s_mov_b32 s8, 0
        0xBF06_8000, //  3: P: s_cmp_eq_u32 s0, 0
        0xBF85_000F, //  4: s_cbranch_scc1 -> S (20)
        0xBF06_8001, //  5: H: s_cmp_eq_u32 s1, 0
        0xBF85_000D, //  6: s_cbranch_scc1 -> S (20)
        0x8004_8104, //  7: LH: s_add_u32 s4, s4, 1
        0xBF82_0000, //  8: s_branch -> body (9)
        0x8008_9404, //  9: body: s_add_u32 s8, s4, 20
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0004, // 11: s_cbranch_scc1 -> E1 (16)
        0x8005_8205, // 12: body2: s_add_u32 s5, s5, 2
        0xBF07_8204, // 13: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 14: s_cbranch_scc1 -> LH (7)
        0xBF82_0002, // 15: s_branch -> J (18)
        0x8005_9E05, // 16: E1: s_add_u32 s5, s5, 30
        0xBF82_0000, // 17: s_branch -> J (18)
        0x8005_0805, // 18: J: s_add_u32 s5, s5, s8
        0xBF82_0002, // 19: s_branch -> M (22)
        0x8005_8A05, // 20: S: s_add_u32 s5, s5, 10
        0xBF82_0000, // 21: s_branch -> M (22)
        0x8005_B205, // 22: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 23: v_mov_b32 v0, s5
        0x7E02_0280, // 24: v_mov_b32 v1, 0
        0xDC70_8000, // 25: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 26
        0xBF81_0000, // 27: s_endpgm
    ];
    let s5_v3_pipeline = build_pipeline(context, &s5_v3_words, &io)?;
    let s5_v3_results = run_cases(
        context,
        &mut frames,
        &s5_v3_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [60, 0]),
            (1, 0, [60, 0]),
            (1, 1, [101, 0]),
            (1, 2, [76, 0]),
        ],
        "S5 multi-exit internal join with carried value",
    )?;

    let deferred_hdr_words: [u32; 25] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF0A_8204, //  2: H: s_cmp_lt_u32 s4, 2
        0xBF85_0007, //  3: s_cbranch_scc1 -> B (11)
        0xBF06_8000, //  4: A: s_cmp_eq_u32 s0, 0
        0xBF85_000A, //  5: s_cbranch_scc1 -> M (16)
        0x8005_8505, //  6: A2: s_add_u32 s5, s5, 5
        0xBF06_8304, //  7: s_cmp_eq_u32 s4, 3
        0xBF85_0007, //  8: s_cbranch_scc1 -> M (16)
        0x8004_8104, //  9: T: s_add_u32 s4, s4, 1 (unconditional latch)
        0xBF82_FFF7, // 10: s_branch -> H (2)
        0x8005_8A05, // 11: B: s_add_u32 s5, s5, 10
        0xBF06_8001, // 12: s_cmp_eq_u32 s1, 0
        0xBF85_FFFB, // 13: s_cbranch_scc1 -> T (9)
        0x8005_0105, // 14: B2: s_add_u32 s5, s5, s1
        0xBF82_FFF9, // 15: s_branch -> T (9)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let deferred_hdr_pipeline = build_pipeline(context, &deferred_hdr_words, &io)?;
    let deferred_hdr_results = run_cases(
        context,
        &mut frames,
        &deferred_hdr_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [20, 2]),
            (0, 3, [26, 2]),
            (1, 0, [30, 3]),
            (1, 3, [36, 3]),
        ],
        "CFG-3 deferred breaking loop header",
    )?;

    let shared_end_words: [u32; 41] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0006, //  3: s_cbranch_scc1 -> SynthHdr (10)
        0x8005_8A05, //  4: L1_a: s_add_u32 s5, s5, 10
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0021, //  6: s_cbranch_scc1 -> E_ret (40)
        0x8005_9405, //  7: L1_b: s_add_u32 s5, s5, 20
        0xBF06_8100, //  8: s_cmp_eq_u32 s0, 1
        0xBF85_001E, //  9: s_cbranch_scc1 -> E_ret (40)
        0x8004_8104, // 10: SynthHdr: s_add_u32 s4, s4, 1
        0xBF07_8204, // 11: s_cmp_lg_u32 s4, 2
        0xBF85_0002, // 12: s_cbranch_scc1 -> Latch (15)
        0x8004_8004, // 13: ExitA: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0005, // 14: s_branch -> L2_a (20)
        0xBF06_8200, // 15: Latch: s_cmp_eq_u32 s0, 2
        0xBF85_0001, // 16: s_cbranch_scc1 -> ExitB (18)
        0xBF82_FFF8, // 17: Back: s_branch -> SynthHdr (10)
        0x8004_8004, // 18: ExitB: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0000, // 19: s_branch -> L2_a (20)
        0x8005_8105, // 20: L2_a: s_add_u32 s5, s5, 1
        0xBF06_8101, // 21: s_cmp_eq_u32 s1, 1
        0xBF85_0011, // 22: s_cbranch_scc1 -> E_ret (40)
        0x8005_8205, // 23: L2_b: s_add_u32 s5, s5, 2
        0xBF06_8200, // 24: s_cmp_eq_u32 s0, 2
        0xBF85_000E, // 25: s_cbranch_scc1 -> E_ret (40)
        0xBF06_8301, // 26: M_end: s_cmp_eq_u32 s1, 3
        0xBF85_0002, // 27: s_cbranch_scc1 -> ArmA (30)
        0x8005_A805, // 28: ArmB: s_add_u32 s5, s5, 40
        0xBF82_0001, // 29: s_branch -> End2 (31)
        0x8005_B205, // 30: ArmA: s_add_u32 s5, s5, 50
        0x7E00_0205, // 31: End2: v_mov_b32 v0, s5
        0x7E02_0280, // 32: v_mov_b32 v1, 0
        0xDC70_8000, // 33: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 34
        0x7E00_0204, // 35: v_mov_b32 v0, s4
        0x7E02_0284, // 36: v_mov_b32 v1, 4
        0xDC70_8000, // 37: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 38
        0xBF81_0000, // 39: s_endpgm
        0xBF81_0000, // 40: E_ret: s_endpgm
    ];
    let shared_end_pipeline = build_pipeline(context, &shared_end_words, &io)?;
    let shared_end_results = run_cases(
        context,
        &mut frames,
        &shared_end_pipeline,
        [&zeros, &target, &readback],
        &[
            (0, 0, [43, 2]),
            (0, 3, [53, 2]),
            (0, 1, [0, 0]),
            (2, 0, [0, 0]),
            (3, 0, [0, 0]),
            (1, 2, [0, 0]),
            (3, 2, [73, 2]),
            (3, 3, [83, 2]),
        ],
        "CFG-3 separated early-return ladders sharing bare s_endpgm",
    )?;

    println!(
        "device: {} | selection then s_cmp_lg_u32 loop stored {got:?} | non-dominated DAGs stored {nd_results:?} | loop-header selections stored {header_results:?} | shared loop exits stored {exit_results:?} | two-successor loop exits stored {two_results:?} | synthetic-loop ladder stored {ladder_results:?} | synthetic selection merges stored {sel_results:?} | selection arm loop to merge stored {nested_results:?} | selection arm loop inside arm stored {arm_loop_results:?} | nested selection merges stored {chained_results:?} | virtual-exit selection stored {virt_results:?} | ladder-entry selection merge stored {le_results:?} | nested multi-exit in ladder step stored {p1_results:?} | dispatch carried body value stored {p2a_results:?} | multi-target ladder dispatch stored {p2b_results:?} | sibling dispatches shared join stored {p2c_results:?} | direct arm ladder in selection_x stored {arm_ladder_results:?} | ordinary-loop arm ladder in selection_x stored {ord_arm_results:?} | S1 non-dominated stored {s1_results:?} | S2 synthetic loop stored {s2_results:?} | S3 split header stored {s3_results:?} | S4 early-return frontier stored {s4_results:?} | S5 multi-exit ladder stored {s5_v1_results:?} | S5 carried join stored {s5_v3_results:?} | SW-C1 far jumps stored {far_jump_results:?} | SW-C3 rodata switch stored {switch_rodata_results:?} | SW-C3 sled switch stored {switch_sled_results:?} | CFG-1 multi-latch stored {multi_latch_results:?} | CFG-3 deferred header stored {deferred_hdr_results:?} | CFG-3 shared bare end stored {shared_end_results:?} | timeline value {value}",
        context.name
    );

    shared_end_pipeline.destroy(device);
    deferred_hdr_pipeline.destroy(device);
    s5_v3_pipeline.destroy(device);
    s5_v1_pipeline.destroy(device);
    multi_latch_pipeline.destroy(device);
    switch_sled_pipeline.destroy(device);
    switch_rodata_pipeline.destroy(device);
    far_jump_pipeline.destroy(device);
    s4_pipeline.destroy(device);
    s3_pipeline.destroy(device);
    s2_pipeline.destroy(device);
    s1_pipeline.destroy(device);
    ord_arm_pipeline.destroy(device);
    arm_ladder_pipeline.destroy(device);
    p2c_pipeline.destroy(device);
    p2b_pipeline.destroy(device);
    p2a_pipeline.destroy(device);
    p1_pipeline.destroy(device);
    le_pipeline.destroy(device);
    virt_pipeline.destroy(device);
    chained_pipeline.destroy(device);
    arm_loop_pipeline.destroy(device);
    nested_pipeline.destroy(device);
    sel_pipeline.destroy(device);
    ladder_pipeline.destroy(device);
    two_pipeline.destroy(device);
    exit_pipeline.destroy(device);
    header_pipeline.destroy(device);
    nd_pipeline.destroy(device);
    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    run_quad_wqm(context, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

/// #449: Wave32 quad-only Compute (`v_cmp` -> `s_wqm_b32` -> `v_cndmask`) with
/// `required_subgroup_size == None`.
fn run_quad_wqm(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    let compute_quads = context
        .features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && context
            .features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::QUAD);
    if !compute_quads {
        println!(
            "device: {} | quad-only s_wqm_b32 SKIPPED: compute QUAD subgroup operations unavailable",
            context.name
        );
        return Ok(());
    }
    let words: [u32; 8] = [
        0x7D84_0081, // v_cmp_eq_u32 vcc_lo, 1, v0 (lane 1)
        0xBE84_096A, // s_wqm_b32 s4, vcc_lo -> quad 0 (lanes 0..3)
        0xD501_0001, // v_cndmask_b32 v1, 0, 1, s4
        (4 << 18) | (129 << 9) | 128,
        0x3400_0082, // v0 = v0 << 2
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 256)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("branches quad wqm: v0 is not an input"))?;
    let io = gfx10_spv::io::Io {
        inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [8, 1, 1])?;
    if spirv.required_subgroup_size.is_some() {
        return Err(anyhow!(
            "branches quad wqm: expected required_subgroup_size == None, got {:?}",
            spirv.required_subgroup_size
        ));
    }
    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        8,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;
    let size = 32u64;
    let zeros =
        allocator.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    unsafe { zeros.allocation.write(&[0u8; 32]) }
        .ok_or_else(|| anyhow!("quad wqm zero buffer is not mapped"))?;

    let device = &context.device;
    let mut push = [0u8; 8];
    push[0..4].copy_from_slice(&(target.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((target.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            zeros.buffer,
            target.buffer,
            &[vk::BufferCopy::default().size(size)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            )]),
        );
    }
    pipeline.bind_only(device, cmd, &push)?;
    unsafe {
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )]),
        );
        device.cmd_copy_buffer(
            cmd,
            target.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(size)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }
    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;
    let bytes = unsafe { readback.allocation.read(size as usize) }
        .ok_or_else(|| anyhow!("quad wqm readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    let expected = vec![1, 1, 1, 1, 0, 0, 0, 0];
    if got != expected {
        return Err(anyhow!(
            "quad-only s_wqm_b32 produced {got:?}, expected {expected:?}"
        ));
    }
    println!(
        "device: {} | quad-only s_wqm_b32 stored {got:?} | timeline value {value}",
        context.name
    );
    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

/// Zero the two-dword target, run `pipeline` once with `s0`/`s1` and the
/// target's address as its push constants, and read the target back. Also
/// returns the frame's timeline value.
fn dispatch(
    context: &Context,
    frames: &mut Frames,
    pipeline: &ComputePipeline,
    [zeros, target, readback]: [&Buffer; 3],
    [s0, s1]: [u32; 2],
) -> Result<(Vec<u32>, u64)> {
    let device = &context.device;
    let mut push = [0u8; 16];
    push[0..4].copy_from_slice(&s0.to_ne_bytes());
    push[4..8].copy_from_slice(&s1.to_ne_bytes());
    push[8..12].copy_from_slice(&(target.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((target.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            )]),
        );
        device.cmd_copy_buffer(
            cmd,
            zeros.buffer,
            target.buffer,
            &[vk::BufferCopy::default().size(8)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            )]),
        );
    }
    pipeline.bind_only(device, cmd, &push)?;
    unsafe {
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )]),
        );
        device.cmd_copy_buffer(
            cmd,
            target.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(8)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }
    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;
    let bytes = unsafe { readback.allocation.read(8) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    Ok((got, value))
}

fn build_pipeline(
    context: &Context,
    words: &[u32],
    io: &gfx10_spv::io::Io,
) -> Result<ComputePipeline> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 256)?;
    let spirv = gfx10_spv::spirv::emit_compute(&program, io, 4, [1, 1, 1])?;
    ComputePipeline::new(
        context,
        None,
        &spirv.words,
        16,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )
}

fn run_cases(
    context: &Context,
    frames: &mut Frames,
    pipeline: &ComputePipeline,
    buffers: [&Buffer; 3],
    cases: &[(u32, u32, [u32; 2])],
    label: &str,
) -> Result<Vec<Vec<u32>>> {
    let mut results = Vec::with_capacity(cases.len());
    for &(s0, s1, expected) in cases {
        let (got, _) = dispatch(context, frames, pipeline, buffers, [s0, s1])?;
        if got != expected {
            return Err(anyhow!(
                "{label} ({s0}, {s1}) produced {got:?}, expected {expected:?}"
            ));
        }
        results.push(got);
    }
    Ok(results)
}
