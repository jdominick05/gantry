//! Device-free checks of `VkHost`'s global barriers (#189, RFC 0010 sections
//! 4.2-4.6): every mapped stage and access bit, `FULL`, empty and no-op
//! slices, each refusal row in order, and the list-kind row. The device proof
//! is `resources --vkhost`.

use ash::vk;
use gantry_host_api::command::CommandListKind;
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::{GpuError, GpuResult};

use super::execution::{plan, plan_with, Dependency, ACCESSES, STAGES};

type Stage = vk::PipelineStageFlags2;
type Access = vk::AccessFlags2;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

const GRAPHICS: CommandListKind = CommandListKind::Graphics;
const COMPUTE: CommandListKind = CommandListKind::Compute;
const COPY: CommandListKind = CommandListKind::Copy;

/// The one dependency `barrier` plans to on a graphics list.
fn one(barrier: GlobalBarrier) -> Dependency {
    let planned = plan(GRAPHICS, false, &[barrier]).unwrap();
    assert_eq!(planned.len(), 1, "{barrier:?} plans to one dependency");
    planned[0]
}

/// A barrier whose two sides are the same stages and access.
fn both(stages: SyncStages, access: MemoryAccess) -> GlobalBarrier {
    GlobalBarrier::new(stages, access, stages, access)
}

/// Every stage bit with the Vulkan stages RFC 0010 section 4.6 names, written
/// out again here rather than read from the table under test.
fn stage_rows() -> [(SyncStages, Stage); 9] {
    [
        (SyncStages::INDIRECT, Stage::DRAW_INDIRECT),
        (SyncStages::INDEX_INPUT, Stage::INDEX_INPUT),
        (
            SyncStages::VERTEX_SHADING,
            Stage::VERTEX_ATTRIBUTE_INPUT | Stage::PRE_RASTERIZATION_SHADERS,
        ),
        (SyncStages::PIXEL_SHADING, Stage::FRAGMENT_SHADER),
        (
            SyncStages::DEPTH_STENCIL,
            Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
        ),
        (SyncStages::RENDER_TARGET, Stage::COLOR_ATTACHMENT_OUTPUT),
        (SyncStages::COMPUTE_SHADING, Stage::COMPUTE_SHADER),
        (SyncStages::COPY, Stage::ALL_TRANSFER),
        (SyncStages::ALL, Stage::ALL_COMMANDS),
    ]
}

/// Every access bit, likewise from section 4.6.
fn access_rows() -> [(MemoryAccess, Access); 14] {
    [
        (MemoryAccess::INDIRECT_READ, Access::INDIRECT_COMMAND_READ),
        (MemoryAccess::INDEX_READ, Access::INDEX_READ),
        (MemoryAccess::VERTEX_READ, Access::VERTEX_ATTRIBUTE_READ),
        (
            MemoryAccess::CONSTANT_READ,
            Access::UNIFORM_READ | Access::SHADER_STORAGE_READ,
        ),
        (
            MemoryAccess::SHADER_READ,
            Access::SHADER_SAMPLED_READ | Access::SHADER_STORAGE_READ,
        ),
        (MemoryAccess::SHADER_WRITE, Access::SHADER_STORAGE_WRITE),
        (
            MemoryAccess::RENDER_TARGET_READ,
            Access::COLOR_ATTACHMENT_READ,
        ),
        (
            MemoryAccess::RENDER_TARGET_WRITE,
            Access::COLOR_ATTACHMENT_WRITE,
        ),
        (
            MemoryAccess::DEPTH_STENCIL_READ,
            Access::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        (
            MemoryAccess::DEPTH_STENCIL_WRITE,
            Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        (MemoryAccess::COPY_READ, Access::TRANSFER_READ),
        (MemoryAccess::COPY_WRITE, Access::TRANSFER_WRITE),
        (MemoryAccess::ANY_READ, Access::MEMORY_READ),
        (MemoryAccess::ANY_WRITE, Access::MEMORY_WRITE),
    ]
}

#[test]
fn every_stage_bit_maps_through_the_table_on_both_sides() {
    for (bit, expected) in stage_rows() {
        // The stage alone as `before` and as `after`, with no access.
        let before = one(GlobalBarrier::new(
            bit,
            MemoryAccess::NONE,
            SyncStages::ALL,
            MemoryAccess::NONE,
        ));
        assert_eq!(before.src_stage, expected, "before {bit:?}");
        assert_eq!(before.dst_stage, Stage::ALL_COMMANDS);
        let after = one(GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::NONE,
            bit,
            MemoryAccess::NONE,
        ));
        assert_eq!(after.src_stage, Stage::ALL_COMMANDS);
        assert_eq!(after.dst_stage, expected, "after {bit:?}");
    }
}

#[test]
fn every_access_bit_maps_through_the_table_on_both_sides() {
    for (bit, expected) in access_rows() {
        // `ALL` performs every access, so only the access mapping is under
        // test.
        let before = one(GlobalBarrier::new(
            SyncStages::ALL,
            bit,
            SyncStages::ALL,
            MemoryAccess::NONE,
        ));
        assert_eq!(before.src_access, expected, "before {bit:?}");
        assert_eq!(before.dst_access, Access::NONE);
        let after = one(GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::NONE,
            SyncStages::ALL,
            bit,
        ));
        assert_eq!(after.src_access, Access::NONE);
        assert_eq!(after.dst_access, expected, "after {bit:?}");
    }
}

#[test]
fn the_tables_hold_the_rows_of_section_4_6_and_every_bit_once() {
    assert_eq!(STAGES.to_vec(), stage_rows().to_vec());
    assert_eq!(ACCESSES.to_vec(), access_rows().to_vec());
    // Every defined bit is a row: the union of the rows is the 9 stage bits
    // and the 14 access bits, each used once, so a bit added to the neutral
    // type without a row fails `a_bit_with_no_row_is_refused` below instead of
    // being dropped.
    let stages = STAGES
        .iter()
        .fold(0, |bits, (stage, _)| bits | stage.bits());
    assert_eq!(stages, (1 << 9) - 1);
    assert_eq!(
        STAGES
            .iter()
            .map(|(stage, _)| stage.bits().count_ones())
            .sum::<u32>(),
        9
    );
    let accesses = ACCESSES
        .iter()
        .fold(0, |bits, (access, _)| bits | access.bits());
    assert_eq!(accesses, (1 << 14) - 1);
    assert_eq!(
        ACCESSES
            .iter()
            .map(|(access, _)| access.bits().count_ones())
            .sum::<u32>(),
        14
    );
}

#[test]
fn a_mask_is_the_or_of_its_bits_rows() {
    let stages = SyncStages::COMPUTE_SHADING | SyncStages::COPY | SyncStages::INDIRECT;
    let access = MemoryAccess::SHADER_WRITE | MemoryAccess::COPY_WRITE;
    let planned = one(GlobalBarrier::new(stages, access, stages, access));
    let stage_mask = Stage::COMPUTE_SHADER | Stage::ALL_TRANSFER | Stage::DRAW_INDIRECT;
    let access_mask = Access::SHADER_STORAGE_WRITE | Access::TRANSFER_WRITE;
    assert_eq!(
        planned,
        Dependency {
            src_stage: stage_mask,
            src_access: access_mask,
            dst_stage: stage_mask,
            dst_access: access_mask,
        }
    );
}

#[test]
fn the_pipeline_sync_is_one_all_commands_memory_barrier() {
    let expected = Dependency {
        src_stage: Stage::ALL_COMMANDS,
        src_access: Access::MEMORY_WRITE,
        dst_stage: Stage::ALL_COMMANDS,
        dst_access: Access::MEMORY_READ | Access::MEMORY_WRITE,
    };
    for kind in [GRAPHICS, COMPUTE, COPY] {
        assert_eq!(
            plan(kind, false, &[GlobalBarrier::FULL]),
            Ok(vec![expected])
        );
    }
}

#[test]
fn the_v6a_readback_barriers_map_to_the_scopes_they_order() {
    // Section 9.2: a dispatch's write to a copy's read ...
    let uav_to_copy = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(
        plan(COMPUTE, false, &[uav_to_copy]),
        Ok(vec![Dependency {
            src_stage: Stage::COMPUTE_SHADER,
            src_access: Access::SHADER_STORAGE_WRITE,
            dst_stage: Stage::ALL_TRANSFER,
            dst_access: Access::TRANSFER_READ,
        }])
    );
    // ... and a copy's write to a dispatch's read.
    let copy_to_srv = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ,
    );
    assert_eq!(
        plan(COMPUTE, false, &[copy_to_srv]),
        Ok(vec![Dependency {
            src_stage: Stage::ALL_TRANSFER,
            src_access: Access::TRANSFER_WRITE,
            dst_stage: Stage::COMPUTE_SHADER,
            dst_access: Access::SHADER_SAMPLED_READ | Access::SHADER_STORAGE_READ,
        }])
    );
}

#[test]
fn a_read_in_before_access_is_accepted_and_maps_like_any_bit() {
    // Section 4.2: a read adds nothing beyond the execution dependency, and
    // is accepted.
    let barrier = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(
        one(barrier).src_access,
        Access::SHADER_SAMPLED_READ | Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE
    );
}

#[test]
fn an_empty_slice_and_a_slice_of_no_ops_record_nothing() {
    for kind in [GRAPHICS, COMPUTE, COPY] {
        assert_eq!(plan(kind, false, &[]), Ok(vec![]));
        // `NONE` on either side, with no access, orders nothing.
        let before_none = GlobalBarrier::new(
            SyncStages::NONE,
            MemoryAccess::NONE,
            SyncStages::ALL,
            MemoryAccess::ANY_READ,
        );
        let after_none = GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::ANY_WRITE,
            SyncStages::NONE,
            MemoryAccess::NONE,
        );
        let neither = GlobalBarrier::new(
            SyncStages::NONE,
            MemoryAccess::NONE,
            SyncStages::NONE,
            MemoryAccess::NONE,
        );
        assert!(before_none.is_noop() && after_none.is_noop() && neither.is_noop());
        assert_eq!(plan(kind, false, &[before_none]), Ok(vec![]));
        assert_eq!(plan(kind, false, &[after_none]), Ok(vec![]));
        assert_eq!(
            plan(kind, false, &[before_none, after_none, neither]),
            Ok(vec![])
        );
    }
}

#[test]
fn a_no_op_is_skipped_and_the_rest_keep_their_order() {
    let first = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ,
    );
    let skipped = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::NONE,
        SyncStages::COPY,
        MemoryAccess::NONE,
    );
    let last = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
        SyncStages::ALL,
        MemoryAccess::ANY_READ,
    );
    let planned = plan(COMPUTE, false, &[first, skipped, last, GlobalBarrier::FULL]).unwrap();
    assert_eq!(
        planned,
        [one(first), one(last), one(GlobalBarrier::FULL)],
        "one dependency per element that orders something"
    );
}

#[test]
fn a_no_op_is_still_checked() {
    // `is_noop` only skips an element `check` accepted: an access with no
    // stage on its side is row 6 whatever the other side is.
    let barrier = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::SHADER_WRITE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    assert!(barrier.is_noop());
    assert_eq!(
        plan(GRAPHICS, false, &[barrier]),
        invalid("global barrier access outside its stages")
    );
    // Row 5 on a no-op: a graphics stage on a copy list.
    let stage = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING,
        MemoryAccess::NONE,
        SyncStages::NONE,
        MemoryAccess::NONE,
    );
    assert!(stage.is_noop());
    assert_eq!(
        plan(COPY, false, &[stage]),
        invalid("command list kind does not allow this")
    );
}

#[test]
fn a_non_empty_slice_inside_a_pass_is_refused_and_an_empty_one_is_not() {
    let words = "barrier inside a render pass";
    for kind in [GRAPHICS, COMPUTE, COPY] {
        assert_eq!(plan(kind, true, &[]), Ok(vec![]));
        assert_eq!(plan(kind, true, &[GlobalBarrier::FULL]), unsupported(words));
    }
    // Section 4.5 row 3 says "non-empty slice": a slice of no-ops is
    // non-empty, so it is refused too, as `barriers` refuses a non-empty
    // batch.
    let noop = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::NONE,
        SyncStages::NONE,
        MemoryAccess::NONE,
    );
    assert_eq!(plan(GRAPHICS, true, &[noop]), unsupported(words));
}

/// The stage and access tables with `without` taken out, to model a bit the
/// host does not map: the neutral types cannot name a bit this host has not
/// seen, so the tables stand in for one.
fn tables_without(
    stage: SyncStages,
    access: MemoryAccess,
) -> (Vec<(SyncStages, Stage)>, Vec<(MemoryAccess, Access)>) {
    (
        STAGES
            .iter()
            .copied()
            .filter(|(bit, _)| *bit != stage)
            .collect(),
        ACCESSES
            .iter()
            .copied()
            .filter(|(bit, _)| *bit != access)
            .collect(),
    )
}

#[test]
fn a_bit_with_no_row_is_refused() {
    let words = "global barrier scope";
    let (stages, accesses) = tables_without(SyncStages::COPY, MemoryAccess::COPY_READ);
    let run = |barrier| plan_with(&stages, &accesses, GRAPHICS, false, &[barrier]);
    // The mapped bits still plan.
    assert!(run(GlobalBarrier::FULL).is_ok());
    // Each of the four fields, alone or inside a union, is refused, never
    // dropped.
    let copy = SyncStages::COPY | SyncStages::COMPUTE_SHADING;
    let read = MemoryAccess::COPY_READ | MemoryAccess::SHADER_WRITE;
    let ok = (SyncStages::ALL, MemoryAccess::NONE);
    for barrier in [
        GlobalBarrier::new(copy, MemoryAccess::NONE, ok.0, ok.1),
        GlobalBarrier::new(ok.0, MemoryAccess::NONE, copy, MemoryAccess::NONE),
        GlobalBarrier::new(ok.0, read, ok.0, ok.1),
        GlobalBarrier::new(ok.0, ok.1, ok.0, read),
    ] {
        assert_eq!(run(barrier), unsupported(words), "{barrier:?}");
    }
}

#[test]
fn an_unmapped_bit_is_row_4_and_beats_rows_5_and_6_over_the_whole_slice() {
    let (stages, accesses) = tables_without(SyncStages::COPY, MemoryAccess::COPY_READ);
    let run = |kind, in_pass, barriers: &[GlobalBarrier]| {
        plan_with(&stages, &accesses, kind, in_pass, barriers)
    };
    let unmapped = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::NONE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    // Row 5 on the same element (a pixel stage on a copy list) and row 6 on
    // an earlier one: the unmapped bit is answered first.
    let wrong_kind = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING | SyncStages::COPY,
        MemoryAccess::NONE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    let outside = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::SHADER_WRITE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    assert_eq!(
        run(COPY, false, &[wrong_kind]),
        unsupported("global barrier scope")
    );
    assert_eq!(
        run(COPY, false, &[outside, GlobalBarrier::FULL, unmapped]),
        unsupported("global barrier scope")
    );
    // Row 3 comes before row 4.
    assert_eq!(
        run(COPY, true, &[unmapped]),
        unsupported("barrier inside a render pass")
    );
    // An empty slice has nothing to map.
    assert_eq!(run(COPY, false, &[]), Ok(vec![]));
}

#[test]
fn the_list_kind_row_names_the_stages_a_kind_cannot_run() {
    let words = "command list kind does not allow this";
    let sides: [fn(SyncStages) -> GlobalBarrier; 2] = [
        |stages| {
            GlobalBarrier::new(
                stages,
                MemoryAccess::NONE,
                SyncStages::ALL,
                MemoryAccess::NONE,
            )
        },
        |stages| {
            GlobalBarrier::new(
                SyncStages::ALL,
                MemoryAccess::NONE,
                stages,
                MemoryAccess::NONE,
            )
        },
    ];
    let allowed_on_compute = [
        SyncStages::INDIRECT,
        SyncStages::COMPUTE_SHADING,
        SyncStages::COPY,
        SyncStages::ALL,
    ];
    let graphics_only = [
        SyncStages::INDEX_INPUT,
        SyncStages::VERTEX_SHADING,
        SyncStages::PIXEL_SHADING,
        SyncStages::DEPTH_STENCIL,
        SyncStages::RENDER_TARGET,
    ];
    for (bit, _) in STAGES {
        let on_compute = allowed_on_compute.contains(&bit);
        let on_copy = bit == SyncStages::COPY || bit == SyncStages::ALL;
        assert_eq!(graphics_only.contains(&bit), !on_compute);
        for make in sides {
            assert!(plan(GRAPHICS, false, &[make(bit)]).is_ok(), "{bit:?}");
            assert_eq!(
                plan(COMPUTE, false, &[make(bit)]).is_ok(),
                on_compute,
                "{bit:?} on a compute list"
            );
            assert_eq!(
                plan(COPY, false, &[make(bit)]).is_ok(),
                on_copy,
                "{bit:?} on a copy list"
            );
        }
    }
    // The V6a refusal row: a compute stage on a copy list.
    assert_eq!(
        plan(
            COPY,
            false,
            &[GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_WRITE,
                SyncStages::COPY,
                MemoryAccess::COPY_READ,
            )]
        ),
        invalid(words)
    );
    // The kind row names the stage before the access row sees its access.
    let both_wrong = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING,
        MemoryAccess::COPY_READ,
        SyncStages::COPY,
        MemoryAccess::NONE,
    );
    assert_eq!(plan(COMPUTE, false, &[both_wrong]), invalid(words));
    assert_eq!(
        plan(GRAPHICS, false, &[both_wrong]),
        invalid("global barrier access outside its stages")
    );
}

#[test]
fn an_access_outside_its_sides_stages_is_row_6() {
    let words = "global barrier access outside its stages";
    // The V6a refusal row: a copy read on a compute-only `after`.
    let copy_read_on_compute = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(
        plan(COMPUTE, false, &[copy_read_on_compute]),
        invalid(words)
    );
    // The same on `before`.
    let on_before = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::SHADER_WRITE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    assert_eq!(plan(COMPUTE, false, &[on_before]), invalid(words));
    // `ALL` performs every access; `NONE` performs none.
    assert!(plan(
        GRAPHICS,
        false,
        &[both(SyncStages::ALL, MemoryAccess::INDEX_READ)]
    )
    .is_ok());
    assert_eq!(
        plan(
            GRAPHICS,
            false,
            &[
                GlobalBarrier::new(
                    SyncStages::NONE,
                    MemoryAccess::NONE,
                    SyncStages::ALL,
                    MemoryAccess::NONE
                ),
                both(SyncStages::NONE, MemoryAccess::ANY_READ)
            ]
        ),
        invalid(words)
    );
}

#[test]
fn the_refusals_are_answered_in_the_order_of_section_4_5() {
    // Row 3 before rows 4-6: every one of them is also true here.
    let everything_wrong = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING,
        MemoryAccess::COPY_READ,
        SyncStages::NONE,
        MemoryAccess::NONE,
    );
    assert_eq!(
        plan(COPY, true, &[everything_wrong]),
        unsupported("barrier inside a render pass")
    );
    // Row 5 before row 6.
    assert_eq!(
        plan(COPY, false, &[everything_wrong]),
        invalid("command list kind does not allow this")
    );
    // Row 6 once the kind allows every stage.
    assert_eq!(
        plan(GRAPHICS, false, &[everything_wrong]),
        invalid("global barrier access outside its stages")
    );
    // Rows 5 and 6 are `GlobalBarrier::check` run on each element in order,
    // so the first element that fails names its row.
    let wrong_kind = GlobalBarrier::new(
        SyncStages::PIXEL_SHADING,
        MemoryAccess::NONE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    let outside = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::SHADER_WRITE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    assert_eq!(
        plan(COPY, false, &[outside, wrong_kind]),
        invalid("global barrier access outside its stages")
    );
    assert_eq!(
        plan(COPY, false, &[wrong_kind, outside]),
        invalid("command list kind does not allow this")
    );
}

/// What Vulkan lets each access bit pair with: the stage bits that support it
/// (the spec's table of supported access types), with `ALL_COMMANDS`.
fn supporting(access: Access) -> Stage {
    let shaders = Stage::PRE_RASTERIZATION_SHADERS | Stage::FRAGMENT_SHADER | Stage::COMPUTE_SHADER;
    match access {
        Access::INDIRECT_COMMAND_READ => Stage::DRAW_INDIRECT,
        Access::INDEX_READ => Stage::INDEX_INPUT,
        Access::VERTEX_ATTRIBUTE_READ => Stage::VERTEX_ATTRIBUTE_INPUT,
        Access::UNIFORM_READ
        | Access::SHADER_SAMPLED_READ
        | Access::SHADER_STORAGE_READ
        | Access::SHADER_STORAGE_WRITE => shaders,
        Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE => {
            Stage::COLOR_ATTACHMENT_OUTPUT
        }
        Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE => {
            Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS
        }
        Access::TRANSFER_READ | Access::TRANSFER_WRITE => Stage::ALL_TRANSFER,
        Access::MEMORY_READ | Access::MEMORY_WRITE => Stage::from_raw(u64::MAX),
        other => panic!("{other:?} is not a mapped access"),
    }
}

#[test]
fn an_accepted_barrier_never_names_an_access_its_stage_mask_lacks() {
    // The point of row 6: a barrier the neutral check accepts is one the
    // validation layer accepts, because every Vulkan access bit has a
    // supporting stage in its own mask. Checked on every single stage and
    // pair of stages against every single access, on both sides.
    let singles: Vec<SyncStages> = STAGES.iter().map(|(bit, _)| *bit).collect();
    let mut sets = singles.clone();
    for (i, a) in singles.iter().enumerate() {
        sets.extend(singles[i + 1..].iter().map(|b| *a | *b));
    }
    let mut accepted = 0;
    for stages in &sets {
        for (access, _) in ACCESSES {
            for barrier in [
                GlobalBarrier::new(*stages, access, SyncStages::ALL, MemoryAccess::NONE),
                GlobalBarrier::new(SyncStages::ALL, MemoryAccess::NONE, *stages, access),
            ] {
                let Ok(planned) = plan(GRAPHICS, false, &[barrier]) else {
                    continue;
                };
                accepted += 1;
                let dependency = planned[0];
                for (stage_mask, access_mask) in [
                    (dependency.src_stage, dependency.src_access),
                    (dependency.dst_stage, dependency.dst_access),
                ] {
                    for bit in 0..64 {
                        let one = Access::from_raw(1 << bit);
                        if access_mask.contains(one) {
                            assert!(
                                stage_mask.as_raw() & supporting(one).as_raw() != 0
                                    || stage_mask.contains(Stage::ALL_COMMANDS),
                                "{barrier:?} records {one:?} without a stage that supports it"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(accepted > 100, "the sweep ran: {accepted}");
}
