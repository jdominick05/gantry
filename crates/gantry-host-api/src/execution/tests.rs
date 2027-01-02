//! Unit tests for the RFC 0010 argument types.

use super::*;

const STAGES: [(&str, SyncStages); 9] = [
    ("INDIRECT", SyncStages::INDIRECT),
    ("INDEX_INPUT", SyncStages::INDEX_INPUT),
    ("VERTEX_SHADING", SyncStages::VERTEX_SHADING),
    ("PIXEL_SHADING", SyncStages::PIXEL_SHADING),
    ("DEPTH_STENCIL", SyncStages::DEPTH_STENCIL),
    ("RENDER_TARGET", SyncStages::RENDER_TARGET),
    ("COMPUTE_SHADING", SyncStages::COMPUTE_SHADING),
    ("COPY", SyncStages::COPY),
    ("ALL", SyncStages::ALL),
];

const ACCESSES: [(&str, MemoryAccess); 14] = [
    ("INDIRECT_READ", MemoryAccess::INDIRECT_READ),
    ("INDEX_READ", MemoryAccess::INDEX_READ),
    ("VERTEX_READ", MemoryAccess::VERTEX_READ),
    ("CONSTANT_READ", MemoryAccess::CONSTANT_READ),
    ("SHADER_READ", MemoryAccess::SHADER_READ),
    ("SHADER_WRITE", MemoryAccess::SHADER_WRITE),
    ("RENDER_TARGET_READ", MemoryAccess::RENDER_TARGET_READ),
    ("RENDER_TARGET_WRITE", MemoryAccess::RENDER_TARGET_WRITE),
    ("DEPTH_STENCIL_READ", MemoryAccess::DEPTH_STENCIL_READ),
    ("DEPTH_STENCIL_WRITE", MemoryAccess::DEPTH_STENCIL_WRITE),
    ("COPY_READ", MemoryAccess::COPY_READ),
    ("COPY_WRITE", MemoryAccess::COPY_WRITE),
    ("ANY_READ", MemoryAccess::ANY_READ),
    ("ANY_WRITE", MemoryAccess::ANY_WRITE),
];

const KIND_REFUSAL: GpuError = GpuError::InvalidArgument("command list kind does not allow this");
const ACCESS_REFUSAL: GpuError =
    GpuError::InvalidArgument("global barrier access outside its stages");

#[test]
fn stage_bits_are_distinct_single_bits() {
    let mut seen = 0u32;
    for (name, stage) in STAGES {
        assert_eq!(stage.bits().count_ones(), 1, "{name}");
        assert_eq!(seen & stage.bits(), 0, "{name} repeats a bit");
        seen |= stage.bits();
    }
    // `ALL` is its own bit, not the union of the others.
    assert!(!SyncStages::ALL.contains(SyncStages::COPY));
    assert!(
        !SyncStages::COPY
            .union(SyncStages::INDIRECT)
            .contains(SyncStages::ALL)
    );
    assert_eq!(seen, SyncStages::EVERY.bits());
}

#[test]
fn access_bits_are_distinct_single_bits() {
    let mut seen = 0u32;
    for (name, access) in ACCESSES {
        assert_eq!(access.bits().count_ones(), 1, "{name}");
        assert_eq!(seen & access.bits(), 0, "{name} repeats a bit");
        seen |= access.bits();
    }
    // `ANY_READ` and `ANY_WRITE` are their own bits.
    assert!(!MemoryAccess::ANY_READ.contains(MemoryAccess::SHADER_READ));
    assert!(!MemoryAccess::ANY_WRITE.contains(MemoryAccess::COPY_WRITE));
}

#[test]
fn the_bit_sets_union_contain_and_report_empty() {
    assert!(SyncStages::NONE.is_empty());
    assert!(SyncStages::default().is_empty());
    assert_eq!(SyncStages::default(), SyncStages::NONE);
    assert_eq!(SyncStages::NONE.bits(), 0);
    assert!(!SyncStages::COPY.is_empty());

    let both = SyncStages::COPY | SyncStages::INDIRECT;
    assert_eq!(both, SyncStages::COPY.union(SyncStages::INDIRECT));
    assert_eq!(
        both.bits(),
        SyncStages::COPY.bits() | SyncStages::INDIRECT.bits()
    );
    assert!(both.contains(SyncStages::COPY));
    assert!(both.contains(SyncStages::INDIRECT));
    assert!(!both.contains(SyncStages::COMPUTE_SHADING));
    assert!(!SyncStages::COPY.contains(both));
    // Every set contains the empty set, and the empty set only itself.
    assert!(both.contains(SyncStages::NONE));
    assert!(SyncStages::NONE.contains(SyncStages::NONE));
    assert!(!SyncStages::NONE.contains(SyncStages::COPY));

    assert!(MemoryAccess::NONE.is_empty());
    assert!(MemoryAccess::default().is_empty());
    assert_eq!(MemoryAccess::default(), MemoryAccess::NONE);
    let reads = MemoryAccess::SHADER_READ | MemoryAccess::COPY_READ;
    assert_eq!(
        reads,
        MemoryAccess::SHADER_READ.union(MemoryAccess::COPY_READ)
    );
    assert!(reads.contains(MemoryAccess::SHADER_READ));
    assert!(!reads.contains(MemoryAccess::SHADER_WRITE));
    assert!(!reads.is_empty());
    assert!(reads.contains(MemoryAccess::NONE));
}

#[test]
fn full_is_every_write_to_every_access_across_all_commands() {
    let full = GlobalBarrier::FULL;
    assert_eq!(full.before, SyncStages::ALL);
    assert_eq!(full.before_access, MemoryAccess::ANY_WRITE);
    assert_eq!(full.after, SyncStages::ALL);
    assert_eq!(
        full.after_access,
        MemoryAccess::ANY_READ | MemoryAccess::ANY_WRITE
    );
    assert!(!full.is_noop());
    assert_eq!(
        GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::ANY_WRITE,
            SyncStages::ALL,
            MemoryAccess::ANY_READ | MemoryAccess::ANY_WRITE,
        ),
        full
    );
    // FULL is acceptable on every list kind.
    for kind in [
        CommandListKind::Graphics,
        CommandListKind::Compute,
        CommandListKind::Direct,
        CommandListKind::Copy,
    ] {
        assert_eq!(full.check(kind), Ok(()));
    }
}

#[test]
fn a_barrier_with_no_stage_on_a_side_is_a_noop() {
    let side = |stages| GlobalBarrier::new(stages, MemoryAccess::NONE, stages, MemoryAccess::NONE);
    assert!(side(SyncStages::NONE).is_noop());
    assert!(!side(SyncStages::COPY).is_noop());
    assert!(
        GlobalBarrier::new(
            SyncStages::NONE,
            MemoryAccess::NONE,
            SyncStages::COPY,
            MemoryAccess::NONE
        )
        .is_noop()
    );
    assert!(
        GlobalBarrier::new(
            SyncStages::COPY,
            MemoryAccess::NONE,
            SyncStages::NONE,
            MemoryAccess::NONE
        )
        .is_noop()
    );
}

#[test]
fn check_refuses_a_stage_the_list_kind_cannot_run() {
    let on =
        |before, after| GlobalBarrier::new(before, MemoryAccess::NONE, after, MemoryAccess::NONE);
    for (name, stage) in STAGES {
        let compute_ok = matches!(name, "INDIRECT" | "COMPUTE_SHADING" | "COPY" | "ALL");
        let copy_ok = matches!(name, "COPY" | "ALL");
        for (kind, ok) in [
            (CommandListKind::Graphics, true),
            (CommandListKind::Compute, compute_ok),
            (CommandListKind::Direct, true),
            (CommandListKind::Copy, copy_ok),
        ] {
            // A bad stage on either side is refused, with the same words.
            for barrier in [
                on(stage, SyncStages::ALL),
                on(SyncStages::ALL, stage),
                on(stage, stage),
            ] {
                let want = if ok { Ok(()) } else { Err(KIND_REFUSAL) };
                assert_eq!(barrier.check(kind), want, "{name} on {kind:?}");
            }
        }
    }
    // A mixed set is refused when any one of its stages is.
    let mixed = on(
        SyncStages::COPY | SyncStages::PIXEL_SHADING,
        SyncStages::COPY,
    );
    assert_eq!(mixed.check(CommandListKind::Copy), Err(KIND_REFUSAL));
    assert_eq!(mixed.check(CommandListKind::Graphics), Ok(()));
    // NONE runs on every kind.
    assert_eq!(
        on(SyncStages::NONE, SyncStages::NONE).check(CommandListKind::Copy),
        Ok(())
    );
}

/// The access table of RFC 0010 section 4.5, written out by name and
/// independent of `ACCESS_STAGES`.
fn performs(access: &str, stage: &str) -> bool {
    match access {
        "INDIRECT_READ" => matches!(stage, "INDIRECT" | "ALL"),
        "INDEX_READ" => matches!(stage, "INDEX_INPUT" | "ALL"),
        "VERTEX_READ" => matches!(stage, "VERTEX_SHADING" | "ALL"),
        "CONSTANT_READ" | "SHADER_READ" | "SHADER_WRITE" => matches!(
            stage,
            "VERTEX_SHADING" | "PIXEL_SHADING" | "COMPUTE_SHADING" | "ALL"
        ),
        "RENDER_TARGET_READ" | "RENDER_TARGET_WRITE" => {
            matches!(stage, "RENDER_TARGET" | "ALL")
        }
        "DEPTH_STENCIL_READ" | "DEPTH_STENCIL_WRITE" => {
            matches!(stage, "DEPTH_STENCIL" | "ALL")
        }
        "COPY_READ" | "COPY_WRITE" => matches!(stage, "COPY" | "ALL"),
        "ANY_READ" | "ANY_WRITE" => true,
        other => panic!("unknown access {other}"),
    }
}

#[test]
fn the_access_table_holds_for_every_access_against_every_stage_on_both_sides() {
    for (access_name, access) in ACCESSES {
        for (stage_name, stage) in STAGES {
            let want = if performs(access_name, stage_name) {
                Ok(())
            } else {
                Err(ACCESS_REFUSAL)
            };
            // The access on the `before` side, with a neutral `after`.
            let before = GlobalBarrier::new(stage, access, SyncStages::ALL, MemoryAccess::NONE);
            assert_eq!(
                before.check(CommandListKind::Graphics),
                want,
                "{access_name} before {stage_name}"
            );
            // And on the `after` side.
            let after = GlobalBarrier::new(SyncStages::ALL, MemoryAccess::NONE, stage, access);
            assert_eq!(
                after.check(CommandListKind::Graphics),
                want,
                "{access_name} after {stage_name}"
            );
        }
        // Any access with NONE stages on its side is refused, even though
        // the barrier is then a no-op.
        let before = GlobalBarrier::new(
            SyncStages::NONE,
            access,
            SyncStages::ALL,
            MemoryAccess::NONE,
        );
        assert_eq!(
            before.check(CommandListKind::Graphics),
            Err(ACCESS_REFUSAL),
            "{access_name} with no stage"
        );
    }
}

#[test]
fn an_access_is_allowed_by_any_one_of_several_stages_and_checked_per_bit() {
    // One performing stage among several is enough.
    let barrier = GlobalBarrier::new(
        SyncStages::COPY | SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(barrier.check(CommandListKind::Compute), Ok(()));
    // Every access bit in a set needs a performer: the shader write is
    // fine, the render target write is not.
    let barrier = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE | MemoryAccess::RENDER_TARGET_WRITE,
        SyncStages::ALL,
        MemoryAccess::NONE,
    );
    assert_eq!(
        barrier.check(CommandListKind::Graphics),
        Err(ACCESS_REFUSAL)
    );
    // Read accesses in `before_access` are accepted like any other.
    let barrier = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    assert_eq!(barrier.check(CommandListKind::Graphics), Ok(()));
}

#[test]
fn check_reports_the_list_kind_before_the_access() {
    // Both rows apply: a graphics stage on a copy list, and an access
    // outside its (empty) stages. The kind row comes first.
    let barrier = GlobalBarrier::new(
        SyncStages::NONE,
        MemoryAccess::SHADER_WRITE,
        SyncStages::PIXEL_SHADING,
        MemoryAccess::NONE,
    );
    assert_eq!(barrier.check(CommandListKind::Copy), Err(KIND_REFUSAL));
    assert_eq!(
        barrier.check(CommandListKind::Graphics),
        Err(ACCESS_REFUSAL)
    );
    // And with a bad `before` access but a bad `after` kind, still kind.
    let barrier = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::SHADER_WRITE,
        SyncStages::PIXEL_SHADING,
        MemoryAccess::NONE,
    );
    assert_eq!(barrier.check(CommandListKind::Compute), Err(KIND_REFUSAL));
}

#[test]
fn memory_values_have_their_width() {
    assert_eq!(MemoryValue::U32(0).bytes(), 4);
    assert_eq!(MemoryValue::U32(u32::MAX).bytes(), 4);
    assert_eq!(MemoryValue::U64(0).bytes(), 8);
    assert_eq!(MemoryValue::U64(u64::MAX).bytes(), 8);
    assert_ne!(MemoryValue::U32(1), MemoryValue::U64(1));
}

#[test]
fn copy_ranges_overlap_only_when_they_intersect() {
    // Adjacent, in either order: they touch but do not intersect.
    assert!(!MemoryCopy::new(0x1000, 0x1010, 0x10).overlaps());
    assert!(!MemoryCopy::new(0x1010, 0x1000, 0x10).overlaps());
    // One byte in, in either order.
    assert!(MemoryCopy::new(0x1000, 0x100f, 0x10).overlaps());
    assert!(MemoryCopy::new(0x100f, 0x1000, 0x10).overlaps());
    // Identical.
    assert!(MemoryCopy::new(0x1000, 0x1000, 1).overlaps());
    // Partly shifted, in either order.
    assert!(MemoryCopy::new(0x1000, 0x1004, 0x10).overlaps());
    assert!(MemoryCopy::new(0x1004, 0x1000, 0x10).overlaps());
    // Disjoint.
    assert!(!MemoryCopy::new(0, 0x100000, 0x1000).overlaps());
    // A zero-size copy overlaps nothing, even at the same address.
    assert!(!MemoryCopy::new(0x1000, 0x1000, 0).overlaps());
    assert!(!MemoryCopy::new(0x1000, 0x1001, 0).overlaps());
}

#[test]
fn copy_ranges_that_wrap_saturate_instead_of_overflowing() {
    // The end saturates at the top of the address space.
    assert!(MemoryCopy::new(u64::MAX - 1, u64::MAX - 1, 10).overlaps());
    assert!(MemoryCopy::new(u64::MAX - 8, u64::MAX - 1, u64::MAX).overlaps());
    assert!(MemoryCopy::new(0, u64::MAX - 1, u64::MAX).overlaps());
    // Disjoint ranges near the top do not.
    assert!(!MemoryCopy::new(u64::MAX - 0x20, u64::MAX - 0x10, 0x10).overlaps());
    // A range that wraps never reaches the bottom of the address space.
    assert!(!MemoryCopy::new(0, u64::MAX - 0x10, 0x10).overlaps());
    assert!(!MemoryCopy::new(u64::MAX, 0, 1).overlaps());
}

#[test]
fn writes_and_waits_build_with_const_constructors() {
    const WRITE: ValueWrite = ValueWrite::new(0x40, MemoryValue::U64(7));
    assert_eq!(WRITE.address, 0x40);
    assert_eq!(WRITE.value, MemoryValue::U64(7));

    const WAIT: ValueWait = ValueWait::new(0x80, MemoryValue::U32(5), WaitCompare::GreaterOrEqual);
    assert_eq!(WAIT.address, 0x80);
    assert_eq!(WAIT.mask, u64::from(u32::MAX));
    assert_eq!(
        ValueWait::new(0x80, MemoryValue::U64(5), WaitCompare::Equal).mask,
        u64::MAX
    );
    const MASKED: ValueWait = WAIT.with_mask(0xff);
    assert_eq!(MASKED.mask, 0xff);
    assert_eq!(MASKED.address, WAIT.address);
    assert_eq!(MASKED.value, WAIT.value);
    assert_eq!(MASKED.compare, WAIT.compare);
}

const COMPARES: [WaitCompare; 6] = [
    WaitCompare::Equal,
    WaitCompare::NotEqual,
    WaitCompare::Less,
    WaitCompare::LessOrEqual,
    WaitCompare::Greater,
    WaitCompare::GreaterOrEqual,
];

/// The comparison written directly on the type, as the oracle for `holds`.
fn reference<T: PartialOrd>(compare: WaitCompare, memory: T, value: T) -> bool {
    match compare {
        WaitCompare::Equal => memory == value,
        WaitCompare::NotEqual => memory != value,
        WaitCompare::Less => memory < value,
        WaitCompare::LessOrEqual => memory <= value,
        WaitCompare::Greater => memory > value,
        WaitCompare::GreaterOrEqual => memory >= value,
    }
}

#[test]
fn holds_matches_the_unsigned_comparison_at_32_bits() {
    let values = [0u32, 1, 7, 0x8000_0000, u32::MAX - 1, u32::MAX];
    let masks = [u64::from(u32::MAX), 0xff, 0xffff_0000, 0x8000_0001, 0];
    for compare in COMPARES {
        for value in values {
            for memory in values {
                // Without a mask.
                let wait = ValueWait::new(0, MemoryValue::U32(value), compare);
                assert_eq!(
                    wait.holds(u64::from(memory)),
                    reference(compare, memory, value),
                    "{compare:?} {memory:#x} vs {value:#x}"
                );
                // With a mask, applied to the memory value only.
                for mask in masks {
                    let wait = wait.with_mask(mask);
                    let masked = memory & mask as u32;
                    assert_eq!(
                        wait.holds(u64::from(memory)),
                        reference(compare, masked, value),
                        "{compare:?} {memory:#x} & {mask:#x} vs {value:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn holds_matches_the_unsigned_comparison_at_64_bits() {
    let values = [
        0u64,
        1,
        7,
        u64::from(u32::MAX),
        1 << 32,
        1 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    let masks = [u64::MAX, 0xff, 0xffff_ffff_0000_0000, 1 << 63, 0];
    for compare in COMPARES {
        for value in values {
            for memory in values {
                let wait = ValueWait::new(0, MemoryValue::U64(value), compare);
                assert_eq!(
                    wait.holds(memory),
                    reference(compare, memory, value),
                    "{compare:?} {memory:#x} vs {value:#x}"
                );
                for mask in masks {
                    assert_eq!(
                        wait.with_mask(mask).holds(memory),
                        reference(compare, memory & mask, value),
                        "{compare:?} {memory:#x} & {mask:#x} vs {value:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_mask_applies_to_the_memory_value_not_the_reference() {
    // Memory 0x1234 masked to its low byte is 0x34. The reference 0x1234
    // is not masked, so equality fails; against 0x34 it holds.
    let against_memory =
        ValueWait::new(0, MemoryValue::U32(0x1234), WaitCompare::Equal).with_mask(0xff);
    assert!(!against_memory.holds(0x1234));
    let against_low = ValueWait::new(0, MemoryValue::U32(0x34), WaitCompare::Equal).with_mask(0xff);
    assert!(against_low.holds(0x1234));
    // A zero mask reads every value as 0.
    let zero = ValueWait::new(0, MemoryValue::U64(0), WaitCompare::Equal).with_mask(0);
    assert!(zero.holds(u64::MAX));
}

#[test]
fn a_32_bit_wait_compares_at_its_own_width() {
    // A 4-byte read zero-extends, so high bits are never part of the
    // comparison even if a caller passes a wider mask or value.
    let wait = ValueWait::new(0, MemoryValue::U32(0), WaitCompare::Equal).with_mask(u64::MAX);
    assert!(wait.holds(1 << 32));
    let wait = ValueWait::new(0, MemoryValue::U32(u32::MAX), WaitCompare::Equal);
    assert!(wait.holds(u64::from(u32::MAX)));
    assert!(wait.holds(u64::MAX));
    // The bounds of the width.
    let wait = ValueWait::new(0, MemoryValue::U32(0), WaitCompare::Greater);
    assert!(!wait.holds(0));
    assert!(wait.holds(u64::from(u32::MAX)));
    let wait = ValueWait::new(0, MemoryValue::U64(u64::MAX), WaitCompare::Less);
    assert!(wait.holds(u64::MAX - 1));
    assert!(!wait.holds(u64::MAX));
}
