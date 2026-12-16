//! Device-free unit tests for `VkHost` queries and timestamps (`queries.rs`).

use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{BufferDesc, BufferUsage};
use gantry_host_api::{BufferId, GpuError, QueryHeapId};

use super::commands::{Commands, Used};
use super::queries::{
    check_begin_query, check_end_query, check_heap_desc, check_reset, check_resolve,
    check_write_timestamp, ActiveQuery, Queries,
};

const QUERY_BASE: u64 = 0x1_0000_0000;

fn copy_dst_desc(size: u64) -> BufferDesc {
    BufferDesc::new(
        size,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::NONE
        },
    )
}

#[test]
fn query_heap_creation_gates_on_features_and_count() {
    assert_eq!(
        check_heap_desc(&QueryHeapDesc::new(QueryKind::Occlusion, 4), false, true),
        Err(GpuError::Unsupported("queries"))
    );
    assert_eq!(
        check_heap_desc(&QueryHeapDesc::new(QueryKind::Timestamp, 4), true, false),
        Err(GpuError::Unsupported("timestamps"))
    );
    assert_eq!(
        check_heap_desc(&QueryHeapDesc::new(QueryKind::Occlusion, 0), true, true),
        Err(GpuError::InvalidArgument("empty query heap"))
    );
    assert_eq!(
        check_heap_desc(&QueryHeapDesc::new(QueryKind::Timestamp, 0), true, true),
        Err(GpuError::InvalidArgument("empty query heap"))
    );
    assert!(check_heap_desc(&QueryHeapDesc::new(QueryKind::Occlusion, 1), true, false).is_ok());
    assert!(check_heap_desc(&QueryHeapDesc::new(QueryKind::Timestamp, 1), false, true).is_ok());
}

#[test]
fn query_heap_lifecycle_retires_in_flight_pools_and_invalidates_commands() {
    let mut queries = Queries::new();
    let a = queries.insert(QueryHeapDesc::new(QueryKind::Occlusion, 4), 10u32);
    let b = queries.insert(QueryHeapDesc::new(QueryKind::Timestamp, 8), 20u32);
    assert!(queries.is_live(a));
    assert!(queries.is_live(b));

    let mut commands = Commands::<&'static str, u32>::new();
    let list = commands.create_list("cmd", gantry_host_api::command::CommandListKind::Graphics);
    commands.begun(list, None);
    commands.uses(list, &[Used::QueryHeap(a)]);
    assert!(commands
        .recording(list, |u| match u {
            Used::QueryHeap(id) => queries.is_live(id),
            _ => true,
        })
        .is_ok());

    // Destroy `a` while submission 5 > completed 3 is in flight: retired, not returned yet.
    assert_eq!(queries.destroy(a, 5, 3), None);
    assert!(!queries.is_live(a));
    // Re-destroying `a` is a no-op.
    assert_eq!(queries.destroy(a, 5, 3), None);
    // Recording using `a` now fails with InvalidHandle.
    assert_eq!(
        commands.recording(list, |u| match u {
            Used::QueryHeap(id) => queries.is_live(id),
            _ => true,
        }),
        Err(GpuError::InvalidHandle)
    );
    assert!(queries.due(4).is_empty());
    assert_eq!(queries.due(5), vec![10]);

    // Destroying `b` when already idle releases immediately.
    assert_eq!(queries.destroy(b, 5, 5), Some(20));
    assert!(!queries.is_live(b));

    // Teardown drains live and retired pools.
    let c = queries.insert(QueryHeapDesc::new(QueryKind::Occlusion, 2), 30u32);
    assert_eq!(queries.destroy(c, 9, 5), None);
    let _d = queries.insert(QueryHeapDesc::new(QueryKind::Occlusion, 2), 40u32);
    let mut drained = queries.drain();
    drained.sort_unstable();
    assert_eq!(drained, vec![30, 40]);
}

#[test]
fn query_reset_begin_end_timestamp_and_resolve_enforce_rules() {
    let mut queries = Queries::new();
    let occ = queries.insert(QueryHeapDesc::new(QueryKind::Occlusion, 4), 1u32);
    let ts = queries.insert(QueryHeapDesc::new(QueryKind::Timestamp, 4), 2u32);
    let dead = queries.insert(QueryHeapDesc::new(QueryKind::Occlusion, 2), 3u32);
    queries.destroy(dead, 0, 0);

    // Feature gates when disabled.
    assert_eq!(
        check_reset(
            &queries,
            false,
            false,
            false,
            None,
            QueryRange::new(occ, 0, 1)
        ),
        Err(GpuError::Unsupported("queries"))
    );
    assert_eq!(
        check_begin_query(&queries, false, None, false, occ, 0),
        Err(GpuError::Unsupported("queries"))
    );
    assert_eq!(
        check_end_query(&queries, false, None, false, occ, 0),
        Err(GpuError::Unsupported("queries"))
    );
    assert_eq!(
        check_write_timestamp(&queries, false, ts, 0),
        Err(GpuError::Unsupported("timestamps"))
    );

    // Reset rules: outside pass, bounds, zero-count no-op, active-query overlap.
    assert_eq!(
        check_reset(&queries, true, true, true, None, QueryRange::new(occ, 0, 2)),
        Err(GpuError::InvalidArgument(
            "query reset inside a render pass"
        ))
    );
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(dead, 0, 1)
        ),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(occ, 3, 2)
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(occ, u32::MAX, 1)
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(occ, 4, 0)
        )
        .unwrap()
        .record,
        false
    );
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(occ, 1, 3)
        )
        .unwrap()
        .record,
        true
    );
    let active_outside = Some(ActiveQuery {
        heap: occ,
        index: 2,
        in_pass: false,
    });
    assert_eq!(
        check_reset(
            &queries,
            true,
            true,
            false,
            active_outside,
            QueryRange::new(occ, 1, 2)
        ),
        Err(GpuError::InvalidArgument(
            "query reset covers an active query"
        ))
    );
    // Disjoint range or different heap stays allowed while query 2 on `occ` is active.
    assert!(check_reset(
        &queries,
        true,
        true,
        false,
        active_outside,
        QueryRange::new(occ, 0, 2)
    )
    .is_ok());
    assert!(check_reset(
        &queries,
        true,
        true,
        false,
        active_outside,
        QueryRange::new(ts, 0, 4)
    )
    .is_ok());
    assert!(check_reset(
        &queries,
        true,
        true,
        false,
        active_outside,
        QueryRange::new(occ, 2, 0)
    )
    .is_ok());

    // Begin/end occlusion rules: occlusion-only, bounds, no nesting, matching handle/index/scope.
    assert_eq!(
        check_begin_query(&queries, true, None, false, ts, 0),
        Err(GpuError::InvalidArgument(
            "query heap is not an occlusion heap"
        ))
    );
    assert_eq!(
        check_begin_query(&queries, true, None, false, occ, 4),
        Err(GpuError::OutOfRange)
    );
    let active_in_pass = check_begin_query(&queries, true, None, true, occ, 1).unwrap();
    assert_eq!(
        active_in_pass,
        ActiveQuery {
            heap: occ,
            index: 1,
            in_pass: true
        }
    );
    assert_eq!(
        check_begin_query(&queries, true, Some(active_in_pass), true, occ, 2),
        Err(GpuError::InvalidArgument("query is already active"))
    );
    assert_eq!(
        check_end_query(&queries, true, None, true, occ, 1),
        Err(GpuError::InvalidArgument("no active query"))
    );
    assert_eq!(
        check_end_query(&queries, true, Some(active_in_pass), true, occ, 0),
        Err(GpuError::InvalidArgument(
            "query does not match active query"
        ))
    );
    assert_eq!(
        check_end_query(&queries, true, Some(active_in_pass), false, occ, 1),
        Err(GpuError::InvalidArgument(
            "query must end in the same render pass scope it began in"
        ))
    );
    assert!(check_end_query(&queries, true, Some(active_in_pass), true, occ, 1).is_ok());

    // Timestamps: timestamp-only, bounds.
    assert_eq!(
        check_write_timestamp(&queries, true, occ, 0),
        Err(GpuError::InvalidArgument(
            "query heap is not a timestamp heap"
        ))
    );
    assert_eq!(
        check_write_timestamp(&queries, true, ts, 4),
        Err(GpuError::OutOfRange)
    );
    assert!(check_write_timestamp(&queries, true, ts, 3).is_ok());

    // Resolve: outside pass, 8-byte aligned, live copy_dest buffer, bounds.
    let buf_id = BufferId::new(0, 0);
    let resolve_ok = |addr: u64| {
        if (QUERY_BASE..QUERY_BASE + 64).contains(&addr) {
            Some((buf_id, addr - QUERY_BASE, copy_dst_desc(64)))
        } else {
            None
        }
    };
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            true,
            None,
            QueryRange::new(ts, 0, 2),
            QUERY_BASE,
            resolve_ok
        ),
        Err(GpuError::InvalidArgument(
            "query resolve inside a render pass"
        ))
    );
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            false,
            active_outside,
            QueryRange::new(occ, 1, 2),
            QUERY_BASE,
            resolve_ok
        ),
        Err(GpuError::InvalidArgument(
            "query resolve covers an active query"
        ))
    );
    assert!(check_resolve(
        &queries,
        true,
        true,
        false,
        active_outside,
        QueryRange::new(occ, 0, 2),
        QUERY_BASE,
        resolve_ok
    )
    .is_ok());
    assert!(check_resolve(
        &queries,
        true,
        true,
        false,
        active_outside,
        QueryRange::new(ts, 0, 4),
        QUERY_BASE,
        resolve_ok
    )
    .is_ok());
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(ts, 0, 2),
            QUERY_BASE + 4,
            resolve_ok
        ),
        Err(GpuError::InvalidArgument(
            "query resolve destination alignment"
        ))
    );
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(ts, 0, 2),
            0xDEAD_0000,
            resolve_ok
        ),
        Err(GpuError::InvalidArgument("address is not in a buffer"))
    );
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(ts, 0, 2),
            QUERY_BASE,
            |_| Some((buf_id, 0, BufferDesc::new(64, BufferUsage::VERTEX)))
        ),
        Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination"
        ))
    );
    // Remaining 8 bytes cannot hold 2 results (16 bytes).
    assert_eq!(
        check_resolve(
            &queries,
            true,
            true,
            false,
            None,
            QueryRange::new(ts, 0, 2),
            QUERY_BASE + 56,
            resolve_ok
        ),
        Err(GpuError::OutOfRange)
    );
    // Exact fit succeeds.
    let plan = check_resolve(
        &queries,
        true,
        true,
        false,
        None,
        QueryRange::new(ts, 1, 2),
        QUERY_BASE + 48,
        resolve_ok,
    )
    .unwrap();
    assert_eq!(plan.dst_buffer, buf_id);
    assert_eq!(plan.dst_offset, 48);
    assert!(plan.record);
    assert_eq!(QueryHeapId::new(occ.index(), occ.generation()), occ);
}
