//! Writers and readers of one heap's record blocks at once, with no device. The
//! mapped memory and the texture set's scrub are not covered here.

use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::Duration;

use gantry_host_api::descriptor::{
    BufferView, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::DescriptorHeapId;

use super::heaps::{buffer_record, Heap, Heaps, Record, RECORD_BLOCK};

const WRITERS: u64 = 8;
const ROUNDS: u64 = 400;

fn heaps() -> (Arc<Heaps<u32>>, [DescriptorHeapId; 2]) {
    let mut heaps = Heaps::<u32>::new();
    let desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 3 * RECORD_BLOCK as u32);
    let ids = [(); 2].map(|()| heaps.insert(Heap::new(desc, None, 0)));
    (Arc::new(heaps), ids)
}

/// A record that names `tag`.
fn tagged(tag: u64) -> Option<Record> {
    let view = BufferView::raw(0x1_0000 + tag * 256, 256);
    Some(buffer_record(&view, DescriptorKind::ShaderResourceView).expect("record"))
}

/// Run every closure on a thread of its own; a thread that waits for another
/// for good fails the test instead of hanging it.
fn all_finish(work: Vec<Box<dyn FnOnce() + Send>>) {
    let (done, finished) = channel();
    let count = work.len();
    for one in work {
        let done = done.clone();
        std::thread::spawn(move || {
            one();
            done.send(()).expect("test thread");
        });
    }
    drop(done);
    for _ in 0..count {
        finished
            .recv_timeout(Duration::from_secs(60))
            .expect("a thread failed or two wait for each other");
    }
}

#[test]
fn a_range_over_two_blocks_is_always_one_writers() {
    let (heaps, [heap, _]) = heaps();
    // Both ranges cross the first block's end, one inside the other.
    let whole = DescriptorRange::new(heap, RECORD_BLOCK as u32 - 40, 100);
    heaps
        .blocks(&[], &[whole])
        .expect("blocks")
        .store(heap, whole.first, &vec![tagged(0); 100]);
    let work = (0..WRITERS)
        .flat_map(|writer| {
            let (write, read) = (Arc::clone(&heaps), Arc::clone(&heaps));
            let writes: Box<dyn FnOnce() + Send> = Box::new(move || {
                for round in 0..ROUNDS {
                    let records = vec![tagged(1 + writer * ROUNDS + round); 100];
                    let mut held = write.blocks(&[], &[whole]).expect("blocks");
                    held.store(heap, whole.first, &records);
                    assert_eq!(held.records(&whole), records);
                }
            });
            let reads: Box<dyn FnOnce() + Send> = Box::new(move || {
                for _ in 0..ROUNDS {
                    let seen = read.blocks(&[whole], &[]).expect("blocks").records(&whole);
                    assert!(seen.windows(2).all(|pair| pair[0] == pair[1]), "torn");
                }
            });
            [writes, reads]
        })
        .collect();
    all_finish(work);
}

#[test]
fn copies_that_cross_each_other_neither_wait_for_good_nor_mix() {
    let (heaps, [a, b]) = heaps();
    let block = RECORD_BLOCK as u32;
    // Ranges over two blocks in each of two heaps, taken in both directions.
    let ranges = [
        DescriptorRange::new(a, block - 8, 16),
        DescriptorRange::new(b, block - 8, 16),
        DescriptorRange::new(a, 2 * block - 8, 16),
        DescriptorRange::new(b, 2 * block - 8, 16),
    ];
    for (tag, range) in (1..).zip(ranges) {
        heaps.blocks(&[], &[range]).expect("blocks").store(
            range.heap,
            range.first,
            &[tagged(tag); 16],
        );
    }
    let work = (0..WRITERS as usize)
        .map(|writer| {
            let heaps = Arc::clone(&heaps);
            let copy: Box<dyn FnOnce() + Send> = Box::new(move || {
                for round in 0..ROUNDS as usize {
                    let src = ranges[(writer + round) % 4];
                    let dst = ranges[(writer + round + 1 + writer % 3) % 4];
                    let mut held = heaps.blocks(&[src], &[dst]).expect("blocks");
                    let records = held.records(&src);
                    held.store(dst.heap, dst.first, &records);
                    assert_eq!(held.records(&dst), records);
                }
            });
            copy
        })
        .collect();
    all_finish(work);
    // Every range is still one tag throughout.
    for range in ranges {
        let records = heaps.blocks(&[range], &[]).expect("blocks").records(&range);
        assert!(records.windows(2).all(|pair| pair[0] == pair[1]), "mixed");
    }
}

#[test]
fn empty_single_dedup_and_many_blocks_work_without_btreemap() {
    let mut heaps = Heaps::<u32>::new();
    let desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 6 * RECORD_BLOCK as u32);
    let a = heaps.insert(Heap::new(desc, None, 0));
    let b = heaps.insert(Heap::new(desc, None, 0));
    let block = RECORD_BLOCK as u32;

    // 0 blocks fast path.
    let _empty = heaps.blocks(&[], &[]).expect("empty blocks");

    // Single block referenced by both reads and writes (self-copy): promoted to Write.
    let r0 = DescriptorRange::new(a, 2, 4);
    let r1 = DescriptorRange::new(a, 8, 4);
    let src = [tagged(10), tagged(11), tagged(12), tagged(13)];
    {
        let mut held = heaps.blocks(&[r0], &[r1]).expect("single block rw");
        held.store(a, r1.first, &src);
        assert_eq!(held.records(&r1), src);
    }

    // Unsorted multi-heap request spanning > LINEAR_SEARCH_LIMIT (6+ distinct blocks)
    // exercises sort_unstable, dedup with read+write promotion, and binary_search_by_key.
    let read_ranges = [
        DescriptorRange::new(b, 5 * block + 1, 2),
        DescriptorRange::new(a, 3 * block + 1, 2),
        DescriptorRange::new(b, 1 * block + 1, 2),
        DescriptorRange::new(a, 0 * block + 1, 2),
    ];
    let write_ranges = [
        DescriptorRange::new(b, 5 * block + 4, 2), // overlaps read block (b, 5) -> promoted to Write
        DescriptorRange::new(a, 4 * block + 1, 2),
        DescriptorRange::new(b, 2 * block + 1, 2),
        DescriptorRange::new(a, 3 * block + 4, 2), // overlaps read block (a, 3) -> promoted to Write
    ];
    let mut held = heaps
        .blocks(&read_ranges, &write_ranges)
        .expect("many blocks");
    for (idx, range) in write_ranges.iter().enumerate() {
        let recs = [tagged(100 + idx as u64), tagged(200 + idx as u64)];
        held.store(range.heap, range.first, &recs);
        assert_eq!(held.records(range), recs);
    }
    for range in &read_ranges {
        assert_eq!(held.records(range), vec![None, None]);
    }
}

#[test]
fn two_block_fast_path_copy_into_and_has_texture() {
    use super::heaps::texture_record;
    use gantry_host_api::TextureViewId;

    let mut heaps = Heaps::<u32>::new();
    let desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 2 * RECORD_BLOCK as u32);
    let a = heaps.insert(Heap::new(desc, None, 0));
    let b = heaps.insert(Heap::new(desc, None, 0));
    let view = TextureViewId::new(3, 1);
    let tex = Some(texture_record(view, 7, 4, 4));
    let buf = tagged(42);

    // Reverse heap order (read from `b`, write to `a`) exercises the swap to
    // ascending `(heap_index, block)` order in `HeldBlocks::Two`.
    let dst_a = DescriptorRange::new(a, 10, 2);
    let src_b = DescriptorRange::new(b, 5, 2);
    {
        let mut held = heaps.blocks(&[], &[src_b]).expect("seed src_b");
        held.store(b, src_b.first, &[buf, tex]);
        assert!(held.has_texture(&src_b));
        assert!(held.has_non_buffer(&src_b));
    }
    {
        let mut held = heaps.blocks(&[src_b], &[dst_a]).expect("two blocks sorted");
        let mut scratch = [None; 2];
        held.copy_into(&src_b, &mut scratch);
        assert_eq!(scratch, [buf, tex]);
        assert!(held.has_texture(&src_b));
        assert!(!held.has_texture(&dst_a));
        held.store(a, dst_a.first, &scratch);
        assert!(held.has_texture(&dst_a));
    }

    // Two distinct blocks within the same heap.
    let block_0 = DescriptorRange::new(a, 10, 2);
    let block_1 = DescriptorRange::new(a, RECORD_BLOCK as u32 + 3, 2);
    {
        let mut held = heaps
            .blocks(&[block_0], &[block_1])
            .expect("two blocks same heap");
        let mut scratch = [None; 2];
        held.copy_into(&block_0, &mut scratch);
        held.store(a, block_1.first, &scratch);
        let mut verify = [None; 2];
        held.copy_into(&block_1, &mut verify);
        assert_eq!(verify, [buf, tex]);
    }
    let only_buf = DescriptorRange::new(b, 5, 1);
    {
        let held = heaps.blocks(&[only_buf], &[]).expect("read one");
        assert!(!held.has_texture(&only_buf));
        assert!(!held.has_non_buffer(&only_buf));
    }
}
