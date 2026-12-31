//! Every bind and unbind of a device address range that the driver reports, kept in a bounded
//! store so that the report on a lost device can say what a fault address belonged to: a
//! buffer, an image, a memory object or something of the driver's own, live or gone.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Instant;

use gantry_host_api::loss::ImageAddressVerification;

/// Unbinds remembered.
const RELEASED_KEPT: usize = 32 * 1024;
/// Live ranges and names kept at most: past this, new ones are counted and left out.
const LIVE_MAX: usize = 256 * 1024;
/// Lines of each kind in a report.
const SHOWN: usize = 8;

/// One range the driver bound or unbound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub(crate) base: u64,
    pub(crate) size: u64,
    /// `VkObjectType`.
    pub(crate) object_type: i32,
    pub(crate) handle: u64,
    /// The driver's own object, not one the application made.
    pub(crate) internal: bool,
}

/// An object of the driver's: its `VkObjectType` and its handle. A handle alone says nothing,
/// since two objects of different types may have the same one.
type Object = (i32, u64);

impl Binding {
    fn object(&self) -> Object {
        (self.object_type, self.handle)
    }

    /// One object may be bound in several ranges.
    fn key(&self) -> (u64, i32, u64) {
        (self.base, self.object_type, self.handle)
    }
}

struct Released {
    binding: Binding,
    name: Option<Arc<str>>,
    after_submission: u64,
    when: Instant,
}

#[derive(Default)]
struct Store {
    /// By base and object.
    live: BTreeMap<(u64, i32, u64), Binding>,
    /// The largest size seen, which bounds the search for a range that holds an address.
    largest: u64,
    released: VecDeque<Released>,
    released_wrapped: bool,
    names: HashMap<Object, Arc<str>>,
    /// Live ranges of each object.
    ranges: HashMap<Object, u32>,
    events: u64,
    /// Unbinds of a range not known to be bound.
    unmatched: u64,
    left_out: u64,
}

/// Outcome of [`AddressLog::try_verify_memory_addresses`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryVerifyOutcome {
    /// Scan completed within the deadline.
    Verified(ImageAddressVerification),
    /// The address-log mutex was contended.
    Contended,
    /// The time budget expired while scanning live bindings.
    TimedOut,
}

#[derive(Default)]
pub(crate) struct AddressLog {
    store: Mutex<Store>,
    submitted: AtomicU64,
}

impl AddressLog {
    fn store(&self) -> MutexGuard<'_, Store> {
        self.store
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Releases from now on come after submission `value`.
    pub(crate) fn note_submitted(&self, value: u64) {
        self.submitted.fetch_max(value, Ordering::Relaxed);
    }

    /// Say what an object is, for a report that may come after it is gone.
    pub(crate) fn name(&self, object_type: i32, handle: u64, text: String) {
        let mut store = self.store();
        let key = (object_type, handle);
        if store.names.len() < LIVE_MAX || store.names.contains_key(&key) {
            store.names.insert(key, text.into());
        }
    }

    /// Drop the name of an object that is about to be destroyed and has no range bound: no
    /// unbind will come to take the name with it. Call before the destroy, while the handle
    /// cannot yet be another object's.
    pub(crate) fn forget_unbound(&self, object_type: i32, handle: u64) {
        let mut store = self.store();
        let key = (object_type, handle);
        if !store.ranges.contains_key(&key) {
            store.names.remove(&key);
        }
    }

    pub(crate) fn bound(&self, binding: Binding) {
        let mut store = self.store();
        store.events += 1;
        if store.live.len() >= LIVE_MAX {
            store.left_out += 1;
            return;
        }
        store.largest = store.largest.max(binding.size);
        if store.live.insert(binding.key(), binding).is_none() {
            *store.ranges.entry(binding.object()).or_default() += 1;
        }
    }

    pub(crate) fn unbound(&self, binding: Binding) {
        let after_submission = self.submitted.load(Ordering::Relaxed);
        let mut store = self.store();
        store.events += 1;
        let object = binding.object();
        let gone = match store.live.remove(&binding.key()) {
            Some(_) => store.ranges.get_mut(&object).is_some_and(|n| {
                *n -= 1;
                *n == 0
            }),
            None => {
                store.unmatched += 1;
                false
            }
        };
        if store.released.len() == RELEASED_KEPT {
            store.released.pop_front();
            store.released_wrapped = true;
        }
        // The handle may be given to another object once its last range has gone.
        let name = if gone {
            store.ranges.remove(&object);
            store.names.remove(&object)
        } else {
            store.names.get(&object).cloned()
        };
        store.released.push_back(Released {
            binding,
            name,
            after_submission,
            when: Instant::now(),
        });
    }

    /// The report's lines on `address`.
    pub(crate) fn lines(&self, index: usize, address: u64) -> Vec<String> {
        let store = self.store();
        let head = format!("[vk-fault]   addr[{index}] bindings:");
        let mut lines = vec![format!(
            "{head} events={} live={} released_kept={} older_gone={} unmatched={} left_out={}",
            store.events,
            store.live.len(),
            store.released.len(),
            store.released_wrapped,
            store.unmatched,
            store.left_out
        )];
        let what = |b: &Binding, name: Option<&Arc<str>>| {
            format!(
                "type={} handle={:#x} base={:#018x} size={:#x} internal={}{}",
                object_name(b.object_type),
                b.handle,
                b.base,
                b.size,
                b.internal,
                name.map_or_else(String::new, |name| format!(" {name}"))
            )
        };
        let holds = |b: &Binding| address >= b.base && address - b.base < b.size;
        let low = address.saturating_sub(store.largest);
        let inside: Vec<&Binding> = store
            .live
            .range((low, i32::MIN, 0)..=(address, i32::MAX, u64::MAX))
            .rev()
            .map(|(_, b)| b)
            .filter(|b| holds(b))
            .take(SHOWN)
            .collect();
        for b in &inside {
            lines.push(format!(
                "{head} inside a live range (+{:#x}): {}",
                address - b.base,
                what(b, store.names.get(&b.object()))
            ));
        }
        for r in store
            .released
            .iter()
            .rev()
            .filter(|r| holds(&r.binding))
            .take(SHOWN)
        {
            lines.push(format!(
                "{head} inside a released range (+{:#x}), released after submission {} and {} ms \
                 ago: {}",
                address - r.binding.base,
                r.after_submission,
                r.when.elapsed().as_millis(),
                what(&r.binding, r.name.as_ref())
            ));
        }
        if inside.is_empty() {
            let last = (address, i32::MAX, u64::MAX);
            if let Some((_, b)) = store.live.range(..=last).next_back() {
                lines.push(format!(
                    "{head} nearest live below (AFTER_END +{:#x}): {}",
                    address.saturating_sub(b.base.saturating_add(b.size)),
                    what(b, store.names.get(&b.object()))
                ));
            }
            let first = (address.saturating_add(1), i32::MIN, 0);
            if let Some((_, b)) = store.live.range(first..).next() {
                lines.push(format!(
                    "{head} nearest live above (BEFORE -{:#x}): {}",
                    b.base - address,
                    what(b, store.names.get(&b.object()))
                ));
            }
        }
        lines
    }

    /// Cross-check decoded image addresses against live `VK_OBJECT_TYPE_DEVICE_MEMORY`
    /// bindings without blocking.
    ///
    /// Each `(memory_handle, decoded_addr)` pair whose `memory_handle` has at
    /// least one live binding in this log is counted as `inside` if
    /// `decoded_addr` lies within `[base, base + size)` of any live binding for
    /// that memory object, or `outside` otherwise. Memory handles unknown to
    /// the binding report are skipped. Distinguishes mutex contention
    /// ([`MemoryVerifyOutcome::Contended`]) from deadline expiry
    /// ([`MemoryVerifyOutcome::TimedOut`]).
    pub(crate) fn try_verify_memory_addresses(
        &self,
        checks: &[(u64, u64)],
        deadline: Instant,
    ) -> MemoryVerifyOutcome {
        const VK_OBJECT_TYPE_DEVICE_MEMORY: i32 = 8;
        if checks.is_empty() {
            return MemoryVerifyOutcome::Verified(ImageAddressVerification::default());
        }
        let store = match self.store.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poison)) => poison.into_inner(),
            Err(TryLockError::WouldBlock) => return MemoryVerifyOutcome::Contended,
        };
        let needed: HashSet<u64> = checks.iter().map(|&(mem, _)| mem).collect();
        let mut by_mem: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
        for (idx, b) in store.live.values().enumerate() {
            if idx & 4095 == 0 && Instant::now() >= deadline {
                return MemoryVerifyOutcome::TimedOut;
            }
            if b.object_type == VK_OBJECT_TYPE_DEVICE_MEMORY && needed.contains(&b.handle) {
                by_mem.entry(b.handle).or_default().push((b.base, b.size));
            }
        }
        let mut inside = 0u64;
        let mut outside = 0u64;
        for &(mem, addr) in checks {
            let Some(ranges) = by_mem.get(&mem) else {
                continue;
            };
            if ranges
                .iter()
                .any(|&(base, size)| addr >= base && addr - base < size)
            {
                inside += 1;
            } else {
                outside += 1;
            }
        }
        MemoryVerifyOutcome::Verified(ImageAddressVerification::from_counts(inside, outside))
    }
}

/// The object types that have device memory behind them, by name.
fn object_name(object_type: i32) -> String {
    match object_type {
        3 => "device".to_owned(),
        8 => "memory".to_owned(),
        9 => "buffer".to_owned(),
        10 => "image".to_owned(),
        19 => "pipeline".to_owned(),
        25 => "command_pool".to_owned(),
        22 => "descriptor_pool".to_owned(),
        other => format!("{other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding(base: u64, size: u64, handle: u64) -> Binding {
        Binding {
            base,
            size,
            object_type: 10,
            handle,
            internal: false,
        }
    }

    #[test]
    fn an_address_is_found_in_live_and_released_ranges_and_between_them() {
        let log = AddressLog::default();
        log.name(10, 2, "image 64x64".to_owned());
        log.note_submitted(4);
        log.bound(binding(0x1000, 0x1000, 1));
        log.bound(binding(0x8000, 0x1000, 2));
        log.bound(binding(0x4000, 0x1000, 3));

        let inside = log.lines(0, 0x1800);
        assert_eq!(
            inside[0],
            "[vk-fault]   addr[0] bindings: events=3 live=3 released_kept=0 older_gone=false \
             unmatched=0 left_out=0"
        );
        assert!(
            inside[1].contains("inside a live range (+0x800): type=image handle=0x1"),
            "{inside:?}"
        );
        assert_eq!(
            inside.len(),
            2,
            "no neighbours for an address that is bound"
        );

        let gap = log.lines(0, 0x5200);
        assert!(
            gap[1].contains("nearest live below (AFTER_END +0x200): type=image handle=0x3"),
            "{gap:?}"
        );
        assert!(
            gap[2].contains("nearest live above (BEFORE -0x2e00)") && gap[2].contains("64x64"),
            "{gap:?}"
        );

        log.note_submitted(9);
        log.unbound(binding(0x8000, 0x1000, 2));
        log.unbound(binding(0x9000, 0x10, 77));
        let gone = log.lines(1, 0x8010);
        assert!(gone[0].contains("released_kept=2") && gone[0].contains("unmatched=1"));
        assert!(
            gone[1].contains(
                "addr[1] bindings: inside a released range (+0x10), released after \
                              submission 9"
            ) && gone[1].contains("image 64x64"),
            "{gone:?}"
        );
    }

    #[test]
    fn one_handle_under_two_types_is_two_objects() {
        let log = AddressLog::default();
        let buffer = Binding {
            object_type: 9,
            ..binding(0x1000, 0x100, 5)
        };
        log.name(10, 5, "image 64x64".to_owned());
        log.bound(buffer);
        log.bound(binding(0x1000, 0x100, 5));
        let both = log.lines(0, 0x1010);
        assert!(both[0].contains("live=2"), "{both:?}");
        assert!(
            both.iter()
                .any(|l| l.contains("type=buffer") && !l.contains("64x64")),
            "the buffer has not the image's name: {both:?}"
        );

        // The buffer goes; the image and its name stay.
        log.unbound(buffer);
        let one = log.lines(0, 0x1010);
        assert!(one[0].contains("live=1"), "{one:?}");
        assert!(
            one[1].contains("type=image") && one[1].contains("64x64"),
            "{one:?}"
        );
    }

    #[test]
    fn a_name_goes_with_an_object_that_has_nothing_bound() {
        let log = AddressLog::default();
        log.name(10, 1, "bound".to_owned());
        log.name(10, 2, "unbound".to_owned());
        log.bound(binding(0x1000, 0x100, 1));
        log.forget_unbound(10, 1);
        log.forget_unbound(10, 2);
        let store = log.store();
        assert!(
            store.names.contains_key(&(10, 1)),
            "its unbind will take it"
        );
        assert_eq!(store.names.len(), 1);
    }

    #[test]
    fn a_full_name_store_still_renames_and_opens_again() {
        let log = AddressLog::default();
        for handle in 0..LIVE_MAX as u64 {
            log.name(10, handle, "old".to_owned());
        }
        log.name(10, u64::MAX, "no room".to_owned());
        log.name(10, 7, "new".to_owned());
        {
            let store = log.store();
            assert!(!store.names.contains_key(&(10, u64::MAX)));
            assert_eq!(&*store.names[&(10, 7)], "new");
        }
        log.forget_unbound(10, 7);
        log.name(10, u64::MAX, "room".to_owned());
        assert_eq!(&*log.store().names[&(10, u64::MAX)], "room");
    }

    #[test]
    fn the_releases_kept_are_bounded() {
        let log = AddressLog::default();
        for index in 0..=RELEASED_KEPT as u64 {
            log.unbound(binding(0x1000 + index * 16, 16, index));
        }
        let lines = log.lines(0, 0x1000);
        assert!(
            lines[0].contains(&format!("released_kept={RELEASED_KEPT} older_gone=true")),
            "{lines:?}"
        );
        assert_eq!(lines.len(), 1, "the first has left the ring: {lines:?}");
    }

    #[test]
    fn memory_verification_cross_checks_live_bindings_and_95_percent_rule() {
        let log = AddressLog::default();
        let mem_binding = |base: u64, size: u64, handle: u64| Binding {
            base,
            size,
            object_type: 8, // VK_OBJECT_TYPE_DEVICE_MEMORY
            handle,
            internal: false,
        };
        log.bound(mem_binding(0x1_0000_0000, 0x100_0000, 100));
        log.bound(mem_binding(0x2_0000_0000, 0x100_0000, 200));
        // A freed memory object must not be matched as live.
        log.bound(mem_binding(0x3_0000_0000, 0x100_0000, 300));
        log.unbound(mem_binding(0x3_0000_0000, 0x100_0000, 300));

        let deadline = Instant::now() + std::time::Duration::from_secs(1);

        // 19 inside + 1 outside = 95% -> reliable; unknown/freed handles ignored.
        let mut checks: Vec<(u64, u64)> =
            (0..19).map(|i| (100, 0x1_0000_0000 + i * 0x1000)).collect();
        checks.push((200, 0x2_0100_0000)); // just past end -> outside
        checks.push((300, 0x3_0000_1000)); // unbound -> not counted
        checks.push((999, 0x9_0000_0000)); // unknown -> not counted

        let MemoryVerifyOutcome::Verified(v) = log.try_verify_memory_addresses(&checks, deadline)
        else {
            panic!("expected Verified");
        };
        assert_eq!((v.checked, v.inside, v.outside), (20, 19, 1));
        assert!(!v.unreliable);

        // Add one more outside -> 19/21 (~90.5%) -> unreliable.
        checks.push((200, 0x1_FFFF_FF00));
        let MemoryVerifyOutcome::Verified(v2) = log.try_verify_memory_addresses(&checks, deadline)
        else {
            panic!("expected Verified");
        };
        assert_eq!((v2.checked, v2.inside, v2.outside), (21, 19, 2));
        assert!(v2.unreliable);

        // Expired deadline reports TimedOut, not Contended.
        let expired = Instant::now()
            .checked_sub(std::time::Duration::from_millis(1))
            .unwrap_or_else(Instant::now);
        assert_eq!(
            log.try_verify_memory_addresses(&checks, expired),
            MemoryVerifyOutcome::TimedOut
        );

        // Contended lock reports Contended without blocking.
        let _held = log.store();
        assert_eq!(
            log.try_verify_memory_addresses(&checks, deadline),
            MemoryVerifyOutcome::Contended
        );
    }
}
