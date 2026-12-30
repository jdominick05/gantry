//! Every bind and unbind of a device address range that the driver reports, kept in a bounded
//! store so that the report on a lost device can say what a fault address belonged to: a
//! buffer, an image, a memory object or something of the driver's own, live or gone.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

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

struct Released {
    binding: Binding,
    name: Option<Arc<str>>,
    after_submission: u64,
    when: Instant,
}

#[derive(Default)]
struct Store {
    /// By base and handle: one object may be bound in several ranges.
    live: BTreeMap<(u64, u64), Binding>,
    /// The largest size seen, which bounds the search for a range that holds an address.
    largest: u64,
    released: VecDeque<Released>,
    released_wrapped: bool,
    names: HashMap<u64, Arc<str>>,
    /// Live ranges of each handle.
    ranges: HashMap<u64, u32>,
    events: u64,
    /// Unbinds of a range not known to be bound.
    unmatched: u64,
    left_out: u64,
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

    /// Say what the object `handle` is, for a report that may come after it is gone.
    pub(crate) fn name(&self, handle: u64, text: String) {
        let mut store = self.store();
        if store.names.len() < LIVE_MAX {
            store.names.insert(handle, text.into());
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
        if store
            .live
            .insert((binding.base, binding.handle), binding)
            .is_none()
        {
            *store.ranges.entry(binding.handle).or_default() += 1;
        }
    }

    pub(crate) fn unbound(&self, binding: Binding) {
        let after_submission = self.submitted.load(Ordering::Relaxed);
        let mut store = self.store();
        store.events += 1;
        let gone = match store.live.remove(&(binding.base, binding.handle)) {
            Some(_) => store.ranges.get_mut(&binding.handle).is_some_and(|n| {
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
            store.ranges.remove(&binding.handle);
            store.names.remove(&binding.handle)
        } else {
            store.names.get(&binding.handle).cloned()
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
            .range((low, 0)..=(address, u64::MAX))
            .rev()
            .map(|(_, b)| b)
            .filter(|b| holds(b))
            .take(SHOWN)
            .collect();
        for b in &inside {
            lines.push(format!(
                "{head} inside a live range (+{:#x}): {}",
                address - b.base,
                what(b, store.names.get(&b.handle))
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
            if let Some((_, b)) = store.live.range(..=(address, u64::MAX)).next_back() {
                lines.push(format!(
                    "{head} nearest live below (AFTER_END +{:#x}): {}",
                    address.saturating_sub(b.base.saturating_add(b.size)),
                    what(b, store.names.get(&b.handle))
                ));
            }
            if let Some((_, b)) = store.live.range((address.saturating_add(1), 0)..).next() {
                lines.push(format!(
                    "{head} nearest live above (BEFORE -{:#x}): {}",
                    b.base - address,
                    what(b, store.names.get(&b.handle))
                ));
            }
        }
        lines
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
        log.name(2, "image 64x64".to_owned());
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
}
