use std::collections::HashMap;

/// Content key for a SPIR-V word slice: the word count plus its BLAKE3-256
/// digest. Both caches key on this alone and retain no copy of the words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ModuleHashKey {
    pub(super) len_words: usize,
    pub(super) digest: [u8; 32],
}

/// Hash `words` with BLAKE3-256 over a length prefix followed by the
/// little-endian bytes of every word.
///
/// This is `O(module bytes)` but touches no shared state, so callers run it
/// before taking a cache lock and concurrent lookups hash in parallel.
pub(super) fn hash_spirv_words(words: &[u32]) -> ModuleHashKey {
    const CHUNK_WORDS: usize = 1024;
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(words.len() as u64).to_le_bytes());
    let mut buf = [0u8; CHUNK_WORDS * 4];
    for chunk in words.chunks(CHUNK_WORDS) {
        for (dst, word) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    ModuleHashKey {
        len_words: words.len(),
        digest: *hasher.finalize().as_bytes(),
    }
}

/// Sentinel link meaning "no neighbour" in [`LruSlab`].
const LRU_NIL: usize = usize::MAX;

pub(super) struct LruNode<V> {
    key: ModuleHashKey,
    value: V,
    /// Neighbour towards the most recently used end.
    prev: usize,
    /// Neighbour towards the least recently used end.
    next: usize,
}

/// Slab of entries indexed by [`ModuleHashKey`] and threaded onto an
/// intrusive doubly-linked recency list, so lookup, touch, insert and removal
/// are all `O(1)` in the entry count.
pub(super) struct LruSlab<V> {
    pub(super) nodes: Vec<Option<LruNode<V>>>,
    free: Vec<usize>,
    index: HashMap<ModuleHashKey, usize>,
    /// Most recently used slot.
    head: usize,
    /// Least recently used slot.
    tail: usize,
}

impl<V> Default for LruSlab<V> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            index: HashMap::new(),
            head: LRU_NIL,
            tail: LRU_NIL,
        }
    }
}

impl<V> LruSlab<V> {
    pub(super) fn len(&self) -> usize {
        self.index.len()
    }

    fn node(&self, slot: usize) -> &LruNode<V> {
        self.nodes[slot].as_ref().expect("live LRU slot")
    }

    fn node_mut(&mut self, slot: usize) -> &mut LruNode<V> {
        self.nodes[slot].as_mut().expect("live LRU slot")
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = {
            let node = self.node(slot);
            (node.prev, node.next)
        };
        if prev == LRU_NIL {
            self.head = next;
        } else {
            self.node_mut(prev).next = next;
        }
        if next == LRU_NIL {
            self.tail = prev;
        } else {
            self.node_mut(next).prev = prev;
        }
    }

    fn attach_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let node = self.node_mut(slot);
            node.prev = LRU_NIL;
            node.next = old_head;
        }
        if old_head == LRU_NIL {
            self.tail = slot;
        } else {
            self.node_mut(old_head).prev = slot;
        }
        self.head = slot;
    }

    /// Look up `key` and mark it most recently used.
    pub(super) fn get_touch(&mut self, key: &ModuleHashKey) -> Option<&mut V> {
        let slot = *self.index.get(key)?;
        if self.head != slot {
            self.detach(slot);
            self.attach_front(slot);
        }
        Some(&mut self.node_mut(slot).value)
    }

    /// Look up `key` without changing its recency.
    pub(super) fn get_mut(&mut self, key: &ModuleHashKey) -> Option<&mut V> {
        let slot = *self.index.get(key)?;
        Some(&mut self.node_mut(slot).value)
    }

    /// Insert a new most-recently-used entry. `key` must not be present.
    pub(super) fn push_front(&mut self, key: ModuleHashKey, value: V) {
        debug_assert!(!self.index.contains_key(&key), "duplicate LRU key");
        let node = LruNode {
            key,
            value,
            prev: LRU_NIL,
            next: LRU_NIL,
        };
        let slot = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        };
        self.index.insert(key, slot);
        self.attach_front(slot);
    }

    fn remove_slot(&mut self, slot: usize) -> V {
        self.detach(slot);
        let node = self.nodes[slot].take().expect("live LRU slot");
        self.index.remove(&node.key);
        self.free.push(slot);
        node.value
    }

    /// Remove and return the least recently used entry.
    pub(super) fn pop_lru(&mut self) -> Option<V> {
        (self.tail != LRU_NIL).then(|| self.remove_slot(self.tail))
    }

    /// Remove and return the least recently used entry for which `evictable`
    /// holds, scanning from the LRU end towards the MRU end.
    pub(super) fn pop_lru_where(&mut self, evictable: impl Fn(&V) -> bool) -> Option<V> {
        let mut slot = self.tail;
        while slot != LRU_NIL {
            let node = self.node(slot);
            if evictable(&node.value) {
                return Some(self.remove_slot(slot));
            }
            slot = node.prev;
        }
        None
    }

    /// Remove every entry and return the values.
    pub(super) fn drain_values(&mut self) -> Vec<V> {
        let values = self
            .nodes
            .drain(..)
            .flatten()
            .map(|node| node.value)
            .collect();
        self.free.clear();
        self.index.clear();
        self.head = LRU_NIL;
        self.tail = LRU_NIL;
        values
    }
}
