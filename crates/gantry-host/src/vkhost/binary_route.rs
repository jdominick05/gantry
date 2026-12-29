//! Where a pipeline comes from once a store is set, and in which order: the
//! store, the binaries the driver holds itself, the application's old driver
//! cache without compiling, and last a compile. A compile is a normal one
//! whose binaries the driver is then asked for, for as long as it gives them,
//! and else one with capture, so that no pipeline is compiled twice but the
//! one that shows the driver holds none.
//!
//! The order and the loading of the old cache are kept here, apart from the
//! driver calls, so that they can be tested without a device.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use gantry_host_api::pipeline_binary::PipelineOrigin;

/// The places one pipeline may come from.
pub(super) trait Places {
    type Pipeline;
    type Error;
    /// From the store's record.
    fn store(&mut self) -> Option<Self::Pipeline>;
    /// From binaries the driver already holds for this create info. `None`
    /// where it holds none or may not be asked.
    fn driver_binaries(&mut self) -> Option<Self::Pipeline>;
    /// From the old cache, without compiling, and whether the store was given
    /// the binaries. `None` where there is no old cache or it would compile.
    fn old_cache(&mut self) -> Option<(Self::Pipeline, bool)>;
    /// Whether the store is to be given this pipeline.
    fn wanted(&self) -> bool;
    /// Give the store the binaries the driver holds for a pipeline it has just
    /// compiled. False where it holds none or may not be asked.
    fn keep(&mut self) -> bool;
    /// A normal compile.
    fn compile(&mut self) -> Result<Self::Pipeline, Self::Error>;
    /// A compile captured for the store, or a normal one where capture does
    /// not work or the store wants nothing.
    fn capture(&mut self) -> Result<Self::Pipeline, Self::Error>;
    fn discard(&mut self, pipeline: Self::Pipeline);
}

/// The pipeline from the first place that gives it. `ask_after_compile` says
/// whether the driver is worth asking after a normal compile; it is cleared
/// the first time the driver has nothing then.
pub(super) fn find<P: Places>(
    places: &mut P,
    ask_after_compile: &AtomicBool,
) -> Result<(P::Pipeline, PipelineOrigin), P::Error> {
    if let Some(pipeline) = places.store() {
        return Ok((pipeline, PipelineOrigin::Store));
    }
    if let Some(pipeline) = places.driver_binaries() {
        return Ok((pipeline, PipelineOrigin::DriverBinaries));
    }
    if let Some((pipeline, saved)) = places.old_cache() {
        return Ok((pipeline, PipelineOrigin::OldCache { saved }));
    }
    if ask_after_compile.load(Ordering::Relaxed) && places.wanted() {
        let pipeline = places.compile()?;
        if places.keep() {
            return Ok((pipeline, PipelineOrigin::Compiled { captured: false }));
        }
        ask_after_compile.store(false, Ordering::Relaxed);
        places.discard(pipeline);
    }
    let captured = places.wanted();
    places
        .capture()
        .map(|pipeline| (pipeline, PipelineOrigin::Compiled { captured }))
}

/// Something loaded when first asked for, and never twice: others who ask
/// while it loads wait for it, and a load that gave nothing is not tried again.
pub(super) struct Once<T>(OnceLock<Option<T>>);

impl<T> Default for Once<T> {
    fn default() -> Self {
        Self(OnceLock::new())
    }
}

impl<T: Copy> Once<T> {
    pub(super) fn get(&self, load: impl FnOnce() -> Option<T>) -> Option<T> {
        *self.0.get_or_init(load)
    }

    /// What was loaded, if anything, leaving nothing loaded.
    pub(super) fn take(&mut self) -> Option<T> {
        self.0.take().flatten()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use super::*;

    #[derive(Default)]
    struct World {
        store: Mutex<HashSet<u32>>,
        /// What the old cache file holds.
        old_file: HashSet<u32>,
        old: Once<u32>,
        loads: AtomicUsize,
        compiles: AtomicUsize,
        /// The driver keeps binaries of what it made from the old cache and
        /// may be asked for them.
        driver_cache: bool,
        driver: Mutex<HashSet<u32>>,
        /// The driver does not keep what a normal compile made.
        forgets_compiles: bool,
        ask_after_compile: AtomicBool,
        captures: AtomicUsize,
    }

    struct One<'a>(&'a World, u32);

    impl Places for One<'_> {
        type Pipeline = u32;
        type Error = ();

        fn store(&mut self) -> Option<u32> {
            let held = self.0.store.lock().unwrap().contains(&self.1);
            held.then_some(self.1)
        }

        fn driver_binaries(&mut self) -> Option<u32> {
            let held = self.0.driver_cache && self.0.driver.lock().unwrap().contains(&self.1);
            held.then(|| {
                self.0.store.lock().unwrap().insert(self.1);
                self.1
            })
        }

        fn old_cache(&mut self) -> Option<(u32, bool)> {
            self.0.old.get(|| {
                self.0.loads.fetch_add(1, Ordering::SeqCst);
                // Long enough for the other creators to arrive.
                std::thread::sleep(std::time::Duration::from_millis(20));
                (!self.0.old_file.is_empty()).then_some(1)
            })?;
            if !self.0.old_file.contains(&self.1) {
                return None;
            }
            let saved = self.0.driver_cache;
            if saved {
                self.0.driver.lock().unwrap().insert(self.1);
                self.0.store.lock().unwrap().insert(self.1);
            }
            Some((self.1, saved))
        }

        fn wanted(&self) -> bool {
            true
        }

        fn keep(&mut self) -> bool {
            let held = self.0.driver_cache && !self.0.forgets_compiles;
            if held {
                self.0.store.lock().unwrap().insert(self.1);
            }
            held
        }

        fn compile(&mut self) -> Result<u32, ()> {
            self.0.compiles.fetch_add(1, Ordering::SeqCst);
            Ok(self.1)
        }

        fn capture(&mut self) -> Result<u32, ()> {
            self.0.captures.fetch_add(1, Ordering::SeqCst);
            self.0.store.lock().unwrap().insert(self.1);
            Ok(self.1)
        }

        fn discard(&mut self, _pipeline: u32) {}
    }

    /// Ask for `pipelines` from as many threads and count where they came from.
    fn run(world: &World, pipelines: std::ops::Range<u32>) -> HashMap<String, usize> {
        let origins = Mutex::new(HashMap::new());
        std::thread::scope(|scope| {
            for id in pipelines {
                let origins = &origins;
                scope.spawn(move || {
                    let ask = &world.ask_after_compile;
                    let (made, origin) = find(&mut One(world, id), ask).unwrap();
                    assert_eq!(made, id);
                    *origins
                        .lock()
                        .unwrap()
                        .entry(format!("{origin:?}"))
                        .or_insert(0) += 1;
                });
            }
        });
        origins.into_inner().unwrap()
    }

    fn counts(expected: &[(&str, usize)]) -> HashMap<String, usize> {
        expected
            .iter()
            .map(|&(name, n)| (name.to_string(), n))
            .collect()
    }

    #[test]
    fn many_creators_load_the_old_cache_once() {
        let world = World {
            old_file: (0..16).collect(),
            driver_cache: true,
            ..World::default()
        };
        assert_eq!(
            run(&world, 0..16),
            counts(&[("OldCache { saved: true }", 16)])
        );
        assert_eq!(world.loads.load(Ordering::SeqCst), 1);
        assert_eq!(world.compiles.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_store_short_of_one_pipeline_loads_the_old_cache_for_it_alone() {
        let world = World {
            store: Mutex::new((1..16).collect()),
            old_file: (0..16).collect(),
            driver_cache: true,
            ..World::default()
        };
        assert_eq!(
            run(&world, 0..16),
            counts(&[("Store", 15), ("OldCache { saved: true }", 1)])
        );
        assert_eq!(world.loads.load(Ordering::SeqCst), 1);
        // The store is now complete: a later start never touches the old cache.
        let later = World {
            store: Mutex::new(world.store.into_inner().unwrap()),
            old_file: (0..16).collect(),
            ..World::default()
        };
        assert_eq!(run(&later, 0..16), counts(&[("Store", 16)]));
        assert_eq!(later.loads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_driver_that_cannot_be_asked_leaves_old_pipelines_there_and_captures_only_compiles() {
        let world = World {
            old_file: (0..8).collect(),
            driver_cache: false,
            ..World::default()
        };
        assert_eq!(
            run(&world, 0..10),
            counts(&[
                ("OldCache { saved: false }", 8),
                ("Compiled { captured: true }", 2)
            ])
        );
        assert_eq!(world.compiles.load(Ordering::SeqCst), 0);
        assert_eq!(world.captures.load(Ordering::SeqCst), 2);
        assert_eq!(*world.store.lock().unwrap(), HashSet::from([8, 9]));
    }

    #[test]
    fn a_pipeline_nothing_holds_is_compiled_once_where_the_driver_keeps_it() {
        let world = World {
            driver_cache: true,
            ask_after_compile: AtomicBool::new(true),
            ..World::default()
        };
        assert_eq!(
            run(&world, 0..8),
            counts(&[("Compiled { captured: false }", 8)])
        );
        assert_eq!(world.compiles.load(Ordering::SeqCst), 8);
        assert_eq!(world.captures.load(Ordering::SeqCst), 0);
        assert_eq!(world.store.lock().unwrap().len(), 8);
    }

    #[test]
    fn a_driver_that_forgets_compiles_costs_one_second_compile_and_no_more() {
        let world = World {
            driver_cache: true,
            forgets_compiles: true,
            ask_after_compile: AtomicBool::new(true),
            ..World::default()
        };
        for id in 0..8 {
            let (_, origin) = find(&mut One(&world, id), &world.ask_after_compile).unwrap();
            assert_eq!(origin, PipelineOrigin::Compiled { captured: true });
        }
        assert_eq!(world.compiles.load(Ordering::SeqCst), 1);
        assert_eq!(world.captures.load(Ordering::SeqCst), 8);
        assert_eq!(world.store.lock().unwrap().len(), 8);
    }

    #[test]
    fn a_missing_old_cache_is_asked_for_once() {
        let world = World::default();
        assert_eq!(
            run(&world, 0..8),
            counts(&[("Compiled { captured: true }", 8)])
        );
        assert_eq!(world.loads.load(Ordering::SeqCst), 1);
    }
}
