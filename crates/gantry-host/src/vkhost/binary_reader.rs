//! A thread that reads the bytes of binaries the driver held and gives them to
//! the store, so that the thread creating pipelines only takes the handles.

use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};
use std::thread::JoinHandle;

use gantry_host_api::pipeline_binary::{PipelineBinary, PipelineBinaryStore, PipelineContent};

use crate::pipeline_binary::{Binary, BinarySet, Key};

/// Sets that may wait. A creator that finds the line full waits for room.
const WAITING: usize = 64;

pub(super) fn to_stored(binary: Binary) -> PipelineBinary {
    PipelineBinary {
        key: binary.key.as_bytes().to_vec(),
        data: binary.data,
    }
}

/// The binaries of one pipeline, still to be read.
pub(super) struct Held {
    pub(super) set: BinarySet,
    pub(super) key: Key,
    pub(super) content: PipelineContent,
}

impl Held {
    fn store(self, store: &dyn PipelineBinaryStore) {
        if let Ok(binaries) = self.set.read() {
            store.save(
                self.key.as_bytes(),
                &self.content,
                binaries.into_iter().map(to_stored).collect(),
            );
        }
    }
}

enum Job {
    Store(Box<Held>),
    /// Answered once everything sent before has reached the store.
    Reached(SyncSender<()>),
}

struct Running {
    jobs: SyncSender<Job>,
    thread: JoinHandle<()>,
}

/// The reading thread, started with the first set.
#[derive(Default)]
pub(super) struct Reader(RwLock<OnceLock<Option<Running>>>);

impl Reader {
    pub(super) fn send(&self, held: Held, store: &Arc<dyn PipelineBinaryStore>) {
        let running = self.0.read().unwrap_or_else(PoisonError::into_inner);
        let running = running.get_or_init(|| {
            let (jobs, waiting) = sync_channel(WAITING);
            let store = Arc::clone(store);
            std::thread::Builder::new()
                .name("pipeline-binaries".into())
                .spawn(move || {
                    while let Ok(job) = waiting.recv() {
                        match job {
                            Job::Store(held) => held.store(&*store),
                            Job::Reached(answer) => drop(answer.send(())),
                        }
                    }
                })
                .ok()
                .map(|thread| Running { jobs, thread })
        });
        match running {
            Some(running) => {
                // The thread ends only when the sender is dropped.
                let _ = running.jobs.send(Job::Store(Box::new(held)));
            }
            // No thread: read here.
            None => held.store(&**store),
        }
    }

    /// Wait until everything sent so far is with the store.
    pub(super) fn wait(&self) {
        let (answer, reached) = sync_channel(1);
        let running = self.0.read().unwrap_or_else(PoisonError::into_inner);
        if let Some(Some(running)) = running.get() {
            if running.jobs.send(Job::Reached(answer)).is_ok() {
                let _ = reached.recv();
            }
        }
    }

    /// Hand over what waits and end the thread.
    pub(super) fn finish(&mut self) {
        let cell = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(Some(running)) = cell.take() {
            drop(running.jobs);
            let _ = running.thread.join();
        }
    }
}
