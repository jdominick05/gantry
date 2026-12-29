//! What each bind adds once it can start: the time from the moment the last thing it waits for
//! is done until the bind is. A thread of its own watches the semaphores, so that nothing else
//! waits for the measurement.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;

use super::super::OwnedSemaphore;
use super::micros;

/// How long one wait lasts before the thread looks whether it is to end.
const LOOK_EVERY_NANOS: u64 = 50_000_000;

/// A bind the queue has taken.
pub(super) struct Watched {
    /// The semaphores and values it waits for.
    pub(super) waits: Vec<vk::Semaphore>,
    pub(super) wait_values: Vec<u64>,
    /// Keeps those among them that a caller may destroy.
    pub(super) keep: Vec<Arc<OwnedSemaphore>>,
    /// The value of the bind timeline that says it is done.
    pub(super) value: u64,
    /// When it was handed to the driver.
    pub(super) issued: Instant,
}

/// The time the binds took, in all and the longest.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Gaps {
    pub(crate) micros: u64,
    pub(crate) micros_max: u64,
}

pub(super) struct Watch {
    jobs: Sender<Option<Watched>>,
    gaps: Arc<Mutex<Gaps>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

struct Watcher {
    device: Arc<ash::Device>,
    /// The bind timeline.
    timeline: vk::Semaphore,
    gaps: Arc<Mutex<Gaps>>,
    stop: Arc<AtomicBool>,
}

impl Watch {
    pub(super) fn start(
        device: Arc<ash::Device>,
        timeline: vk::Semaphore,
    ) -> std::io::Result<Self> {
        let (jobs, taken) = mpsc::channel();
        let gaps = Arc::new(Mutex::new(Gaps::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let watcher = Watcher {
            device,
            timeline,
            gaps: Arc::clone(&gaps),
            stop: Arc::clone(&stop),
        };
        let thread = std::thread::Builder::new()
            .name("gantry-bind-watch".into())
            .spawn(move || watcher.run(&taken))?;
        Ok(Self {
            jobs,
            gaps,
            stop,
            thread: Some(thread),
        })
    }

    /// Where the bind thread puts what it has handed to the queue.
    pub(super) fn sender(&self) -> Sender<Option<Watched>> {
        self.jobs.clone()
    }

    pub(super) fn gaps(&self) -> Gaps {
        *self.gaps.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// End the thread. It no longer touches a semaphore when this returns.
    pub(super) fn stop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        self.stop.store(true, Ordering::Release);
        let _ = self.jobs.send(None);
        // A thread that panicked measures nothing any more.
        let _ = thread.join();
    }
}

impl Watcher {
    fn run(&self, taken: &Receiver<Option<Watched>>) {
        let mut previous: Option<Instant> = None;
        while let Ok(Some(job)) = taken.recv() {
            let Some(done) = self.time(&job, previous) else {
                return;
            };
            previous = Some(done);
        }
    }

    /// Count `job`, and say when it was done; `None` once nothing can be waited for.
    fn time(&self, job: &Watched, previous: Option<Instant>) -> Option<Instant> {
        // Binds run one after another, so none starts before the one before it is done.
        let ready = if self.reached(&job.waits, &job.wait_values, 0)? {
            previous.map_or(job.issued, |done| done.max(job.issued))
        } else {
            self.wait(&job.waits, &job.wait_values)?;
            Instant::now()
        };
        self.wait(&[self.timeline], &[job.value])?;
        let done = Instant::now();
        let gap = micros(done.saturating_duration_since(ready));
        let mut gaps = self.gaps.lock().unwrap_or_else(PoisonError::into_inner);
        gaps.micros += gap;
        gaps.micros_max = gaps.micros_max.max(gap);
        Some(done)
    }

    fn wait(&self, semaphores: &[vk::Semaphore], values: &[u64]) -> Option<()> {
        while !self.reached(semaphores, values, LOOK_EVERY_NANOS)? {
            if self.stop.load(Ordering::Acquire) {
                return None;
            }
        }
        Some(())
    }

    /// Whether every value is reached within `nanos`; `None` if the wait fails, as on a lost
    /// device.
    fn reached(&self, semaphores: &[vk::Semaphore], values: &[u64], nanos: u64) -> Option<bool> {
        if semaphores.is_empty() {
            return Some(true);
        }
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(semaphores)
            .values(values);
        // SAFETY: the host's and the binder's timelines outlive this thread, and the job keeps
        // the others.
        match unsafe { self.device.wait_semaphores(&info, nanos) } {
            Ok(()) => Some(true),
            Err(vk::Result::TIMEOUT) => Some(false),
            Err(_) => None,
        }
    }
}
