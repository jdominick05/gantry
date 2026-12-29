//! The thread that makes a host's sparse binds.
//!
//! `vkQueueBindSparse` may block for as long as it takes the driver to set the
//! mappings up, so no caller makes it. Jobs reach the bind queue in the order
//! they were pushed, each waits on the bind timeline for the one before it,
//! and each signals the next value. A queue does not order sparse binds, and a
//! value of this timeline is what "bound" means.
//!
//! The queue is one of its own where the device has one, or else the queue the
//! host submits to, under that queue's lock. Nothing else differs, except that
//! work on a shared queue waits behind a bind, which a budget can spread out.
//!
//! Nothing waits for a job that the thread has not yet handed to the queue: a
//! caller that has to order something behind one first waits here, on the CPU,
//! for that. So no submission waits for a value that nothing will signal.
//!
//! `vkDeviceWaitIdle` alone is not taken to cover binds: on one driver with a
//! second queue, memory freed behind a bind was still held after it, as it
//! would be had it returned with the bind timeline behind. Whatever releases
//! what a bind names is gated on the timeline, and whatever claims the host is
//! idle waits for it.
//!
//! A job the driver refuses stays at the front and is tried again at the next
//! push, submission or wait.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
#[cfg(test)]
use gantry_host_api::sparse::TileBind;

use super::OwnedSemaphore;

mod gap;

/// The binds of one image.
#[derive(Default)]
pub(super) struct ImageBinds {
    pub(super) levels: Vec<vk::SparseImageMemoryBind>,
    pub(super) opaque: Vec<vk::SparseMemoryBind>,
}

/// One `vkQueueBindSparse`.
#[derive(Default)]
pub(super) struct BindJob {
    pub(super) images: BTreeMap<vk::Image, ImageBinds>,
    /// The rectangles of tiles it binds, for the statistics.
    pub(super) entries: u64,
    /// The tiles in them.
    pub(super) tiles: u64,
    #[cfg(test)]
    pub(super) rectangles: Vec<TileBind>,
    /// The host-timeline value of the work submitted before the job was made,
    /// which it runs after.
    pub(super) host_wait: u64,
    /// The waits of a fenced mapping.
    pub(super) waits: Vec<(Arc<OwnedSemaphore>, u64)>,
    /// The fence of a fenced mapping.
    pub(super) signal: Option<(Arc<OwnedSemaphore>, u64)>,
    /// Later submissions wait for this job.
    pub(super) ordered: bool,
    /// A submission has yet to let it go (the bind budget).
    pub(super) held: bool,
}

#[derive(Default)]
struct State {
    jobs: VecDeque<(u64, BindJob)>,
    /// The value of the newest job, and of the newest ordered one.
    queued: u64,
    ordered_queued: u64,
    /// The value of the newest job the queue has taken.
    submitted: u64,
    /// Attempts that failed, and what the last one returned.
    failed: u64,
    error: vk::Result,
    /// The job at the front failed and waits to be asked for again.
    stalled: bool,
    stop: bool,
    /// Entries of the binds the queue has taken.
    binds: u64,
    times: Times,
    /// The semaphores of jobs that may not have run yet, which keeps them.
    alive: Vec<(u64, Vec<Arc<OwnedSemaphore>>)>,
    #[cfg(test)]
    fail_binds: u32,
    /// The next bind takes this much longer, as one of a slow driver does.
    #[cfg(test)]
    delay: std::time::Duration,
    #[cfg(test)]
    issued: Vec<TileBind>,
}

impl State {
    /// Let every job up to `value` go.
    fn release(&mut self, value: u64) {
        for (_, job) in self.jobs.iter_mut().take_while(|(at, _)| *at <= value) {
            job.held = false;
        }
    }
}

/// Where the bind thread's time went, and that of whoever waited for it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Times {
    pub(super) calls: u64,
    pub(super) call_micros: u64,
    pub(super) call_micros_max: u64,
    pub(super) queue_lock_micros: u64,
    /// Tiles the queue has taken, and the images each job named, summed over the jobs.
    pub(super) tiles: u64,
    pub(super) images: u64,
    pub(super) held: u64,
    pub(super) held_micros: u64,
    pub(super) held_micros_max: u64,
}

fn micros(time: Duration) -> u64 {
    u64::try_from(time.as_micros()).unwrap_or(u64::MAX)
}

/// Hands the job that signals a value to the queue, and says how long it waited for the queue.
type Bind = Box<dyn Fn(u64, &BindJob) -> Result<Duration, vk::Result> + Send + Sync>;

struct Shared {
    bind: Bind,
    state: Mutex<State>,
    /// The thread waits here.
    work: Condvar,
    /// Callers wait here.
    done: Condvar,
    /// The newest ordered job the queue has taken.
    ordered_submitted: AtomicU64,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn run(&self) {
        let mut state = self.state();
        loop {
            let ready = !state.stalled && state.jobs.front().is_some_and(|(_, job)| !job.held);
            if !ready {
                if state.stop {
                    return;
                }
                state = self
                    .work
                    .wait(state)
                    .unwrap_or_else(|poison| poison.into_inner());
                continue;
            }
            let Some((value, job)) = state.jobs.pop_front() else {
                continue;
            };
            #[cfg(test)]
            let injected = state.fail_binds > 0;
            #[cfg(test)]
            if injected {
                state.fail_binds -= 1;
            }
            #[cfg(not(test))]
            let injected = false;
            #[cfg(test)]
            let delay = std::mem::take(&mut state.delay);
            drop(state);
            let started = Instant::now();
            #[cfg(test)]
            std::thread::sleep(delay);
            let result = if injected {
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            } else {
                (self.bind)(value, &job)
            };
            let took = started.elapsed();
            state = self.state();
            let queue_wait = *result.as_ref().unwrap_or(&Duration::ZERO);
            let call = micros(took.saturating_sub(queue_wait));
            let times = &mut state.times;
            times.calls += 1;
            times.call_micros += call;
            times.call_micros_max = times.call_micros_max.max(call);
            times.queue_lock_micros += micros(queue_wait);
            match result {
                Ok(_) => {
                    state.submitted = value;
                    state.binds += job.entries;
                    state.times.tiles += job.tiles;
                    state.times.images += job.images.len() as u64;
                    #[cfg(test)]
                    {
                        state.issued = job.rectangles;
                    }
                    if job.ordered {
                        self.ordered_submitted.store(value, Ordering::Release);
                    }
                    let kept = job
                        .waits
                        .into_iter()
                        .chain(job.signal)
                        .map(|(semaphore, _)| semaphore)
                        .collect();
                    state.alive.push((value, kept));
                }
                Err(error) => {
                    state.failed += 1;
                    state.error = error;
                    state.stalled = true;
                    state.jobs.push_front((value, job));
                    eprintln!(
                        "[sparse] bind failed ({error:?}), {} so far; the changes stay recorded",
                        state.failed
                    );
                }
            }
            self.done.notify_all();
        }
    }
}

/// The jobs of a host and the thread that hands them to a queue, in order.
/// This part knows no device.
pub(super) struct Jobs {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Jobs {
    fn start(bind: Bind) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            bind,
            state: Mutex::default(),
            work: Condvar::new(),
            done: Condvar::new(),
            ordered_submitted: AtomicU64::new(0),
        });
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("gantry-sparse-bind".into())
            .spawn(move || worker.run())?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// Queue `job` and return the value it signals. An ordered job lets every
    /// held one before it go, since submissions will wait for it.
    pub(super) fn push(&self, job: BindJob) -> u64 {
        let mut state = self.shared.state();
        state.queued += 1;
        let value = state.queued;
        let ordered = job.ordered;
        state.jobs.push_back((value, job));
        if ordered {
            state.ordered_queued = value;
            state.release(value);
        }
        state.stalled = false;
        self.shared.work.notify_one();
        value
    }

    /// Let one held job go, and try a failed one again (unless the device is lost).
    pub(super) fn submitted_work(&self) {
        let mut state = self.shared.state();
        if state.failed > 0 && state.error == vk::Result::ERROR_DEVICE_LOST {
            return;
        }
        if let Some((_, job)) = state.jobs.iter_mut().find(|(_, job)| job.held) {
            job.held = false;
        }
        if !state.jobs.is_empty() {
            state.stalled = false;
            self.shared.work.notify_one();
        }
    }

    /// How many attempts have failed.
    pub(super) fn failures(&self) -> u64 {
        self.shared.state().failed
    }

    /// Wait until the queue has taken every job up to `value`, or until an
    /// attempt has failed since [`Binder::failures`] returned `failures`. A
    /// job that failed before then is tried again (except after device loss).
    pub(super) fn wait_submitted(&self, value: u64, failures: u64) -> Result<(), vk::Result> {
        let mut state = self.shared.state();
        if state.submitted >= value {
            return Ok(());
        }
        if state.failed > 0 && state.error == vk::Result::ERROR_DEVICE_LOST {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        state.release(value);
        self.shared.work.notify_one();
        while state.submitted < value {
            if state.failed > failures
                || (state.failed > 0 && state.error == vk::Result::ERROR_DEVICE_LOST)
            {
                return Err(state.error);
            }
            if state.stalled {
                state.stalled = false;
                self.shared.work.notify_one();
            }
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(|poison| poison.into_inner());
        }
        Ok(())
    }

    /// Wait until the queue has taken every job submissions have to wait for.
    #[cfg(test)]
    pub(super) fn wait_ordered(&self, failures: u64) -> Result<(), vk::Result> {
        let ordered = self.shared.state().ordered_queued;
        self.wait_submitted(ordered, failures)
    }

    /// The value of the newest job the queue has taken.
    pub(super) fn submitted(&self) -> u64 {
        self.shared.state().submitted
    }

    /// The value of the newest job that submissions have to wait for, queued or taken.
    pub(super) fn ordered_queued(&self) -> u64 {
        self.shared.state().ordered_queued
    }

    /// Count a caller that was held back for `time` until the queue had a job.
    pub(super) fn held_back(&self, time: Duration) {
        let time = micros(time);
        let times = &mut self.shared.state().times;
        times.held += 1;
        times.held_micros += time;
        times.held_micros_max = times.held_micros_max.max(time);
    }

    /// Where the time went so far.
    pub(super) fn times(&self) -> Times {
        self.shared.state().times
    }

    /// The value of the newest job.
    pub(super) fn queued(&self) -> u64 {
        self.shared.state().queued
    }

    /// The newest ordered job that submissions have to wait for.
    pub(super) fn ordered_submitted(&self) -> u64 {
        self.shared.ordered_submitted.load(Ordering::Acquire)
    }

    /// Forget the semaphores of the jobs that the bind timeline, at
    /// `completed`, has passed.
    fn ran(&self, completed: u64) {
        self.shared.state().alive.retain(|(at, _)| *at > completed);
    }

    /// The entries bound and the attempts that failed.
    pub(super) fn counts(&self) -> (u64, u64) {
        let state = self.shared.state();
        (state.binds, state.failed)
    }

    #[cfg(test)]
    pub(super) fn fail_next(&self, count: u32) {
        self.shared.state().fail_binds = count;
    }

    #[cfg(test)]
    pub(super) fn delay_next(&self, delay: Duration) {
        self.shared.state().delay = delay;
    }

    #[cfg(test)]
    pub(super) fn issued(&self) -> Vec<TileBind> {
        self.shared.state().issued.clone()
    }

    /// Hand over what is queued and end the thread. A job that fails stays
    /// unbound.
    pub(super) fn stop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        {
            let mut state = self.shared.state();
            state.release(u64::MAX);
            state.stalled = false;
            state.stop = true;
            self.shared.work.notify_one();
        }
        // A thread that panicked has nothing left to hand over.
        let _ = thread.join();
    }
}

impl Drop for Jobs {
    fn drop(&mut self) {
        self.stop();
    }
}

/// What a job needs of the device to reach its queue.
struct BindQueue {
    device: Arc<ash::Device>,
    queue: vk::Queue,
    lock: Arc<Mutex<()>>,
    /// The bind timeline.
    timeline: vk::Semaphore,
    host_timeline: vk::Semaphore,
    watch: std::sync::mpsc::Sender<Option<gap::Watched>>,
    #[cfg(test)]
    lag: Arc<Lag>,
}

/// For tests: a bind queue that is done later than it is idle, which some
/// drivers' second queue is and a device with one queue never is. A late job
/// signals `done`, and a thread of its own passes that on from the host, so
/// that no queue waits for the signal.
#[cfg(test)]
#[derive(Default)]
struct Lag {
    millis: AtomicU64,
    done: vk::Semaphore,
    /// The newest relay, which joins the one before it, so that the values
    /// are signalled in order.
    newest: Mutex<Option<JoinHandle<()>>>,
}

#[cfg(test)]
impl BindQueue {
    /// Signal the fence and the bind timeline `late` after the bind has run.
    fn relay(
        &self,
        value: u64,
        fence: Option<(Arc<OwnedSemaphore>, u64)>,
        late: std::time::Duration,
    ) {
        let device = Arc::clone(&self.device);
        let (done, timeline) = (self.lag.done, self.timeline);
        let mut newest = self.lag.newest.lock().unwrap();
        let earlier = newest.take();
        *newest = Some(std::thread::spawn(move || {
            let (semaphores, values) = ([done], [value]);
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: the binder outlives its relays, and so do the
            // semaphores; each value is signalled once, in order.
            unsafe {
                device.wait_semaphores(&info, u64::MAX).unwrap();
                std::thread::sleep(late);
                if let Some(earlier) = earlier {
                    earlier.join().unwrap();
                }
                let fence = fence.as_ref().map(|(fence, at)| (fence.raw(), *at));
                for (semaphore, value) in fence.into_iter().chain([(timeline, value)]) {
                    let signal = vk::SemaphoreSignalInfo::default()
                        .semaphore(semaphore)
                        .value(value);
                    device.signal_semaphore(&signal).unwrap();
                }
            }
        }));
    }
}

impl BindQueue {
    fn bind(&self, value: u64, job: &BindJob) -> Result<Duration, vk::Result> {
        let levels: Vec<vk::SparseImageMemoryBindInfo<'_>> = job
            .images
            .iter()
            .filter(|(_, binds)| !binds.levels.is_empty())
            .map(|(&image, binds)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(image)
                    .binds(&binds.levels)
            })
            .collect();
        let opaque: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = job
            .images
            .iter()
            .filter(|(_, binds)| !binds.opaque.is_empty())
            .map(|(&image, binds)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(image)
                    .binds(&binds.opaque)
            })
            .collect();
        let (mut waits, mut wait_values) = (Vec::new(), Vec::new());
        if value > 1 {
            waits.push(self.timeline);
            wait_values.push(value - 1);
        }
        if job.host_wait > 0 {
            waits.push(self.host_timeline);
            wait_values.push(job.host_wait);
        }
        for (semaphore, at) in &job.waits {
            waits.push(semaphore.raw());
            wait_values.push(*at);
        }
        let (mut signals, mut signal_values) = (vec![self.timeline], vec![value]);
        if let Some((semaphore, at)) = &job.signal {
            signals.push(semaphore.raw());
            signal_values.push(*at);
        }
        #[cfg(test)]
        let late = std::time::Duration::from_millis(self.lag.millis.load(Ordering::Relaxed));
        #[cfg(test)]
        if !late.is_zero() {
            (signals, signal_values) = (vec![self.lag.done], vec![value]);
        }
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits)
            .signal_semaphores(&signals)
            .image_binds(&levels)
            .image_opaque_binds(&opaque)
            .push_next(&mut timeline);
        // Only the queue is locked, not the images, so other calls may record
        // with them and make views of them while this one runs. Vulkan: "All
        // commands support being called concurrently from multiple threads,
        // but certain parameters, or components of parameters are defined to
        // be externally synchronized" (Threading Behavior), and for
        // vkQueueBindSparse those are `queue` and `fence` alone. The 1.3.204
        // registry listed the images too; 1.3.239 does not. What is left is on
        // the GPU
        // (Sparse Resources): "Applications must use synchronization
        // primitives to guarantee that other queues do not access ranges of
        // memory concurrently with a binding change. Applications can access
        // other ranges of the same resource while a bind operation is
        // executing." `update_tile_mappings_fenced` passes the first on to its
        // caller.
        let asked = Instant::now();
        let _queue = self
            .lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let queue_wait = asked.elapsed();
        let issued = Instant::now();
        // SAFETY: the host keeps every image, memory and semaphore of a job
        // until the bind timeline passes its value, and the queue is used
        // under its lock.
        unsafe {
            self.device
                .queue_bind_sparse(self.queue, &[info], vk::Fence::null())
        }?;
        #[cfg(test)]
        if !late.is_zero() {
            let fence = job.signal.as_ref();
            let fence = fence.map(|(fence, at)| (Arc::clone(fence), *at));
            self.relay(value, fence, late);
        }
        // A watcher that has ended measures nothing; the bind is made all the same.
        let _ = self.watch.send(Some(gap::Watched {
            waits,
            wait_values,
            keep: job
                .waits
                .iter()
                .map(|(fence, _)| Arc::clone(fence))
                .collect(),
            value,
            issued,
        }));
        Ok(queue_wait)
    }
}

/// The bind thread of one host, with its timeline.
pub(super) struct Binder {
    jobs: Jobs,
    device: Arc<ash::Device>,
    queue_lock: Arc<Mutex<()>>,
    timeline: vk::Semaphore,
    watch: gap::Watch,
    #[cfg(test)]
    lag: Arc<Lag>,
}

impl std::ops::Deref for Binder {
    type Target = Jobs;

    fn deref(&self) -> &Jobs {
        &self.jobs
    }
}

impl Binder {
    /// Start a thread that binds on `queue`, which `queue_lock` synchronises.
    pub(super) fn new(
        device: Arc<ash::Device>,
        queue: vk::Queue,
        queue_lock: Arc<Mutex<()>>,
        host_timeline: vk::Semaphore,
    ) -> Result<Self, vk::Result> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the device has timeline semaphores, which the host requires.
        let timeline = unsafe { device.create_semaphore(&info, None) }?;
        #[cfg(test)]
        let lag = Arc::new(Lag {
            // SAFETY: as for the bind timeline above.
            done: unsafe { device.create_semaphore(&info, None) }?,
            ..Lag::default()
        });
        let fail = |()| {
            // SAFETY: nothing uses the semaphore.
            unsafe { device.destroy_semaphore(timeline, None) };
            vk::Result::ERROR_OUT_OF_HOST_MEMORY
        };
        let watch = gap::Watch::start(Arc::clone(&device), timeline).map_err(|_| fail(()))?;
        let target = BindQueue {
            watch: watch.sender(),
            #[cfg(test)]
            lag: Arc::clone(&lag),
            device: Arc::clone(&device),
            queue,
            lock: Arc::clone(&queue_lock),
            timeline,
            host_timeline,
        };
        let jobs = Jobs::start(Box::new(move |value, job| target.bind(value, job)));
        let jobs = match jobs {
            Ok(jobs) => jobs,
            Err(_) => {
                // The watcher goes before the semaphore it may wait on.
                let mut watch = watch;
                watch.stop();
                return Err(fail(()));
            }
        };
        Ok(Self {
            jobs,
            device,
            queue_lock,
            timeline,
            watch,
            #[cfg(test)]
            lag,
        })
    }

    /// End every bind from now on `late` after the queue is done with it.
    #[cfg(test)]
    pub(super) fn set_lag(&self, late: std::time::Duration) {
        let millis = late.as_millis() as u64;
        self.lag.millis.store(millis, Ordering::Relaxed);
    }

    pub(super) fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// What the binds the queue has run added after what they waited for.
    pub(super) fn gaps(&self) -> gap::Gaps {
        self.watch.gaps()
    }

    pub(super) fn queue_lock(&self) -> &Arc<Mutex<()>> {
        &self.queue_lock
    }

    /// The bind timeline's value: every job up to it has run, propagating any
    /// Vulkan error (such as `VK_ERROR_DEVICE_LOST`) so callers can report it.
    pub(super) fn poll_completed(&self) -> Result<u64, vk::Result> {
        // SAFETY: the semaphore lives as long as this binder.
        let completed = unsafe { self.device.get_semaphore_counter_value(self.timeline) }?;
        self.jobs.ran(completed);
        Ok(completed)
    }

    /// The bind timeline's value: every job up to it has run.
    #[cfg(test)]
    pub(super) fn completed(&self) -> u64 {
        self.poll_completed().unwrap_or(0)
    }

    /// Wait until the bind timeline has `value`, a job the queue has taken.
    pub(super) fn wait_ran(&self, value: u64) -> Result<(), vk::Result> {
        let (semaphores, values) = ([self.timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the semaphore lives as long as this binder.
        unsafe { self.device.wait_semaphores(&info, u64::MAX) }
    }

    /// [`Jobs::stop`], then wait for the binds the queue took. What they name
    /// may be released after this and a `vkDeviceWaitIdle`.
    pub(super) fn stop(&mut self) -> Result<(), vk::Result> {
        self.jobs.stop();
        // A lost device runs nothing any more; return the Vulkan result so
        // `VkHost::drop` can report `ERROR_DEVICE_LOST` before touching the device.
        let res = self.wait_ran(self.jobs.submitted());
        self.watch.stop();
        #[cfg(test)]
        if let Some(newest) = self.lag.newest.lock().unwrap().take() {
            newest.join().unwrap();
        }
        res
    }
}

impl Drop for Binder {
    fn drop(&mut self) {
        let _ = self.stop();
        self.jobs.shared.state().alive.clear();
        // SAFETY: the thread is gone and its binds have run.
        unsafe {
            self.device.destroy_semaphore(self.timeline, None);
            #[cfg(test)]
            self.device.destroy_semaphore(self.lag.done, None);
        }
    }
}

#[cfg(test)]
mod tests;
