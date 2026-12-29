use std::time::{Duration, Instant};

use super::*;

/// Jobs over a queue that notes the values it takes.
fn jobs() -> (Jobs, Arc<Mutex<Vec<u64>>>) {
    let taken = Arc::new(Mutex::new(Vec::new()));
    let queue = Arc::clone(&taken);
    let jobs = Jobs::start(Box::new(move |value, _| {
        queue.lock().unwrap().push(value);
        Ok(Duration::ZERO)
    }))
    .unwrap();
    (jobs, taken)
}

fn job(ordered: bool, held: bool) -> BindJob {
    BindJob {
        entries: 1,
        ordered,
        held,
        ..BindJob::default()
    }
}

/// Wait for the thread to have taken `count` jobs.
fn until(taken: &Mutex<Vec<u64>>, count: usize) {
    let start = Instant::now();
    while taken.lock().unwrap().len() < count {
        assert!(start.elapsed() < Duration::from_secs(10), "no job arrives");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn jobs_reach_the_queue_in_order_and_only_ordered_ones_are_waited_for() {
    let (jobs, taken) = jobs();
    assert_eq!(jobs.push(job(true, false)), 1);
    assert_eq!(jobs.push(job(false, false)), 2);
    jobs.wait_submitted(2, jobs.failures()).unwrap();
    assert_eq!(*taken.lock().unwrap(), [1, 2]);
    assert_eq!(jobs.ordered_submitted(), 1);
    assert_eq!((jobs.queued(), jobs.counts()), (2, (2, 0)));
}

#[test]
fn a_refused_job_stays_first_and_each_wait_tries_it_once() {
    let (jobs, taken) = jobs();
    jobs.fail_next(u32::MAX);
    let refused = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    let before = jobs.failures();
    jobs.push(job(true, false));
    assert_eq!(jobs.wait_ordered(before), refused);
    assert_eq!(jobs.failures(), 1);
    assert_eq!(jobs.wait_ordered(jobs.failures()), refused);
    assert_eq!(jobs.failures(), 2);
    assert_eq!(jobs.ordered_submitted(), 0);
    jobs.fail_next(0);
    jobs.push(job(true, false));
    jobs.wait_ordered(jobs.failures()).unwrap();
    assert_eq!(*taken.lock().unwrap(), [1, 2]);
}

#[test]
fn a_held_job_goes_with_a_submission_a_wait_or_an_ordered_job() {
    let (mut jobs, taken) = jobs();
    for _ in 0..4 {
        jobs.push(job(false, true));
    }
    assert!(taken.lock().unwrap().is_empty());
    jobs.submitted_work();
    until(&taken, 1);
    jobs.wait_submitted(2, jobs.failures()).unwrap();
    assert_eq!(*taken.lock().unwrap(), [1, 2]);
    jobs.push(job(true, false));
    jobs.wait_ordered(jobs.failures()).unwrap();
    assert_eq!(jobs.ordered_submitted(), 5);
    jobs.push(job(false, true));
    jobs.stop();
    assert_eq!(*taken.lock().unwrap(), [1, 2, 3, 4, 5, 6]);
}
