//! Marks that the GPU writes as it reaches the start and the end of each submission of command
//! lists, so that the report on a lost device can name the submissions in flight without asking
//! a fence.
//!
//! `VK_AMD_buffer_marker`, with no barrier and no other dependency: nothing waits for a mark.
//! Where the device has no such extension, or with `GANTRY_SUBMIT_MARKERS=0`, there are none
//! and nothing else differs.
//!
//! A mark is also written after each command list but the last, up to [`BETWEEN`] of them, so
//! that a submission in flight can be narrowed to the lists that had not ended.
//! `GANTRY_SUBMIT_MARKERS=submits` leaves these out.
//!
//! What a report can conclude, given that one queue runs several submissions at once:
//!
//! - start set: the queue's front end reached the submission, its semaphore waits satisfied;
//! - end set: this submission and every one before it on the queue had finished;
//! - start set, end unset: the submission was in flight. That does not say that it is at fault:
//!   the one at fault is among all that are so, and an end also waits for every earlier
//!   submission;
//! - start unset: not reached, or the write had not left the GPU's caches when it stopped. A set
//!   mark proves more than an unset one.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gantry_host_api::loss::OpenListCalls;
use gantry_host_api::FenceId;

use super::call_marks;
use crate::context::Context;
use crate::resources::{Allocator, Buffer, MemoryKind};

/// Submissions that can be marked at once. One beyond that is submitted without marks.
pub(super) const SLOTS: usize = 512;
/// Marks between the lists of one submission.
pub(super) const BETWEEN: usize = 7;
/// Words and command buffers of one slot: the start, the end, and the marks between.
const STRIDE: usize = 2 + BETWEEN;
/// Lines of a report about submissions that started and did not end, and that did not start.
const SHOWN_OPEN: usize = 32;
const SHOWN_NOT_REACHED: usize = 8;

/// What the host remembers of one marked submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Record {
    /// The host's timeline value of the submission.
    pub(super) serial: u64,
    pub(super) lists: usize,
    pub(super) wait: Option<(FenceId, u64)>,
    pub(super) signal: Option<(FenceId, u64)>,
}

pub(super) enum Markers {
    /// Turned off by the switch.
    Off,
    /// The device cannot, or the memory or the command buffers could not be made.
    NotAvailable,
    On(Box<Ring>),
}

pub(super) struct Ring {
    pool: vk::CommandPool,
    /// Per slot: the lists that write the start mark, the end mark and the marks between,
    /// each recorded once. Without marks between, those entries are null.
    commands: Vec<[vk::CommandBuffer; STRIDE]>,
    per_list: bool,
    buffer: Buffer,
    /// The mapped address of `buffer`: `STRIDE` words per slot, in the order of `commands`.
    words: u64,
    records: Mutex<Vec<Option<Record>>>,
}

impl Ring {
    fn records(&self) -> MutexGuard<'_, Vec<Option<Record>>> {
        self.records
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn word(&self, slot: usize, mark: usize) -> *mut u32 {
        // In range: `buffer` holds `STRIDE` words for every slot.
        (self.words as *mut u32).wrapping_add(slot * STRIDE + mark)
    }

    /// Which words of `slot` are set now.
    fn marks(&self, slot: usize) -> [bool; STRIDE] {
        // SAFETY: the words are in the mapped buffer; the device may write them at any time,
        // which is why the read is volatile.
        std::array::from_fn(|mark| unsafe { self.word(slot, mark).read_volatile() != 0 })
    }
}

impl Markers {
    pub(super) fn new(context: &Context, allocator: &Allocator) -> Self {
        if context.submit_markers_off {
            return Self::Off;
        }
        let Some(loader) = context.buffer_marker.as_ref() else {
            return Self::NotAvailable;
        };
        match Ring::new(context, loader, allocator) {
            Ok(ring) => Self::On(Box::new(ring)),
            Err(error) => {
                eprintln!("[gantry] submission markers not made: {error}");
                Self::NotAvailable
            }
        }
    }

    /// For the first line of a loss report.
    pub(super) fn state(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::NotAvailable => "not available",
            Self::On(_) => "on",
        }
    }

    /// The lists to put around and between those of the submission `record` describes.
    /// `completed` is a host timeline value the GPU is known to have finished. `None` when
    /// there are no markers, or the slot's last submission may still be running.
    pub(super) fn begin(&self, record: Record, completed: u64) -> Option<Marks> {
        let Self::On(ring) = self else {
            return None;
        };
        let slot = (record.serial % SLOTS as u64) as usize;
        let mut records = ring.records();
        if records[slot].is_some_and(|old| old.serial > completed) {
            return None;
        }
        // SAFETY: the words are in the mapped buffer, and the slot's last submission has
        // finished, so the device does not write them.
        unsafe {
            for mark in 0..STRIDE {
                ring.word(slot, mark).write_volatile(0);
            }
        }
        records[slot] = Some(record);
        let commands = ring.commands[slot];
        let between = if ring.per_list {
            marks_between(record.lists)
        } else {
            0
        };
        Some(Marks { commands, between })
    }

    /// The submission `serial` was not made after all.
    pub(super) fn cancel(&self, serial: u64) {
        let Self::On(ring) = self else {
            return;
        };
        let slot = (serial % SLOTS as u64) as usize;
        let mut records = ring.records();
        if records[slot].is_some_and(|r| r.serial == serial) {
            records[slot] = None;
        }
    }

    /// Each remembered submission with its marks as they are now: whether it started, whether
    /// it ended, and with marks between, how many of its lists from the first had ended.
    pub(super) fn read(&self) -> Vec<(Record, bool, bool, Option<usize>)> {
        let Self::On(ring) = self else {
            return Vec::new();
        };
        ring.records()
            .iter()
            .enumerate()
            .filter_map(|(slot, record)| {
                let marks = ring.marks(slot);
                record.map(|r| {
                    let lists_ended = ring.per_list.then(|| lists_ended(r.lists, &marks));
                    (r, marks[0], marks[1], lists_ended)
                })
            })
            .collect()
    }

    /// For a device test: each remembered submission with the number of words between its
    /// lists that the device has set. Unlike [`Markers::read`], an end mark says nothing here.
    #[cfg(test)]
    pub(super) fn set_between_lists(&self) -> Vec<(Record, usize)> {
        let Self::On(ring) = self else {
            return Vec::new();
        };
        ring.records()
            .iter()
            .enumerate()
            .filter_map(|(slot, record)| {
                record.map(|r| (r, set_between(r.lists, &ring.marks(slot))))
            })
            .collect()
    }

    pub(super) fn is_on(&self) -> bool {
        matches!(self, Self::On(_))
    }

    /// Release what the ring holds. The device is idle or lost.
    pub(super) fn destroy(&mut self, device: &ash::Device, allocator: &Allocator) {
        if let Self::On(ring) = std::mem::replace(self, Self::NotAvailable) {
            // SAFETY: the pool is this ring's, and nothing that uses its buffers is running.
            unsafe { device.destroy_command_pool(ring.pool, None) };
            allocator.destroy_buffer(ring.buffer);
        }
    }
}

impl Ring {
    fn new(
        context: &Context,
        loader: &ash::amd::buffer_marker::Device,
        allocator: &Allocator,
    ) -> anyhow::Result<Self> {
        let device = &context.device;
        let per_list = context.submit_markers_per_list;
        let buffer = allocator.create_staging_buffer(
            (SLOTS * STRIDE * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryKind::Readback,
        )?;
        let Some(words) = buffer.mapped() else {
            allocator.destroy_buffer(buffer);
            anyhow::bail!("the marker buffer is not mapped");
        };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(context.family);
        // SAFETY: a command pool of the queue family the submissions go to.
        let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                allocator.destroy_buffer(buffer);
                return Err(error.into());
            }
        };
        let used = if per_list { STRIDE } else { 2 };
        let record = || -> Result<Vec<[vk::CommandBuffer; STRIDE]>, vk::Result> {
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count((SLOTS * used) as u32);
            // SAFETY: `pool` was just made and is used by this thread only.
            let lists = unsafe { device.allocate_command_buffers(&allocate) }?;
            for (index, &list) in lists.iter().enumerate() {
                // Mark `index % used` of slot `index / used`: 0 is the start.
                let (slot, mark) = (index / used, index % used);
                let stage = if mark == 0 {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                };
                // SAFETY: a fresh primary command buffer; the offset is within the buffer and
                // four bytes apart from every other. Not one-time: a slot is submitted again
                // once its last submission has finished.
                unsafe {
                    device.begin_command_buffer(list, &vk::CommandBufferBeginInfo::default())?;
                    loader.cmd_write_buffer_marker(
                        list,
                        stage,
                        buffer.buffer,
                        ((slot * STRIDE + mark) * 4) as u64,
                        1,
                    );
                    device.end_command_buffer(list)?;
                }
            }
            Ok(lists
                .chunks_exact(used)
                .map(|slot| {
                    let mut commands = [vk::CommandBuffer::null(); STRIDE];
                    commands[..used].copy_from_slice(slot);
                    commands
                })
                .collect())
        };
        match record() {
            Ok(commands) => Ok(Self {
                pool,
                commands,
                words: words as u64,
                buffer,
                per_list,
                records: Mutex::new(vec![None; SLOTS]),
            }),
            Err(error) => {
                // SAFETY: nothing from the pool was submitted.
                unsafe { device.destroy_command_pool(pool, None) };
                allocator.destroy_buffer(buffer);
                Err(error.into())
            }
        }
    }
}

/// The lists of one submission to put around and between its own.
pub(super) struct Marks {
    commands: [vk::CommandBuffer; STRIDE],
    /// Marks to put between the submission's lists, after the first ones.
    between: usize,
}

impl Marks {
    pub(super) fn start(&self) -> vk::CommandBuffer {
        self.commands[0]
    }

    pub(super) fn end(&self) -> vk::CommandBuffer {
        self.commands[1]
    }

    /// The mark to put after list `index`, where one goes there.
    pub(super) fn after(&self, index: usize) -> Option<vk::CommandBuffer> {
        (index < self.between).then(|| self.commands[2 + index])
    }
}

/// The marks that go between the lists of a submission of `lists`.
pub(super) fn marks_between(lists: usize) -> usize {
    lists.saturating_sub(1).min(BETWEEN)
}

/// How many of the words between a submission's `lists` are set.
#[cfg(test)]
fn set_between(lists: usize, marks: &[bool; STRIDE]) -> usize {
    marks[2..]
        .iter()
        .take(marks_between(lists))
        .filter(|&&set| set)
        .count()
}

/// How many of a submission's `lists`, from the first, its marks show ended. `marks` are a
/// slot's words: start, end, then one after each list but the last.
fn lists_ended(lists: usize, marks: &[bool; STRIDE]) -> usize {
    if marks[1] {
        return lists;
    }
    marks[2..]
        .iter()
        .take(lists.saturating_sub(1))
        .take_while(|&&set| set)
        .count()
}

/// The report's lines from each submission and whether its start and end mark are set.
#[cfg(test)]
fn format_marks(entries: Vec<(Record, bool, bool, Option<usize>)>) -> Vec<String> {
    format_marks_with_calls(&entries, &BTreeMap::new())
}

/// The report's lines from each submission, its marks, and any per-call open-list details.
pub(super) fn format_marks_with_calls(
    entries: &[(Record, bool, bool, Option<usize>)],
    open_calls: &BTreeMap<u64, Vec<OpenListCalls>>,
) -> Vec<String> {
    let mut entries = entries.to_vec();
    entries.sort_unstable_by_key(|(r, ..)| r.serial);
    let newest_ended = entries
        .iter()
        .filter(|(_, _, ended, _)| *ended)
        .map(|(r, ..)| r.serial)
        .max()
        .unwrap_or(0);
    let open: Vec<(&Record, Option<usize>)> = entries
        .iter()
        .filter(|(_, started, ended, _)| *started && !*ended)
        .map(|(r, _, _, lists_ended)| (r, *lists_ended))
        .collect();
    let not_reached: Vec<&Record> = entries
        .iter()
        .filter(|(r, started, ended, _)| !*started && !*ended && r.serial > newest_ended)
        .map(|(r, ..)| r)
        .collect();
    let value = |v: Option<(FenceId, u64)>| {
        v.map_or_else(|| "none".to_owned(), |(f, value)| format!("{f:?}={value}"))
    };
    let line = |what: &str, r: &Record| {
        format!(
            "[vk-marker]   {what}: serial={} lists={} wait={} signal={}",
            r.serial,
            r.lists,
            value(r.wait),
            value(r.signal)
        )
    };
    let mut lines = vec![format!(
        "[vk-marker] newest ended serial={newest_ended} started_not_ended={} not_started={}",
        open.len(),
        not_reached.len()
    )];
    for &(r, lists_ended) in open.iter().take(SHOWN_OPEN) {
        let mut text = line("started, not ended", r);
        if let Some(ended) = lists_ended {
            text.push_str(&format!(" lists_ended={ended}"));
        }
        lines.push(text);
        if let Some(lists) = open_calls.get(&r.serial) {
            for list in lists {
                lines.extend(call_marks::format_open_list_lines(list));
            }
        }
    }
    lines.extend(
        not_reached
            .iter()
            .take(SHOWN_NOT_REACHED)
            .map(|r| line("not started", r)),
    );
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(serial: u64) -> Record {
        Record {
            serial,
            lists: 2,
            wait: None,
            signal: None,
        }
    }

    #[test]
    fn a_report_names_what_started_and_did_not_end_oldest_first() {
        let lines = format_marks(vec![
            (record(7), false, false, None),
            (record(5), true, false, Some(1)),
            (record(4), true, true, Some(2)),
            (record(6), true, false, None),
            // Older than the newest ended one and unmarked: not "never reached".
            (record(1), false, false, None),
        ]);
        assert_eq!(
            lines[0],
            "[vk-marker] newest ended serial=4 started_not_ended=2 not_started=1"
        );
        assert!(
            lines[1].contains("started, not ended: serial=5 lists=2"),
            "{lines:?}"
        );
        assert!(lines[1].ends_with("lists_ended=1"), "{lines:?}");
        assert!(lines[2].contains("serial=6"), "{lines:?}");
        assert!(!lines[2].contains("lists_ended"), "{lines:?}");
        assert!(lines[3].contains("not started: serial=7"), "{lines:?}");
        assert_eq!(lines.len(), 4);
    }

    #[test]
    fn the_words_between_lists_are_counted_whatever_the_end_says() {
        let mut marks = [false; STRIDE];
        (marks[0], marks[1]) = (true, true);
        assert_eq!(lists_ended(4, &marks), 4);
        assert_eq!(set_between(4, &marks), 0, "no list was marked");
        marks[2..5].fill(true);
        assert_eq!(set_between(4, &marks), marks_between(4));
        marks[2..].fill(true);
        assert_eq!(marks_between(100), BETWEEN);
        assert_eq!(set_between(100, &marks), BETWEEN);
        assert_eq!(set_between(1, &marks), 0);
    }

    #[test]
    fn lists_end_in_order_and_an_end_mark_ends_them_all() {
        let mut marks = [false; STRIDE];
        marks[0] = true;
        assert_eq!(lists_ended(4, &marks), 0);
        marks[2] = true;
        marks[4] = true;
        assert_eq!(lists_ended(4, &marks), 1, "a gap ends the count");
        marks[3] = true;
        assert_eq!(lists_ended(4, &marks), 3);
        assert_eq!(
            lists_ended(2, &marks),
            1,
            "a list beyond the last mark waits for the end"
        );
        marks[1] = true;
        assert_eq!(lists_ended(4, &marks), 4);
    }
}
