//! Marks that the GPU writes as it reaches the start and the end of each submission of command
//! lists, so that the report on a lost device can name the submissions in flight without asking
//! a fence.
//!
//! `VK_AMD_buffer_marker`, with no barrier and no other dependency: nothing waits for a mark.
//! Where the device has no such extension, or with `GANTRY_SUBMIT_MARKERS=0`, there are none
//! and nothing else differs.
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

use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gantry_host_api::FenceId;

use crate::context::Context;
use crate::resources::{Allocator, Buffer, MemoryKind};

/// Submissions that can be marked at once. One beyond that is submitted without marks.
const SLOTS: usize = 512;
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
    /// Per slot: the list that writes the start mark and the one that writes the end mark, each
    /// recorded once.
    commands: Vec<[vk::CommandBuffer; 2]>,
    buffer: Buffer,
    /// The mapped address of `buffer`: two words per slot, start and end.
    words: u64,
    records: Mutex<Vec<Option<Record>>>,
}

impl Ring {
    fn records(&self) -> MutexGuard<'_, Vec<Option<Record>>> {
        self.records
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn word(&self, slot: usize, end: usize) -> *mut u32 {
        // In range: `buffer` holds two words for every slot.
        (self.words as *mut u32).wrapping_add(slot * 2 + end)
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

    /// The two lists to put around the submission `record` describes. `completed` is a host
    /// timeline value the GPU is known to have finished. `None` when there are no markers, or
    /// the slot's last submission may still be running.
    pub(super) fn begin(&self, record: Record, completed: u64) -> Option<[vk::CommandBuffer; 2]> {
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
            ring.word(slot, 0).write_volatile(0);
            ring.word(slot, 1).write_volatile(0);
        }
        records[slot] = Some(record);
        Some(ring.commands[slot])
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

    /// Each remembered submission with its two marks as they are now.
    pub(super) fn read(&self) -> Vec<(Record, bool, bool)> {
        let Self::On(ring) = self else {
            return Vec::new();
        };
        ring.records()
            .iter()
            .enumerate()
            .filter_map(|(slot, record)| {
                // SAFETY: the words are in the mapped buffer; the device may write them at any
                // time, which is why the read is volatile.
                let (start, end) = unsafe {
                    (
                        ring.word(slot, 0).read_volatile(),
                        ring.word(slot, 1).read_volatile(),
                    )
                };
                record.map(|r| (r, start != 0, end != 0))
            })
            .collect()
    }

    pub(super) fn report(&self) -> Vec<String> {
        match self {
            Self::On(_) => format_marks(self.read()),
            _ => Vec::new(),
        }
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
        let buffer = allocator.create_staging_buffer(
            (SLOTS * 8) as u64,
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
        let record = || -> Result<Vec<[vk::CommandBuffer; 2]>, vk::Result> {
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count((SLOTS * 2) as u32);
            // SAFETY: `pool` was just made and is used by this thread only.
            let lists = unsafe { device.allocate_command_buffers(&allocate) }?;
            for (index, &list) in lists.iter().enumerate() {
                // The start of slot `index / 2` for an even index, its end for an odd one.
                let stage = if index % 2 == 0 {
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
                        (index * 4) as u64,
                        1,
                    );
                    device.end_command_buffer(list)?;
                }
            }
            Ok(lists.chunks_exact(2).map(|p| [p[0], p[1]]).collect())
        };
        match record() {
            Ok(commands) => Ok(Self {
                pool,
                commands,
                words: words as u64,
                buffer,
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

/// The report's lines from each submission and whether its start and end mark are set.
fn format_marks(mut entries: Vec<(Record, bool, bool)>) -> Vec<String> {
    entries.sort_unstable_by_key(|(r, ..)| r.serial);
    let newest_ended = entries
        .iter()
        .filter(|(_, _, ended)| *ended)
        .map(|(r, ..)| r.serial)
        .max()
        .unwrap_or(0);
    let open: Vec<&Record> = entries
        .iter()
        .filter(|(_, started, ended)| *started && !*ended)
        .map(|(r, ..)| r)
        .collect();
    let not_reached: Vec<&Record> = entries
        .iter()
        .filter(|(r, started, ended)| !*started && !*ended && r.serial > newest_ended)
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
    lines.extend(
        open.iter()
            .take(SHOWN_OPEN)
            .map(|r| line("started, not ended", r)),
    );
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
            (record(7), false, false),
            (record(5), true, false),
            (record(4), true, true),
            (record(6), true, false),
            // Older than the newest ended one and unmarked: not "never reached".
            (record(1), false, false),
        ]);
        assert_eq!(
            lines[0],
            "[vk-marker] newest ended serial=4 started_not_ended=2 not_started=1"
        );
        assert!(
            lines[1].contains("started, not ended: serial=5 lists=2"),
            "{lines:?}"
        );
        assert!(lines[2].contains("serial=6"), "{lines:?}");
        assert!(lines[3].contains("not started: serial=7"), "{lines:?}");
        assert_eq!(lines.len(), 4);
    }
}
