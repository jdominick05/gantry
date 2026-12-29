//! What the driver answers for pipeline keys, without creating a pipeline:
//! which jobs get one key, and whether the answers hold when other objects have
//! come and gone and several threads ask in another order.

use super::{layouts, with_info, Group, Layouts, Shaders};
use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::pipeline_binary::{Key, PipelineBinaries};
use std::collections::HashMap;

const THREADS: usize = 8;

pub(super) fn key_of(
    binaries: &PipelineBinaries,
    layouts: &Layouts,
    shaders: &Shaders,
    state: usize,
) -> Result<Key> {
    let plain = vk::PipelineCreateFlags2KHR::empty();
    let key = with_info(layouts, shaders, state, plain, true, |info| {
        // SAFETY: a complete create info that outlives the call.
        unsafe { binaries.pipeline_key(info.as_ptr()) }
    })?;
    Ok(key)
}

struct Asked<'a> {
    name: String,
    shaders: &'a Shaders,
    state: usize,
}

fn hex(key: Key) -> String {
    key.as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Objects with handles of their own, half of them destroyed again at once.
struct Churn<'a> {
    device: &'a ash::Device,
    samplers: Vec<vk::Sampler>,
    sets: Vec<vk::DescriptorSetLayout>,
    layouts: Vec<vk::PipelineLayout>,
}

impl<'a> Churn<'a> {
    fn new(device: &'a ash::Device) -> Result<Self> {
        let mut churn = Self {
            device,
            samplers: Vec::new(),
            sets: Vec::new(),
            layouts: Vec::new(),
        };
        for index in 0..256u32 {
            let bindings: Vec<_> = (0..index % 7 + 1)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: complete create infos of a live device, destroyed once.
            unsafe {
                let sampler = device.create_sampler(&vk::SamplerCreateInfo::default(), None)?;
                let set = device.create_descriptor_set_layout(&info, None)?;
                let sets = [set];
                let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
                let layout = device.create_pipeline_layout(&layout_info, None)?;
                if index % 2 == 0 {
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set, None);
                    device.destroy_sampler(sampler, None);
                } else {
                    churn.samplers.push(sampler);
                    churn.sets.push(set);
                    churn.layouts.push(layout);
                }
            }
        }
        Ok(churn)
    }
}

impl Drop for Churn<'_> {
    fn drop(&mut self) {
        // SAFETY: made above and used by nothing else.
        unsafe {
            for &layout in &self.layouts {
                self.device.destroy_pipeline_layout(layout, None);
            }
            for &set in &self.sets {
                self.device.destroy_descriptor_set_layout(set, None);
            }
            for &sampler in &self.samplers {
                self.device.destroy_sampler(sampler, None);
            }
        }
    }
}

fn destroy(device: &ash::Device, layouts: &Layouts) {
    // SAFETY: no pipeline was made with them.
    unsafe {
        device.destroy_pipeline_layout(layouts.graphics, None);
        for layout in layouts.compute {
            device.destroy_pipeline_layout(layout, None);
        }
        for &set in &layouts.sets {
            device.destroy_descriptor_set_layout(set, None);
        }
    }
}

pub(super) fn report(
    device_name: &str,
    binaries: &PipelineBinaries,
    device: &ash::Device,
    first_layouts: &Layouts,
    groups: &[Group],
) -> Result<()> {
    println!(
        "[pipebin] arm=keys device={device_name} global_key={}",
        hex(binaries.global_key()?),
    );
    let mut asked = Vec::new();
    for group in groups {
        for (set, jobs) in group.sets.iter().enumerate() {
            for (at, job) in jobs.iter().enumerate() {
                asked.push(Asked {
                    name: format!("{}/set{set}/job{at}/state{}", group.label, job.state),
                    shaders: &job.shaders,
                    state: job.state,
                });
            }
        }
    }
    let keys = asked
        .iter()
        .map(|job| key_of(binaries, first_layouts, job.shaders, job.state))
        .collect::<Result<Vec<_>>>()?;
    for group in groups {
        let prefix = format!("{}/set0/job0/", group.label);
        if let Some(at) = asked.iter().position(|job| job.name.starts_with(&prefix)) {
            println!(
                "[pipebin] arm=keys kind={} pipeline_key={}",
                group.label,
                hex(keys[at]),
            );
        }
    }
    let mut owners: HashMap<Key, usize> = HashMap::new();
    for (at, &key) in keys.iter().enumerate() {
        let Some(&other) = owners.get(&key) else {
            owners.insert(key, at);
            continue;
        };
        println!(
            "[pipebin] arm=keys one_key_for={} and={} same_shaders={}",
            asked[other].name,
            asked[at].name,
            asked[other].shaders.stages == asked[at].shaders.stages,
        );
    }
    println!(
        "[pipebin] arm=keys asked={} distinct_pipeline_keys={}",
        keys.len(),
        owners.len(),
    );

    // New handles for the same content, asked for by several threads, each
    // from another place and every second one backwards.
    let churn = Churn::new(device)?;
    let fresh = layouts(device)?;
    let changed = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|worker| {
                let (asked, keys, fresh) = (&asked, &keys, &fresh);
                scope.spawn(move || -> Result<usize> {
                    let count = asked.len();
                    let mut changed = 0;
                    for step in 0..count {
                        let step = if worker % 2 == 0 {
                            step
                        } else {
                            count - 1 - step
                        };
                        let at = (worker * count / THREADS + step) % count;
                        let job = &asked[at];
                        let key = key_of(binaries, fresh, job.shaders, job.state)?;
                        changed += usize::from(key != keys[at]);
                    }
                    Ok(changed)
                })
            })
            .collect();
        workers.into_iter().try_fold(0, |total, worker| {
            let changed = worker
                .join()
                .map_err(|_| anyhow!("a key thread panicked"))??;
            Ok::<_, anyhow::Error>(total + changed)
        })
    });
    destroy(device, &fresh);
    drop(churn);
    println!(
        "[pipebin] arm=keys after_churn threads={THREADS} asked_each={} changed={}",
        keys.len(),
        changed?,
    );
    Ok(())
}
