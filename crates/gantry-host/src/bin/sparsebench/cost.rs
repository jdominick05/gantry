//! What a bind costs the driver (`--cost`): plain Vulkan, so that the number of
//! binds, pages and images in one `vkQueueBindSparse` is exact.
//!
//! Part 1 binds the same number of 64 KiB pages in different shapes. Part 2
//! binds on each other queue that can (another family, or a second queue of
//! the host's own) while a thread keeps giving the first queue small work, and
//! reports how long that work takes during the bind. It uses only what the
//! device offers; with no other queue it says so.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context as _, Result};
use ash::vk;
use gantry_host::context::Context;

/// The pages every shape of part 1 binds.
const PAGES: u32 = 1024;
const PAGE: u64 = 64 << 10;
/// The side of the one large image; 64 by 64 tiles at 4 bytes a texel.
const BIG: u32 = 8192;
/// The side of each of the many images.
const SMALL: u32 = 1024;
/// The size of the buffer the small graphics work fills.
const WORK_BYTES: u64 = 16 << 20;
const TIMEOUT: u64 = 30_000_000_000;

/// The binds of one `vkQueueBindSparse`.
#[derive(Default)]
struct Binds {
    levels: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>,
    opaque: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>,
}

#[derive(Clone, Copy)]
struct Queue {
    family: u32,
    queue: vk::Queue,
    label: &'static str,
}

struct Rig {
    device: ash::Device,
    main: Queue,
    others: Vec<Queue>,
    memory: vk::DeviceMemory,
    big: vk::Image,
    small: Vec<vk::Image>,
    /// The tile of the small images and of the large one (the same format).
    tile: vk::Extent3D,
    /// Where the mip tail of a small image binds, and its size (0: none).
    tail: (u64, u64),
    work_buffer: vk::Buffer,
    work_memory: vk::DeviceMemory,
    pool: vk::CommandPool,
    work: vk::CommandBuffer,
    /// One fence for the graphics work, one for a bind.
    work_fence: vk::Fence,
    bind_fence: vk::Fence,
    runs: usize,
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Median and largest, in milliseconds.
fn spread(mut samples: Vec<Duration>) -> String {
    if samples.is_empty() {
        return "-".into();
    }
    samples.sort_unstable();
    format!(
        "{:8.3} (max {:8.3})",
        ms(samples[samples.len() / 2]),
        ms(samples[samples.len() - 1])
    )
}

fn memory_type(memory: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Result<u32> {
    (0..memory.memory_type_count)
        .find(|&index| {
            bits & (1 << index) != 0
                && memory.memory_types[index as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .context("no device-local memory type")
}

impl Rig {
    fn new(context: &Context, runs: usize) -> Result<Self> {
        let instance = &context.instance;
        let pd = context.pd;
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let limits = unsafe { instance.get_physical_device_properties(pd) }.limits;
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(pd) };
        for (index, family) in families.iter().enumerate() {
            println!(
                "queue family {index}: {} queues, {:?}",
                family.queue_count, family.queue_flags
            );
        }
        let sparse = |index: usize| {
            families[index]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING)
        };
        ensure!(
            sparse(context.family as usize),
            "the host's queue family cannot bind sparse memory"
        );
        let priorities = [1.0f32; 2];
        let mut queue_infos = Vec::new();
        for (index, family) in families.iter().enumerate() {
            let own = index as u32 == context.family;
            if !own && !sparse(index) {
                continue;
            }
            let count = if own { family.queue_count.min(2) } else { 1 };
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(index as u32)
                    .queue_priorities(&priorities[..count as usize]),
            );
        }
        let features = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(true)
            .sparse_residency_image2_d(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_features(&features)
            .push_next(&mut features12);
        let device = unsafe { instance.create_device(pd, &info, None) }?;

        let main = Queue {
            family: context.family,
            queue: unsafe { device.get_device_queue(context.family, 0) },
            label: "the graphics queue itself",
        };
        let mut others = Vec::new();
        if families[context.family as usize].queue_count > 1 {
            others.push(Queue {
                family: context.family,
                queue: unsafe { device.get_device_queue(context.family, 1) },
                label: "a second queue of its family",
            });
        }
        for info in &queue_infos {
            if info.queue_family_index != context.family {
                others.push(Queue {
                    family: info.queue_family_index,
                    queue: unsafe { device.get_device_queue(info.queue_family_index, 0) },
                    label: "another family",
                });
            }
        }

        // The images. The many small ones are cut down where the device's
        // sparse address space is small.
        let image = |side: u32, mips: u32| -> Result<vk::Image> {
            let info = vk::ImageCreateInfo::default()
                .flags(
                    vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY,
                )
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: side,
                    height: side,
                    depth: 1,
                })
                .mip_levels(mips)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            Ok(unsafe { device.create_image(&info, None) }?)
        };
        let big = image(BIG, 1)?;
        let mips = 32 - SMALL.leading_zeros();
        let room = limits
            .sparse_address_space_size
            .saturating_sub(u64::from(BIG) * u64::from(BIG) * 4);
        let count = (room / (6 << 20)).min(u64::from(PAGES)) as usize;
        ensure!(count > 0, "no address space for the small images");
        let small = (0..count)
            .map(|_| image(SMALL, mips))
            .collect::<Result<Vec<_>>>()?;
        let requirements = unsafe { device.get_image_memory_requirements(small[0]) };
        ensure!(requirements.alignment == PAGE, "the page is not 64 KiB");
        let aspects = unsafe { device.get_image_sparse_memory_requirements(small[0]) };
        let color = aspects
            .iter()
            .find(|a| {
                a.format_properties
                    .aspect_mask
                    .contains(vk::ImageAspectFlags::COLOR)
            })
            .context("no colour aspect")?;
        let tile = color.format_properties.image_granularity;
        let tail = if color.image_mip_tail_first_lod < mips {
            (color.image_mip_tail_offset, color.image_mip_tail_size)
        } else {
            (0, 0)
        };

        let allocate = |size: u64, type_bits: u32| -> Result<vk::DeviceMemory> {
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(memory_type(&memory_properties, type_bits)?);
            Ok(unsafe { device.allocate_memory(&info, None) }?)
        };
        let memory = allocate(
            u64::from(PAGES) * PAGE.max(tail.1),
            requirements.memory_type_bits,
        )?;

        let buffer_info = vk::BufferCreateInfo::default()
            .size(WORK_BYTES)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        let work_buffer = unsafe { device.create_buffer(&buffer_info, None) }?;
        let needs = unsafe { device.get_buffer_memory_requirements(work_buffer) };
        let work_memory = allocate(needs.size, needs.memory_type_bits)?;
        unsafe { device.bind_buffer_memory(work_buffer, work_memory, 0) }?;

        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(context.family);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
        let list_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1);
        let work = unsafe { device.allocate_command_buffers(&list_info) }?[0];
        unsafe {
            device.begin_command_buffer(work, &vk::CommandBufferBeginInfo::default())?;
            device.cmd_fill_buffer(work, work_buffer, 0, vk::WHOLE_SIZE, 1);
            device.end_command_buffer(work)?;
        }
        let fence = || unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) };
        let (work_fence, bind_fence) = (fence()?, fence()?);
        Ok(Self {
            device,
            main,
            others,
            memory,
            big,
            small,
            tile,
            tail,
            work_buffer,
            work_memory,
            pool,
            work,
            work_fence,
            bind_fence,
            runs,
        })
    }

    /// A bind of `width` by `height` tiles of level 0 of `image`, from the
    /// tile at `(x, y)`, to the pool's pages from `page` (or unbound).
    fn level(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        page: u32,
        bound: bool,
    ) -> vk::SparseImageMemoryBind {
        vk::SparseImageMemoryBind::default()
            .subresource(vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR))
            .offset(vk::Offset3D {
                x: (x * self.tile.width) as i32,
                y: (y * self.tile.height) as i32,
                z: 0,
            })
            .extent(vk::Extent3D {
                width: width * self.tile.width,
                height: height * self.tile.height,
                depth: 1,
            })
            .memory(if bound {
                self.memory
            } else {
                vk::DeviceMemory::null()
            })
            .memory_offset(if bound { u64::from(page) * PAGE } else { 0 })
    }

    /// `pages` pages of the large image as binds of `per_bind` pages each,
    /// whole rows at a time where a bind holds more than one.
    fn big_binds(&self, pages: u32, per_bind: u32, bound: bool) -> Binds {
        let wide = BIG / self.tile.width;
        let binds = (0..pages / per_bind)
            .map(|index| {
                let first = index * per_bind;
                let width = per_bind.min(wide);
                self.level(
                    first % wide,
                    first / wide,
                    width,
                    per_bind / width,
                    first,
                    bound,
                )
            })
            .collect();
        Binds {
            levels: vec![(self.big, binds)],
            opaque: Vec::new(),
        }
    }

    /// The first tile of each of `count` small images.
    fn image_binds(&self, count: usize, bound: bool) -> Binds {
        Binds {
            levels: self.small[..count]
                .iter()
                .enumerate()
                .map(|(page, &image)| (image, vec![self.level(0, 0, 1, 1, page as u32, bound)]))
                .collect(),
            opaque: Vec::new(),
        }
    }

    /// The mip tail of each of `count` small images.
    fn tail_binds(&self, count: usize, bound: bool) -> Binds {
        let (offset, size) = self.tail;
        Binds {
            levels: Vec::new(),
            opaque: self.small[..count]
                .iter()
                .enumerate()
                .map(|(index, &image)| {
                    let bind = vk::SparseMemoryBind::default()
                        .resource_offset(offset)
                        .size(size)
                        .memory(if bound {
                            self.memory
                        } else {
                            vk::DeviceMemory::null()
                        })
                        .memory_offset(if bound { index as u64 * size } else { 0 });
                    (image, vec![bind])
                })
                .collect(),
        }
    }

    /// One `vkQueueBindSparse` on `queue`; signals `fence`. Returns the time
    /// the call itself took.
    fn call(
        &self,
        queue: vk::Queue,
        binds: &Binds,
        signal: Option<(vk::Semaphore, u64)>,
        fence: vk::Fence,
    ) -> Result<Duration> {
        let levels: Vec<_> = binds
            .levels
            .iter()
            .map(|(image, binds)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let opaque: Vec<_> = binds
            .opaque
            .iter()
            .map(|(image, binds)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let semaphores: Vec<_> = signal.iter().map(|s| s.0).collect();
        let values: Vec<_> = signal.iter().map(|s| s.1).collect();
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let mut info = vk::BindSparseInfo::default()
            .image_binds(&levels)
            .image_opaque_binds(&opaque)
            .signal_semaphores(&semaphores);
        if signal.is_some() {
            info = info.push_next(&mut timeline);
        }
        let start = Instant::now();
        unsafe { self.device.queue_bind_sparse(queue, &[info], fence) }?;
        Ok(start.elapsed())
    }

    fn wait(&self, fence: vk::Fence) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[fence], true, TIMEOUT)?;
            self.device.reset_fences(&[fence])?;
        }
        Ok(())
    }

    /// The call, and the time from the call until the bind has finished.
    fn bind(&self, queue: vk::Queue, binds: &Binds) -> Result<(Duration, Duration)> {
        let start = Instant::now();
        let call = self.call(queue, binds, None, self.bind_fence)?;
        self.wait(self.bind_fence)?;
        Ok((call, start.elapsed()))
    }

    /// Submit the small graphics work and wait for it.
    fn work(&self) -> Result<Duration> {
        let lists = [self.work];
        let info = vk::SubmitInfo::default().command_buffers(&lists);
        let start = Instant::now();
        unsafe {
            self.device
                .queue_submit(self.main.queue, &[info], self.work_fence)
        }?;
        self.wait(self.work_fence)?;
        Ok(start.elapsed())
    }

    fn shape(&self, label: &str, pages: u32, make: impl Fn(bool) -> Binds) -> Result<()> {
        let (map, unmap) = (make(true), make(false));
        let (mut call, mut done, mut undone) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.runs {
            let (took, finished) = self.bind(self.main.queue, &map)?;
            call.push(took);
            done.push(finished);
            undone.push(self.bind(self.main.queue, &unmap)?.1);
        }
        println!("  {label:<44} {pages:>5} pages");
        println!(
            "      call {}  done {}  unbind done {} ms",
            spread(call),
            spread(done),
            spread(undone)
        );
        Ok(())
    }

    fn part_one(&self) -> Result<()> {
        println!("part 1: one vkQueueBindSparse on the graphics queue, nothing else running");
        self.shape("no binds at all", 0, |_| Binds::default())?;
        for pages in [1, 64, PAGES] {
            self.shape("one image, one bind", pages, |bound| {
                self.big_binds(pages, pages, bound)
            })?;
        }
        self.shape("one image, 16 binds of 64 pages", PAGES, |bound| {
            self.big_binds(PAGES, 64, bound)
        })?;
        for pages in [64, PAGES] {
            self.shape("one image, a bind per page", pages, |bound| {
                self.big_binds(pages, 1, bound)
            })?;
        }
        for count in [64, self.small.len()] {
            self.shape("an image per page, image bind", count as u32, |bound| {
                self.image_binds(count, bound)
            })?;
        }
        if self.tail.1 > 0 {
            println!("  (a mip tail is {} KiB)", self.tail.1 >> 10);
            let count = self.small.len();
            let pages = count as u32 * (self.tail.1 / PAGE) as u32;
            self.shape("an image per tail, opaque bind", pages, |bound| {
                self.tail_binds(count, bound)
            })?;
        } else {
            println!("  no mip tail on this device: opaque binds not measured");
        }
        Ok(())
    }

    /// Bind on `queue` from another thread while this one keeps submitting the
    /// small work to the graphics queue.
    fn alongside(&self, queue: &Queue, label: &str, map: &Binds, unmap: &Binds) -> Result<()> {
        let (mut call, mut done, mut during) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.runs {
            let finished = AtomicBool::new(false);
            let (took, whole) = std::thread::scope(|scope| {
                let binding = scope.spawn(|| {
                    let result = self.bind(queue.queue, map);
                    finished.store(true, Ordering::Release);
                    result
                });
                while !finished.load(Ordering::Acquire) {
                    during.push(self.work()?);
                }
                binding
                    .join()
                    .map_err(|_| anyhow::anyhow!("the bind thread panicked"))?
            })?;
            call.push(took);
            done.push(whole);
            self.bind(queue.queue, unmap)?;
        }
        println!("  {label}");
        println!("      bind call {}  done {} ms", spread(call), spread(done));
        println!(
            "      graphics work meanwhile, {:>5} submissions: {} ms",
            during.len(),
            spread(during)
        );
        Ok(())
    }

    /// The time until graphics work that waits for the bind has finished.
    fn dependent(&self, queue: &Queue, map: &Binds, unmap: &Binds) -> Result<()> {
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let semaphore = unsafe { self.device.create_semaphore(&info, None) }?;
        let mut samples = Vec::new();
        for run in 0..self.runs {
            let value = run as u64 + 1;
            let start = Instant::now();
            self.call(queue.queue, map, Some((semaphore, value)), self.bind_fence)?;
            let (semaphores, values) = ([semaphore], [value]);
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut timeline =
                vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
            let lists = [self.work];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&semaphores)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&lists)
                .push_next(&mut timeline);
            unsafe {
                self.device
                    .queue_submit(self.main.queue, &[submit], self.work_fence)
            }?;
            self.wait(self.work_fence)?;
            samples.push(start.elapsed());
            self.wait(self.bind_fence)?;
            self.bind(queue.queue, unmap)?;
        }
        unsafe { self.device.destroy_semaphore(semaphore, None) };
        println!(
            "      graphics work that waits for the bind (timeline): {} ms",
            spread(samples)
        );
        Ok(())
    }

    /// Graphics work submitted right behind a bind on its own queue, waiting
    /// for nothing: does the driver keep them in order anyway?
    fn right_behind(&self, label: &str, map: &Binds, unmap: &Binds) -> Result<()> {
        let (mut call, mut work, mut done) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.runs {
            let start = Instant::now();
            call.push(self.call(self.main.queue, map, None, self.bind_fence)?);
            work.push(self.work()?);
            self.wait(self.bind_fence)?;
            done.push(start.elapsed());
            self.bind(self.main.queue, unmap)?;
        }
        println!("  {label}");
        println!("      bind call {}  done {} ms", spread(call), spread(done));
        println!(
            "      graphics work behind it, no semaphore: {} ms",
            spread(work)
        );
        Ok(())
    }

    fn part_two(&self) -> Result<()> {
        println!("part 2: a bind per page, while the graphics queue gets small work");
        let alone = (0..self.runs.max(20))
            .map(|_| self.work())
            .collect::<Result<Vec<_>>>()?;
        println!("  graphics work alone: {} ms", spread(alone));
        let count = self.small.len();
        println!(" bind on {}:", self.main.label);
        self.right_behind(
            &format!("{PAGES} pages of one image"),
            &self.big_binds(PAGES, 1, true),
            &self.big_binds(PAGES, 1, false),
        )?;
        self.right_behind(
            &format!("{count} images, a page each"),
            &self.image_binds(count, true),
            &self.image_binds(count, false),
        )?;
        if self.others.is_empty() {
            println!("  no other queue can bind on this device");
            return Ok(());
        }
        for queue in &self.others {
            println!(" bind on {} (family {}):", queue.label, queue.family);
            self.alongside(
                queue,
                &format!("{PAGES} pages of one image"),
                &self.big_binds(PAGES, 1, true),
                &self.big_binds(PAGES, 1, false),
            )?;
            self.dependent(
                queue,
                &self.big_binds(PAGES, 1, true),
                &self.big_binds(PAGES, 1, false),
            )?;
            self.alongside(
                queue,
                &format!("{count} images, a page each"),
                &self.image_binds(count, true),
                &self.image_binds(count, false),
            )?;
        }
        Ok(())
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let device = &self.device;
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_fence(self.work_fence, None);
            device.destroy_fence(self.bind_fence, None);
            device.destroy_command_pool(self.pool, None);
            device.destroy_buffer(self.work_buffer, None);
            device.free_memory(self.work_memory, None);
            for &image in &self.small {
                device.destroy_image(image, None);
            }
            device.destroy_image(self.big, None);
            device.free_memory(self.memory, None);
            device.destroy_device(None);
        }
    }
}

pub fn run(context: &Context, runs: usize) -> Result<()> {
    let start = Instant::now();
    let rig = Rig::new(context, runs)?;
    println!(
        "{} small images, tile {}x{}, {runs} runs, median (max)",
        rig.small.len(),
        rig.tile.width,
        rig.tile.height
    );
    rig.part_one()?;
    rig.part_two()?;
    println!("cost measured in {:.0} s", start.elapsed().as_secs_f64());
    Ok(())
}
