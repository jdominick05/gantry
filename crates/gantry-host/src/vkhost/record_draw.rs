//! Render pass, clear, dynamic state, draw, mesh draw, and compute dispatch
//! recording for [`VkHost`].

use ash::vk;
use gantry_host_api::command::{
    DispatchArgs, IndexBufferView, IndirectArgs, RenderPassDescEx, ScissorRect, VertexBufferView,
    Viewport,
};
use gantry_host_api::device::A8Path;
use gantry_host_api::handle::{CommandListId, TextureViewId};
use gantry_host_api::loss::CallKind;
use gantry_host_api::pipeline::check_depth_bounds_range;
use gantry_host_api::resource::{Format, GpuAddress, TextureDesc};
use gantry_host_api::{GpuError, GpuResult};

use super::a8;
use super::call_marks::record_marked_call;
use super::commands::{List, Used, WRONG_KIND};
use super::draws::{
    self, check_clear, check_clear_depth_planes, check_dispatch, check_dispatch_indirect,
    check_dispatch_indirect_ex, check_draw, check_draw_indirect, check_index_buffer,
    check_mesh_draw_indirect, check_vertex_buffers, clear_color, index_type, pass_plan_ex,
    vk_scissors, vk_viewports, Attached, Clear, Draw, DrawPlan, Ops, Target, Within,
};
use super::pipelines::{push, ClampDispatchPipeline, TextureSetBinder, VkPipeline};
use super::placed::VkBuffer;
use super::pool_cache::{CMD_BASE_BYTES, CMD_PUSH_BYTES, CMD_RENDER_PASS_BYTES};
use super::roots::{self, ActiveRoot, BoundPipeline};
use super::tables::BufferTable;
use super::textures::{a8_path, TextureTable};
use super::{lock_list_live, VkHost, VkList, VkListEntry, VkTexture, VkView};
use crate::command::check_indexed_draw;
use crate::sync::barrier as memory_barrier;

/// Maximum vertex buffer bindings stored on the stack without allocating.
const INLINE_VERTEX_BINDINGS: usize = 32;

/// Validated vertex buffer bindings for a draw, stack-allocated in the common
/// path (<= 32 slots, and zero-cost for mesh/vertex-less draws).
enum VertexBindings {
    Inline {
        items: [Option<(u32, draws::VertexBinding, vk::Buffer)>; INLINE_VERTEX_BINDINGS],
        len: usize,
    },
    Heap(Vec<(u32, draws::VertexBinding, vk::Buffer)>),
}

impl VertexBindings {
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(items) => items.len(),
        }
    }

    fn for_each(&self, mut f: impl FnMut(u32, draws::VertexBinding, vk::Buffer)) {
        match self {
            Self::Inline { items, len } => {
                for slot in &items[..*len] {
                    if let Some((index, binding, buffer)) = *slot {
                        f(index, binding, buffer);
                    }
                }
            }
            Self::Heap(items) => {
                for &(index, binding, buffer) in items {
                    f(index, binding, buffer);
                }
            }
        }
    }
}

/// Ensure `side`'s root shadow owns the command buffer's live Vulkan push
/// constants before a draw or dispatch on `side`, returning whether a push was
/// emitted.
fn ensure_root_pushed_with_layout(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    stages: vk::ShaderStageFlags,
    layout: vk::PipelineLayout,
    list: &mut List<VkList>,
    side: ActiveRoot,
) -> bool {
    if list.pushed_root == Some(side) {
        return false;
    }
    let root = list.root_for(side);
    if root.bound.is_none() {
        return false;
    }
    push(device, cmd, layout, stages, 0, &root.shadow);
    list.pushed_root = Some(side);
    list.note_recorded_bytes(CMD_PUSH_BYTES);
    true
}

/// Pack the bound pipeline id for per-call marker entries.
fn bound_pipeline_u64(bound: Option<&roots::Bound>) -> u64 {
    match bound.map(|b| b.pipeline) {
        Some(BoundPipeline::Graphics(id)) => id.to_u64(),
        Some(BoundPipeline::Compute(id)) => id.to_u64(),
        None => 0,
    }
}

/// Which indirect draw [`VkHost::record_draw_indirect`] records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndirectDraw {
    Plain,
    Indexed,
    /// (RFC 0014 section 7.5) `draw_mesh_tasks_indirect`.
    Mesh,
}

/// What `view` resolves to as an attachment.
fn attached(
    textures: &TextureTable<VkTexture, VkView>,
    view: TextureViewId,
) -> GpuResult<Attached> {
    let (desc, payload) = textures.view(view)?;
    if payload.mapped {
        return Err(GpuError::InvalidArgument(
            "a mapped view is not an attachment",
        ));
    }
    Ok(Attached {
        view: desc,
        desc: textures.desc(desc.texture)?,
        usage: payload.usage,
    })
}

/// One rendering attachment in `layout`.
fn attachment(
    view: vk::ImageView,
    layout: vk::ImageLayout,
    ops: Ops,
    clear: vk::ClearValue,
) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(layout)
        .load_op(ops.load)
        .store_op(ops.store)
        .clear_value(clear)
}

fn depth_clear(depth: f32, stencil: u8) -> vk::ClearValue {
    vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth,
            stencil: u32::from(stencil),
        },
    }
}

/// Begin a rendering instance after every earlier attachment write when
/// `attachments_dirty` is true, so its loads and writes follow them as D3D12
/// orders writes to a target in one state with no barrier. When a covering
/// global memory barrier has already run since the last pass close or clear on
/// this list, the redundant pre-pass barrier is elided.
fn begin_rendering(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    info: &vk::RenderingInfo<'_>,
    attachments_dirty: &mut bool,
) {
    unsafe {
        if *attachments_dirty {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let stages =
                S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
            let barriers = [memory_barrier(
                stages,
                A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                stages,
                A::COLOR_ATTACHMENT_READ
                    | A::COLOR_ATTACHMENT_WRITE
                    | A::DEPTH_STENCIL_ATTACHMENT_READ
                    | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&barriers),
            );
            *attachments_dirty = false;
        }
        device.cmd_begin_rendering(cmd, info);
    }
}

impl VkHost {
    fn set_binding_for_layout(
        &self,
        reads: bool,
        layout: vk::PipelineLayout,
    ) -> GpuResult<Option<(&TextureSetBinder, vk::PipelineLayout)>> {
        if !reads {
            return Ok(None);
        }
        let binder = self
            .texture_binder
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))?;
        Ok(Some((binder, layout)))
    }
    /// The Vulkan clear value for `color` in a view of `texture` as `format`:
    /// the integer conversion for an integer target, and for a fallback
    /// `A8Unorm` texture (RFC 0011 section 7.2) the alpha in red,
    /// `(c[3], 0, 0, 0)`, because the image is `R8_UNORM`. A native texture
    /// takes the colour as given: Vulkan's clear stores element 3.
    fn color_clear(
        &self,
        texture: &TextureDesc,
        format: Format,
        color: [f32; 4],
    ) -> vk::ClearColorValue {
        let color = a8::fallback_clear(a8_path(texture, &self.features.a8), color);
        clear_color(format, color)
    }

    /// The two clears: the list rows, then [`check_clear`], then one
    /// rendering instance with a clear load over the view's whole mip and
    /// layers, in the attachment layout. `vkCmdClearColorImage` would need a
    /// transfer layout, while D3D12 clears a target in its attachment state.
    /// (#184) Inside an open pass the clear is `vkCmdClearAttachments` on
    /// the pass's own instance instead, so it keeps the pass's attachment
    /// order, layouts and operations and records no barrier.
    pub(super) fn clear(
        &self,
        list: CommandListId,
        view: TextureViewId,
        clear: Clear,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_clears() {
            return Err(WRONG_KIND);
        }
        let pass = entry.list.draw.pass.clone();
        let textures = self.textures_read();
        let found = attached(&textures, view)?;
        let plan = check_clear(&found, clear, pass.as_ref(), &self.draw_caps)?;
        if plan.within != Within::Instance {
            let used = [Used::View(view), Used::Texture(found.view.texture)];
            let attachment = match (plan.within, clear) {
                (Within::Color(index), Clear::Color(color)) => vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: index,
                    clear_value: vk::ClearValue {
                        color: self.color_clear(&found.desc, found.view.format, color),
                    },
                },
                (_, Clear::Depth(depth, stencil)) => vk::ClearAttachment {
                    aspect_mask: if plan.stencil {
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                    } else {
                        vk::ImageAspectFlags::DEPTH
                    },
                    color_attachment: 0,
                    clear_value: depth_clear(depth, stencil),
                },
                // `check_clear` plans a colour index for a colour clear only.
                (_, Clear::Color(_)) => return Err(GpuError::InvalidArgument("clear")),
            };
            // The plan holds only when the render area is the view's whole
            // mip over the pass's layers, so this rectangle is the view.
            let rect = vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: plan.width,
                        height: plan.height,
                    },
                },
                base_array_layer: 0,
                layer_count: plan.layers,
            };
            unsafe { device.cmd_clear_attachments(vk_list.cmd, &[attachment], &[rect]) };
            entry.list.uses(&used);
            entry.list.note_recorded_bytes(CMD_BASE_BYTES);
            return Ok(());
        }
        let image_view = textures.view(view)?.1.view;
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: plan.width,
                height: plan.height,
            },
        };
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(plan.layers);
        let ops = Ops {
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
        };
        match clear {
            Clear::Color(color) => {
                let value = vk::ClearValue {
                    color: self.color_clear(&found.desc, found.view.format, color),
                };
                let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                let colors = [attachment(image_view, layout, ops, value)];
                begin_rendering(
                    device,
                    vk_list.cmd,
                    &info.color_attachments(&colors),
                    &mut entry.attachments_dirty,
                );
            }
            Clear::Depth(depth, stencil) => {
                let value = depth_clear(depth, stencil);
                let (depth_layout, stencil_layout) =
                    if self.context.features.separate_depth_stencil_layouts {
                        (
                            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL,
                        )
                    } else {
                        (
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        )
                    };
                let depth = attachment(image_view, depth_layout, ops, value);
                let stencil = attachment(image_view, stencil_layout, ops, value);
                let mut info = info.depth_attachment(&depth);
                if plan.stencil {
                    info = info.stencil_attachment(&stencil);
                }
                begin_rendering(device, vk_list.cmd, &info, &mut entry.attachments_dirty);
            }
        }
        unsafe { device.cmd_end_rendering(vk_list.cmd) };
        entry.attachments_dirty = true;
        let used = [Used::View(view), Used::Texture(found.view.texture)];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_RENDER_PASS_BYTES);
        Ok(())
    }

    /// A draw on a graphics list: [`check_draw`], Vulkan's whole-buffer index
    /// rule as [`crate::command::CommandList::draw_indexed`] checks it, then
    /// the vertex and index bindings it reads and the draw. Nothing is
    /// recorded when a check fails.
    pub(super) fn record_draw(&self, list: CommandListId, draw: Draw) -> GpuResult<()> {
        if matches!(draw, Draw::Mesh(_)) && self.mesh_loader.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let state = &entry.list.draw;
        let root = &entry.list.graphics_root;
        let gfx_payload = match root.bound.as_ref().map(|bound| bound.pipeline) {
            Some(BoundPipeline::Graphics(id)) => {
                roots.graphics.get(id).ok().map(|entry| &entry.payload)
            }
            _ => None,
        };
        let pipeline = |_id| -> GpuResult<Target<'_>> {
            let payload = gfx_payload.ok_or(GpuError::InvalidHandle)?;
            Ok(Target {
                outputs: payload.outputs.as_ref().ok_or(GpuError::InvalidHandle)?,
                texture_set: payload.texture_set,
                mesh: payload.mesh,
            })
        };
        let buffer = |id| buffers.desc(id);
        let plan = check_draw(
            state,
            root.bound.as_ref(),
            pipeline,
            draw,
            &self.draw_caps,
            buffer,
        )?;
        let gfx_payload = gfx_payload.ok_or(GpuError::InvalidHandle)?;
        let gfx_layout = gfx_payload.layout;
        // (RFC 0011 section 6.5) The variant whose per-attachment paths are
        // the open pass's; a fallback view where the pipeline blends has none
        // (`"a8 blending"`). Chosen before anything is recorded.
        let variant = Self::select_draw_variant(gfx_payload, &state.a8_paths)?;
        let stencil = gfx_payload
            .stencil
            .then_some(state.stencil_reference & 0xff);
        let depth_bounds = gfx_payload.depth_bounds.then_some(state.depth_bounds);
        let blend_constants = gfx_payload.blend_constants.then_some(state.blend_factor);
        let vertex = self.collect_vertex_bindings(&plan, buffers)?;
        let index = match (draw, plan.index) {
            (Draw::Indexed(args), Some(view)) => {
                let buffer = buffers.payload(view.buffer)?;
                let ty = index_type(view.format);
                check_indexed_draw(buffer, view.offset, ty, args.index_count, args.first_index)
                    .map_err(|_| GpuError::OutOfRange)?;
                Some((buffer.buffer, view.offset, ty, view.buffer))
            }
            _ => None,
        };
        let set = self.set_binding_for_layout(plan.texture_set, gfx_layout)?;
        let call_pipeline = bound_pipeline_u64(root.bound.as_ref());
        let call_kind = match draw {
            Draw::Plain(_) => CallKind::Draw,
            Draw::Indexed(_) => CallKind::DrawIndexed,
            Draw::Mesh(_) => CallKind::DrawMeshTasks,
        };
        let cmd = vk_list.cmd;
        if ensure_root_pushed_with_layout(
            device,
            cmd,
            self.context.features.pipeline_stages(),
            gfx_layout,
            &mut entry.list,
            ActiveRoot::Graphics,
        ) {
            entry.note_pushed_layout(gfx_layout);
        }
        self.bind_draw_state(
            &mut entry,
            cmd,
            set,
            variant,
            stencil,
            depth_bounds,
            blend_constants,
            &vertex,
            index.map(|(buffer, offset, ty, _)| (buffer, offset, ty)),
        );
        record_marked_call(
            entry.call_marks.as_mut(),
            self.context.buffer_marker.as_ref(),
            cmd,
            call_kind,
            call_pipeline,
            || unsafe {
                match draw {
                    // `record_draw` refused a mesh draw without the loader above.
                    Draw::Mesh(args) => {
                        if let Some(loader) = &self.mesh_loader {
                            loader.cmd_draw_mesh_tasks(cmd, args.x, args.y, args.z);
                        }
                    }
                    Draw::Plain(args) => device.cmd_draw(
                        cmd,
                        args.vertex_count,
                        args.instance_count,
                        args.first_vertex,
                        args.first_instance,
                    ),
                    Draw::Indexed(args) => device.cmd_draw_indexed(
                        cmd,
                        args.index_count,
                        args.instance_count,
                        args.first_index,
                        args.base_vertex,
                        args.first_instance,
                    ),
                }
            },
        );
        vertex.for_each(|_, binding, _| entry.list.use_one(Used::Buffer(binding.buffer)));
        if let Some((_, _, _, index_id)) = index {
            entry.list.use_one(Used::Buffer(index_id));
        }
        entry.list.note_recorded_bytes(
            CMD_BASE_BYTES.saturating_add((vertex.len() as u64).saturating_mul(64)),
        );
        Ok(())
    }

    fn select_draw_variant(
        payload: &VkPipeline,
        a8_paths: &[Option<A8Path>],
    ) -> GpuResult<Option<vk::Pipeline>> {
        let index = a8::select(
            payload.variants.iter().map(|variant| &variant.paths),
            &payload.blends,
            a8_paths,
        )?;
        Ok((payload.variants.len() > 1).then(|| payload.variants[index].pipeline))
    }

    fn collect_vertex_bindings(
        &self,
        plan: &DrawPlan,
        buffers: &BufferTable<VkBuffer>,
    ) -> GpuResult<VertexBindings> {
        if plan.vertex.len() <= INLINE_VERTEX_BINDINGS {
            let mut items = [None; INLINE_VERTEX_BINDINGS];
            for (dst, &(slot, binding)) in items.iter_mut().zip(&plan.vertex) {
                *dst = Some((slot, binding, buffers.payload(binding.buffer)?.buffer));
            }
            Ok(VertexBindings::Inline {
                items,
                len: plan.vertex.len(),
            })
        } else {
            let mut vertex = Vec::with_capacity(plan.vertex.len());
            for &(slot, binding) in &plan.vertex {
                vertex.push((slot, binding, buffers.payload(binding.buffer)?.buffer));
            }
            Ok(VertexBindings::Heap(vertex))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_draw_state(
        &self,
        entry: &mut VkListEntry,
        cmd: vk::CommandBuffer,
        set: Option<(&TextureSetBinder, vk::PipelineLayout)>,
        variant: Option<vk::Pipeline>,
        stencil: Option<u32>,
        depth_bounds: Option<(f32, f32)>,
        blend_constants: Option<[f32; 4]>,
        vertex: &VertexBindings,
        index: Option<(vk::Buffer, u64, vk::IndexType)>,
    ) {
        let device = &self.context.device;
        if let Some(pipeline) = variant {
            if entry.last_bound_graphics_vk != Some(pipeline) {
                unsafe {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                }
                entry.last_bound_graphics_vk = Some(pipeline);
            }
        }
        if let Some((binder, layout)) = set {
            entry.bind_texture_set_cached(
                device,
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                binder,
                layout,
            );
        }
        unsafe {
            // Dynamic state on a stencil pipeline only: set before the draw
            // that reads it, because the list owns the value.
            if let Some(reference) = stencil {
                if entry.last_stencil_ref != Some(reference) {
                    device.cmd_set_stencil_reference(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        reference,
                    );
                    entry.last_stencil_ref = Some(reference);
                }
            }
            // Dynamic state on a depth bounds pipeline only: set before the
            // draw that reads it, because the list owns the value.
            if let Some((min_depth, max_depth)) = depth_bounds {
                let key = (min_depth.to_bits(), max_depth.to_bits());
                if entry.last_depth_bounds != Some(key) {
                    device.cmd_set_depth_bounds(cmd, min_depth, max_depth);
                    entry.last_depth_bounds = Some(key);
                }
            }
            if let Some(constants) = blend_constants {
                let key = constants.map(f32::to_bits);
                if entry.last_blend_constants != Some(key) {
                    device.cmd_set_blend_constants(cmd, &constants);
                    entry.last_blend_constants = Some(key);
                }
            }
            vertex.for_each(|slot, binding, buffer| {
                device.cmd_bind_vertex_buffers2(
                    cmd,
                    slot,
                    &[buffer],
                    &[binding.offset],
                    Some(&[binding.size]),
                    Some(&[u64::from(binding.stride)]),
                );
            });
            if let Some((buffer, offset, ty)) = index {
                let key = (buffer, offset, ty);
                if entry.last_index_buffer != Some(key) {
                    device.cmd_bind_index_buffer(cmd, buffer, offset, ty);
                    entry.last_index_buffer = Some(key);
                }
            }
        }
    }

    pub(super) fn record_draw_indirect(
        &self,
        list: CommandListId,
        draw_kind: IndirectDraw,
        args: IndirectArgs,
    ) -> GpuResult<()> {
        if draw_kind == IndirectDraw::Mesh && self.mesh_loader.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        let indexed = draw_kind == IndirectDraw::Indexed;
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let state = &entry.list.draw;
        let root = &entry.list.graphics_root;
        let gfx_payload = match root.bound.as_ref().map(|bound| bound.pipeline) {
            Some(BoundPipeline::Graphics(id)) => {
                roots.graphics.get(id).ok().map(|entry| &entry.payload)
            }
            _ => None,
        };
        let pipeline = |_id| -> GpuResult<Target<'_>> {
            let payload = gfx_payload.ok_or(GpuError::InvalidHandle)?;
            Ok(Target {
                outputs: payload.outputs.as_ref().ok_or(GpuError::InvalidHandle)?,
                texture_set: payload.texture_set,
                mesh: payload.mesh,
            })
        };
        let plan = match draw_kind {
            IndirectDraw::Mesh => check_mesh_draw_indirect(
                state,
                root.bound.as_ref(),
                pipeline,
                args,
                &self.draw_caps,
                |id| buffers.desc(id),
                |addr| buffers.resolve_address(addr),
            ),
            IndirectDraw::Plain | IndirectDraw::Indexed => check_draw_indirect(
                state,
                root.bound.as_ref(),
                pipeline,
                indexed,
                args,
                &self.draw_caps,
                |id| buffers.desc(id),
                |addr| buffers.resolve_address(addr),
            ),
        }?;
        if !plan.record {
            return Ok(());
        }
        let gfx_payload = gfx_payload.ok_or(GpuError::InvalidHandle)?;
        let gfx_layout = gfx_payload.layout;
        let variant = Self::select_draw_variant(gfx_payload, &state.a8_paths)?;
        let stencil = gfx_payload
            .stencil
            .then_some(state.stencil_reference & 0xff);
        let depth_bounds = gfx_payload.depth_bounds.then_some(state.depth_bounds);
        let blend_constants = gfx_payload.blend_constants.then_some(state.blend_factor);
        let vertex = self.collect_vertex_bindings(&plan.draw, buffers)?;
        let index = match plan.draw.index {
            Some(view) => {
                let buffer = buffers.payload(view.buffer)?.buffer;
                Some((buffer, view.offset, index_type(view.format), view.buffer))
            }
            None => None,
        };
        let arg_vk = buffers.payload(plan.buffer)?.buffer;
        let count_info = match plan.count_buffer {
            Some((cnt_id, cnt_off)) => {
                let cnt_buf = buffers.payload(cnt_id)?.buffer;
                Some((cnt_id, cnt_buf, cnt_off))
            }
            None => None,
        };
        let count_vk = count_info.map(|(_, cnt_buf, cnt_off)| (cnt_buf, cnt_off));
        let set = self.set_binding_for_layout(plan.draw.texture_set, gfx_layout)?;
        let call_pipeline = bound_pipeline_u64(root.bound.as_ref());
        let call_kind = match (draw_kind, count_vk.is_some()) {
            (IndirectDraw::Plain, false) => CallKind::DrawIndirect,
            (IndirectDraw::Plain, true) => CallKind::DrawIndirectCount,
            (IndirectDraw::Indexed, false) => CallKind::DrawIndexedIndirect,
            (IndirectDraw::Indexed, true) => CallKind::DrawIndexedIndirectCount,
            (IndirectDraw::Mesh, false) => CallKind::DrawMeshTasksIndirect,
            (IndirectDraw::Mesh, true) => CallKind::DrawMeshTasksIndirectCount,
        };
        let cmd = vk_list.cmd;
        if ensure_root_pushed_with_layout(
            device,
            cmd,
            self.context.features.pipeline_stages(),
            gfx_layout,
            &mut entry.list,
            ActiveRoot::Graphics,
        ) {
            entry.note_pushed_layout(gfx_layout);
        }
        self.bind_draw_state(
            &mut entry,
            cmd,
            set,
            variant,
            stencil,
            depth_bounds,
            blend_constants,
            &vertex,
            index.map(|(buffer, offset, ty, _)| (buffer, offset, ty)),
        );
        record_marked_call(
            entry.call_marks.as_mut(),
            self.context.buffer_marker.as_ref(),
            cmd,
            call_kind,
            call_pipeline,
            || unsafe {
                match (draw_kind, count_vk) {
                    (IndirectDraw::Mesh, count) => {
                        // Refused above without the loader.
                        if let Some(loader) = &self.mesh_loader {
                            match count {
                                None => loader.cmd_draw_mesh_tasks_indirect(
                                    cmd,
                                    arg_vk,
                                    plan.offset,
                                    args.count,
                                    args.stride,
                                ),
                                Some((cnt_buf, cnt_off)) => {
                                    loader.cmd_draw_mesh_tasks_indirect_count(
                                        cmd,
                                        arg_vk,
                                        plan.offset,
                                        cnt_buf,
                                        cnt_off,
                                        args.count,
                                        args.stride,
                                    );
                                }
                            }
                        }
                    }
                    (IndirectDraw::Plain, None) => {
                        device.cmd_draw_indirect(cmd, arg_vk, plan.offset, args.count, args.stride);
                    }
                    (IndirectDraw::Plain, Some((cnt_buf, cnt_off))) => {
                        device.cmd_draw_indirect_count(
                            cmd,
                            arg_vk,
                            plan.offset,
                            cnt_buf,
                            cnt_off,
                            args.count,
                            args.stride,
                        );
                    }
                    (IndirectDraw::Indexed, None) => {
                        device.cmd_draw_indexed_indirect(
                            cmd,
                            arg_vk,
                            plan.offset,
                            args.count,
                            args.stride,
                        );
                    }
                    (IndirectDraw::Indexed, Some((cnt_buf, cnt_off))) => {
                        device.cmd_draw_indexed_indirect_count(
                            cmd,
                            arg_vk,
                            plan.offset,
                            cnt_buf,
                            cnt_off,
                            args.count,
                            args.stride,
                        );
                    }
                }
            },
        );
        vertex.for_each(|_, binding, _| entry.list.use_one(Used::Buffer(binding.buffer)));
        if let Some((_, _, _, index_id)) = index {
            entry.list.use_one(Used::Buffer(index_id));
        }
        entry.list.use_one(Used::Buffer(plan.buffer));
        if let Some((cnt_id, _, _)) = count_info {
            entry.list.use_one(Used::Buffer(cnt_id));
        }
        entry.list.note_recorded_bytes(
            CMD_BASE_BYTES.saturating_add((vertex.len() as u64).saturating_mul(64)),
        );
        Ok(())
    }

    pub(super) fn set_stencil_reference_now(
        &self,
        list: CommandListId,
        reference: u32,
    ) -> GpuResult<()> {
        // Recorded by the draw of a stencil pipeline that reads it, like the
        // vertex and index bindings: it is list state until then, and the
        // draw sets it before every stencil draw because the list owns the value.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        entry.list.draw.stencil_reference = reference;
        Ok(())
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    pub(super) fn set_depth_bounds_now(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        // A host without the feature answers the capability's name for
        // every call, as the default method does (RFC 0009 section 2.3):
        // `Features::depth_bounds` is false exactly there.
        if !self.context.features.depth_bounds {
            return Err(GpuError::Unsupported("depth bounds"));
        }
        // Recorded by the draw of a bounds pipeline that reads it, like the
        // stencil reference: it is list state until then, and the draw sets
        // it before every bounds draw because the list owns the value.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        check_depth_bounds_range(min_depth, max_depth)?;
        entry.list.draw.depth_bounds = (min_depth, max_depth);
        Ok(())
    }

    pub(super) fn set_blend_factor_now(
        &self,
        list: CommandListId,
        factor: [f32; 4],
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        entry.list.draw.blend_factor = factor;
        Ok(())
    }

    pub(super) fn begin_render_pass_ex_now(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("render pass already active"));
        }
        let textures = self.textures_read();
        let plan = pass_plan_ex(desc, &self.draw_caps, |view| attached(&textures, view))?;
        let mut used = Vec::new();
        let mut color_views: Vec<Option<(vk::ImageView, TextureDesc)>> =
            Vec::with_capacity(desc.colors.len());
        let mut color_descs: Vec<Option<TextureDesc>> = Vec::with_capacity(desc.colors.len());
        for slot in desc.colors {
            let Some(color) = slot else {
                color_views.push(None);
                color_descs.push(None);
                continue;
            };
            let (view_desc, payload) = textures.view(color.view)?;
            let tex_desc = textures.desc(view_desc.texture)?;
            used.extend([Used::View(color.view), Used::Texture(view_desc.texture)]);
            color_views.push(Some((payload.view, tex_desc)));
            color_descs.push(Some(tex_desc));
        }
        let depth_view = match desc.depth {
            Some(depth) => {
                let (view_desc, payload) = textures.view(depth.view)?;
                used.extend([Used::View(depth.view), Used::Texture(view_desc.texture)]);
                Some(payload.view)
            }
            None => None,
        };
        let color_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let colors: Vec<_> = desc
            .colors
            .iter()
            .zip(&plan.colors)
            .zip(&color_views)
            .zip(&plan.pass.colors)
            .map(|(((slot, ops), view_and_desc), &format)| {
                if let (Some(color), Some(ops), Some((view, texture)), Some(format)) =
                    (slot, ops, view_and_desc, format)
                {
                    let value = vk::ClearValue {
                        color: self.color_clear(texture, format, color.clear),
                    };
                    attachment(*view, color_layout, *ops, value)
                } else {
                    vk::RenderingAttachmentInfo::default()
                }
            })
            .collect();
        let (depth_layout, stencil_layout) = if self.context.features.separate_depth_stencil_layouts
        {
            (
                if plan.depth_read_only {
                    vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                },
                if plan.stencil_read_only {
                    vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                },
            )
        } else {
            let layout = if plan.depth_read_only {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            (layout, layout)
        };
        let depth = match (&desc.depth, plan.depth, depth_view) {
            (Some(depth), Some((depth_ops, stencil_ops)), Some(view)) => {
                let value = depth_clear(depth.clear_depth, depth.clear_stencil);
                let stencil = stencil_ops.map(|ops| attachment(view, stencil_layout, ops, value));
                Some((attachment(view, depth_layout, depth_ops, value), stencil))
            }
            _ => None,
        };
        let area = plan.area;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D {
                    x: area.x as i32,
                    y: area.y as i32,
                },
                extent: vk::Extent2D {
                    width: area.width,
                    height: area.height,
                },
            })
            .layer_count(plan.layers)
            .color_attachments(&colors);
        if let Some((depth, stencil)) = &depth {
            info = info.depth_attachment(depth);
            if let Some(stencil) = stencil {
                info = info.stencil_attachment(stencil);
            }
        }
        begin_rendering(device, vk_list.cmd, &info, &mut entry.attachments_dirty);
        entry.list.draw.a8_paths =
            a8::pass_paths_slots(color_descs.iter().map(Option::as_ref), &self.features.a8);
        entry.list.draw.pass = Some(plan.pass);
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(
            CMD_RENDER_PASS_BYTES.saturating_add((colors.len() as u64).saturating_mul(64)),
        );
        Ok(())
    }

    pub(super) fn end_render_pass_now(&self, list: CommandListId) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.active_query.is_some_and(|q| q.in_pass) {
            return Err(GpuError::InvalidArgument(
                "query is still active inside render pass",
            ));
        }
        if entry.list.draw.pass.take().is_none() {
            return Err(GpuError::InvalidArgument("no render pass is active"));
        }
        unsafe { self.context.device.cmd_end_rendering(vk_list.cmd) };
        entry.attachments_dirty = true;
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn set_viewports_now(
        &self,
        list: CommandListId,
        viewports: &[Viewport],
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let viewports = vk_viewports(viewports, &self.draw_caps)?;
        // No viewport sets nothing: Vulkan's count must be at least one.
        if viewports.is_empty() {
            return Ok(());
        }
        let device = &self.context.device;
        unsafe { device.cmd_set_viewport_with_count(vk_list.cmd, &viewports) };
        entry.list.draw.viewports = viewports.len() as u32;
        entry
            .list
            .note_recorded_bytes((viewports.len() as u64).saturating_mul(64));
        Ok(())
    }

    pub(super) fn set_scissors_now(
        &self,
        list: CommandListId,
        scissors: &[ScissorRect],
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let scissors = vk_scissors(scissors, &self.draw_caps)?;
        if scissors.is_empty() {
            return Ok(());
        }
        let device = &self.context.device;
        unsafe { device.cmd_set_scissor_with_count(vk_list.cmd, &scissors) };
        entry.list.draw.scissors = scissors.len() as u32;
        entry
            .list
            .note_recorded_bytes((scissors.len() as u64).saturating_mul(64));
        Ok(())
    }

    pub(super) fn set_vertex_buffers_now(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        // Recorded by the draw that reads a slot, with its stride.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let buffers = self.buffers_read();
        let max_slots = self.features.max_vertex_buffers;
        check_vertex_buffers(
            first_slot,
            views,
            max_slots,
            self.draw_caps.max_vertex_stride,
            self.draw_caps.min_vertex_stride_alignment,
            |buffer| buffers.desc(buffer),
        )?;
        entry
            .list
            .draw
            .set_vertex_buffers(first_slot, views, max_slots)
    }

    pub(super) fn set_index_buffer_now(
        &self,
        list: CommandListId,
        view: IndexBufferView,
    ) -> GpuResult<()> {
        // Recorded by the indexed draw that reads it.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        let buffers = self.buffers_read();
        check_index_buffer(&view, |buffer| buffers.desc(buffer))?;
        entry.list.draw.index = Some(view);
        Ok(())
    }

    pub(super) fn dispatch_now(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_compute() {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let roots_guard = self.roots_read();
        let roots = &*roots_guard;
        let root = &entry.list.compute_root;
        let compute_payload = match root.bound.as_ref().map(|bound| bound.pipeline) {
            Some(BoundPipeline::Compute(id)) => {
                roots.compute.get(id).ok().map(|entry| &entry.payload)
            }
            _ => None,
        };
        let reads = check_dispatch(
            root.bound.as_ref(),
            |_id| Ok(compute_payload.ok_or(GpuError::InvalidHandle)?.texture_set),
            args,
            self.draw_caps.max_dispatch,
        )?;
        let compute_layout = compute_payload.ok_or(GpuError::InvalidHandle)?.layout;
        let set = self.set_binding_for_layout(reads, compute_layout)?;
        let call_pipeline = bound_pipeline_u64(root.bound.as_ref());
        let device = &self.context.device;
        if ensure_root_pushed_with_layout(
            device,
            vk_list.cmd,
            self.context.features.pipeline_stages(),
            compute_layout,
            &mut entry.list,
            ActiveRoot::Compute,
        ) {
            entry.note_pushed_layout(compute_layout);
        }
        if let Some((binder, layout)) = set {
            entry.bind_texture_set_cached(
                device,
                vk_list.cmd,
                vk::PipelineBindPoint::COMPUTE,
                binder,
                layout,
            );
        }
        record_marked_call(
            entry.call_marks.as_mut(),
            self.context.buffer_marker.as_ref(),
            vk_list.cmd,
            CallKind::Dispatch,
            call_pipeline,
            || unsafe { device.cmd_dispatch(vk_list.cmd, args.x, args.y, args.z) },
        );
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn dispatch_indirect_now(
        &self,
        list: CommandListId,
        address: GpuAddress,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_compute() {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let root = &entry.list.compute_root;
        let compute_payload = match root.bound.as_ref().map(|bound| bound.pipeline) {
            Some(BoundPipeline::Compute(id)) => {
                roots.compute.get(id).ok().map(|entry| &entry.payload)
            }
            _ => None,
        };
        let plan = check_dispatch_indirect(
            root.bound.as_ref(),
            |_id| Ok(compute_payload.ok_or(GpuError::InvalidHandle)?.texture_set),
            address,
            |addr| buffers.resolve_address(addr),
        )?;
        let compute_layout = compute_payload.ok_or(GpuError::InvalidHandle)?.layout;
        let buffer = buffers.payload(plan.buffer)?.buffer;
        let device = &self.context.device;
        let set = self.set_binding_for_layout(plan.texture_set, compute_layout)?;
        let call_pipeline = bound_pipeline_u64(root.bound.as_ref());
        if ensure_root_pushed_with_layout(
            device,
            vk_list.cmd,
            self.context.features.pipeline_stages(),
            compute_layout,
            &mut entry.list,
            ActiveRoot::Compute,
        ) {
            entry.note_pushed_layout(compute_layout);
        }
        if let Some((binder, layout)) = set {
            entry.bind_texture_set_cached(
                device,
                vk_list.cmd,
                vk::PipelineBindPoint::COMPUTE,
                binder,
                layout,
            );
        }
        record_marked_call(
            entry.call_marks.as_mut(),
            self.context.buffer_marker.as_ref(),
            vk_list.cmd,
            CallKind::DispatchIndirect,
            call_pipeline,
            || unsafe { device.cmd_dispatch_indirect(vk_list.cmd, buffer, plan.offset) },
        );
        entry.list.use_one(Used::Buffer(plan.buffer));
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn dispatch_indirect_ex_now(
        &self,
        list: CommandListId,
        args: IndirectArgs,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_compute() {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let compute_payload = match entry
            .list
            .compute_root
            .bound
            .as_ref()
            .map(|bound| bound.pipeline)
        {
            Some(BoundPipeline::Compute(id)) => {
                roots.compute.get(id).ok().map(|entry| &entry.payload)
            }
            _ => None,
        };
        let plan = check_dispatch_indirect_ex(
            entry.list.compute_root.bound.as_ref(),
            |_id| Ok(compute_payload.ok_or(GpuError::InvalidHandle)?.texture_set),
            args,
            |addr| buffers.resolve_address(addr),
        )?;
        if plan.count == 0 {
            return Ok(());
        }
        let compute_payload = compute_payload.ok_or(GpuError::InvalidHandle)?;
        let compute_layout = compute_payload.layout;
        let compute_pipeline = compute_payload.pipeline;
        let buffer = buffers.payload(plan.buffer)?.buffer;
        let count_id = if let Some((cnt_id, _)) = plan.count_buffer {
            let _ = buffers.payload(cnt_id)?;
            Some(cnt_id)
        } else {
            None
        };
        let set = self.set_binding_for_layout(plan.texture_set, compute_layout)?;
        let call_pipeline = bound_pipeline_u64(entry.list.compute_root.bound.as_ref());
        let device = &self.context.device;
        if let Some(count_addr) = plan.count_address {
            let scratch_bytes =
                u64::from(plan.count) * u64::from(IndirectArgs::DISPATCH_RECORD_BYTES);
            let scratch = match self.acquire_staging(scratch_bytes) {
                Ok(buf) => buf,
                Err(error) => {
                    drop(buffers_guard);
                    drop(roots_guard);
                    drop(entry);
                    return Err(self.map_allocation_error("dispatch_indirect_ex", &error));
                }
            };
            let mut clamp_guard = self
                .clamp_dispatch
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if clamp_guard.is_none() {
                match ClampDispatchPipeline::create(
                    device,
                    &self.pipelines,
                    self.context.features.descriptor_buffer,
                    Some(&self.metrics),
                    &|| self.report_device_lost("dispatch_indirect_ex"),
                ) {
                    Ok(pipe) => {
                        self.allocator.ledger().record_compute_pipelines_created(1);
                        *clamp_guard = Some(pipe);
                    }
                    Err(error) => {
                        drop(clamp_guard);
                        drop(buffers_guard);
                        drop(roots_guard);
                        drop(entry);
                        let err = self.note_gpu_error("dispatch_indirect_ex", error);
                        self.staging_pool
                            .recycle_unsubmitted(&self.allocator, [scratch]);
                        return Err(err);
                    }
                }
            }
            let scratch_buffer = scratch.buffer;
            let scratch_address = scratch.address;
            entry.staging.push(scratch);
            let pre_barrier = [memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            )];
            unsafe {
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().memory_barriers(&pre_barrier),
                );
            }
            if let Some(clamp) = clamp_guard.as_ref() {
                record_marked_call(
                    entry.call_marks.as_mut(),
                    self.context.buffer_marker.as_ref(),
                    vk_list.cmd,
                    CallKind::InternalDispatch,
                    0,
                    || {
                        clamp.record(
                            device,
                            vk_list.cmd,
                            count_addr,
                            args.address,
                            scratch_address,
                            plan.stride,
                            plan.count,
                        );
                    },
                );
            }
            drop(clamp_guard);
            // `ClampDispatchPipeline::record` replaced the live COMPUTE
            // pipeline binding and pushed constants with its own internal
            // layout, disturbing set 0 bindings on both bind points.
            entry.last_bound_compute_vk = None;
            entry.graphics_set_layout = None;
            entry.compute_set_layout = None;
            entry.list.pushed_root = None;
            let post_barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch_buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&post_barrier),
                );
            }
            if entry.list.compute_root.bound.is_some() {
                unsafe {
                    device.cmd_bind_pipeline(
                        vk_list.cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        compute_pipeline,
                    );
                }
                push(
                    device,
                    vk_list.cmd,
                    compute_layout,
                    self.context.features.pipeline_stages(),
                    0,
                    &entry.list.compute_root.shadow,
                );
                entry.last_bound_compute_vk = Some(compute_pipeline);
                entry.note_pushed_layout(compute_layout);
                entry.list.pushed_root = Some(ActiveRoot::Compute);
            }
            if let Some((binder, layout)) = set {
                entry.bind_texture_set_cached(
                    device,
                    vk_list.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    binder,
                    layout,
                );
            }
            let packed_stride = u64::from(IndirectArgs::DISPATCH_RECORD_BYTES);
            if let Some(cm) = entry.call_marks.as_mut() {
                let loader = self.context.buffer_marker.as_ref();
                for index in 0..plan.count {
                    let offset = u64::from(index) * packed_stride;
                    let call = cm.before_call(
                        CallKind::DispatchIndirect,
                        call_pipeline,
                        loader,
                        vk_list.cmd,
                    );
                    unsafe { device.cmd_dispatch_indirect(vk_list.cmd, scratch_buffer, offset) };
                    cm.after_call(call, loader, vk_list.cmd);
                }
            } else {
                for index in 0..plan.count {
                    let offset = u64::from(index) * packed_stride;
                    unsafe { device.cmd_dispatch_indirect(vk_list.cmd, scratch_buffer, offset) };
                }
            }
        } else {
            if ensure_root_pushed_with_layout(
                device,
                vk_list.cmd,
                self.context.features.pipeline_stages(),
                compute_layout,
                &mut entry.list,
                ActiveRoot::Compute,
            ) {
                entry.note_pushed_layout(compute_layout);
            }
            if let Some((binder, layout)) = set {
                entry.bind_texture_set_cached(
                    device,
                    vk_list.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    binder,
                    layout,
                );
            }
            if let Some(cm) = entry.call_marks.as_mut() {
                let loader = self.context.buffer_marker.as_ref();
                for index in 0..plan.count {
                    let offset = plan.offset + u64::from(index) * u64::from(plan.stride);
                    let call = cm.before_call(
                        CallKind::DispatchIndirect,
                        call_pipeline,
                        loader,
                        vk_list.cmd,
                    );
                    unsafe { device.cmd_dispatch_indirect(vk_list.cmd, buffer, offset) };
                    cm.after_call(call, loader, vk_list.cmd);
                }
            } else {
                for index in 0..plan.count {
                    let offset = plan.offset + u64::from(index) * u64::from(plan.stride);
                    unsafe { device.cmd_dispatch_indirect(vk_list.cmd, buffer, offset) };
                }
            }
        }
        entry.list.use_one(Used::Buffer(plan.buffer));
        if let Some(cnt_id) = count_id {
            entry.list.use_one(Used::Buffer(cnt_id));
        }
        entry
            .list
            .note_recorded_bytes(u64::from(plan.count).saturating_mul(CMD_BASE_BYTES));
        Ok(())
    }

    pub(super) fn clear_depth_stencil_planes_now(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_clears() {
            return Err(WRONG_KIND);
        }
        let pass = entry.list.draw.pass.clone();
        let textures = self.textures_read();
        let found = attached(&textures, view)?;
        let plan =
            check_clear_depth_planes(&found, pass.as_ref(), depth, stencil, &self.draw_caps)?;
        if !plan.has_depth && !plan.has_stencil {
            return Ok(());
        }
        let image_view = textures.view(view)?.1.view;
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: plan.width,
                height: plan.height,
            },
        };
        let ops = Ops {
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
        };
        let (depth_layout, stencil_layout) = if self.context.features.separate_depth_stencil_layouts
        {
            (
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL,
            )
        } else {
            (
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )
        };
        let clear_val = depth_clear(depth.unwrap_or(0.0), stencil.unwrap_or(0));
        let depth_att = attachment(image_view, depth_layout, ops, clear_val);
        let stencil_att = attachment(image_view, stencil_layout, ops, clear_val);
        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(plan.layers);
        if plan.has_depth {
            info = info.depth_attachment(&depth_att);
        }
        if plan.has_stencil {
            info = info.stencil_attachment(&stencil_att);
        }
        begin_rendering(device, vk_list.cmd, &info, &mut entry.attachments_dirty);
        unsafe { device.cmd_end_rendering(vk_list.cmd) };
        entry.attachments_dirty = true;
        let used = [Used::View(view), Used::Texture(found.view.texture)];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_RENDER_PASS_BYTES);
        Ok(())
    }
}
