//! End-to-end GPU proof for `PrimitiveTopology::RectList` synthetic geometry
//! shader expansion (`--rect-list`):
//!
//! - Vertex-less `VertexIndex` draw with `RectList`
//! - All 3 right-angle corner permutations (`v0`, `v1`, `v2`)
//! - Both CW and CCW windings with `CullMode::Back` (both `FrontFace::Clockwise`
//!   and `FrontFace::CounterClockwise`, verifying drawn and culled cases)
//! - Interpolated `vec2` UV gradient readback across all 4 quadrants (including
//!   the extrapolated 4th corner `v3`)
//! - `Flat u32` provoking vertex `v[0]` preservation on both triangles even when
//!   the selected right-angle corner is `v1` or `v2`
//! - `draw_indirect` with `PrimitiveTopology::RectList`

use anyhow::{ensure, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, IndirectArgs,
    Offset3, RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, Viewport,
};
use gantry_host_api::pipeline::{
    CullMode, DepthState, FrontFace, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::HostGpu;

const SIZE: u32 = 64;
const CLEAR_RGBA: [u8; 4] = [10, 20, 30, 255];
const DEADLINE_NS: u64 = 10_000_000_000;

struct Spv {
    next_id: u32,
    caps: Vec<u32>,
    eps: Vec<u32>,
    modes: Vec<u32>,
    decs: Vec<u32>,
    types: Vec<u32>,
    vars: Vec<u32>,
    body: Vec<u32>,
}

impl Spv {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            eps: Vec::new(),
            modes: Vec::new(),
            decs: Vec::new(),
            types: Vec::new(),
            vars: Vec::new(),
            body: Vec::new(),
        }
    }
    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn op(dst: &mut Vec<u32>, code: u32, args: &[u32]) {
        dst.push((((args.len() + 1) as u32) << 16) | code);
        dst.extend_from_slice(args);
    }
    fn pack_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn finish(self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, self.next_id, 0];
        w.extend(self.caps);
        Self::op(&mut w, 14, &[0, 1]); // Logical GLSL450
        w.extend(self.eps);
        w.extend(self.modes);
        w.extend(self.decs);
        w.extend(self.types);
        w.extend(self.vars);
        w.extend(self.body);
        w
    }
}

/// Push constant block: `{ u32 perm, u32 flip, u32 flat_v0, u32 pad }`.
///
/// Vertex shader emits bare `BuiltIn Position`, `Location 0 vec2 uv`, and
/// `Location 1 Flat u32 tag` (with `v0 -> push.flat_v0`, `v1 -> 0x22`, `v2 -> 0x55`).
///
/// Corners in NDC:
/// - corner 0 (`C`): pos `(-0.5, -0.5)`, uv `(0.0, 0.0)`
/// - corner 1 (`A`): pos `(+0.5, -0.5)`, uv `(1.0, 0.0)`
/// - corner 2 (`B`): pos `(-0.5, +0.5)`, uv `(0.0, 1.0)`
/// Extrapolated corner 3 (`V3 = A + B - C`): pos `(+0.5, +0.5)`, uv `(1.0, 1.0)`.
fn rect_list_vs() -> Vec<u32> {
    let mut s = Spv::new();
    Spv::op(&mut s.caps, 17, &[1]); // Shader

    let main_id = s.id();
    let void_ty = s.id();
    let fn_ty = s.id();
    let bool_ty = s.id();
    let u32_ty = s.id();
    let f32_ty = s.id();
    let vec2_ty = s.id();
    let vec4_ty = s.id();
    let push_st = s.id();
    let in_u32_ptr = s.id();
    let out_u32_ptr = s.id();
    let out_vec2_ptr = s.id();
    let out_vec4_ptr = s.id();
    let push_st_ptr = s.id();
    let push_u32_ptr = s.id();

    Spv::op(&mut s.types, 19, &[void_ty]);
    Spv::op(&mut s.types, 33, &[fn_ty, void_ty]);
    Spv::op(&mut s.types, 20, &[bool_ty]);
    Spv::op(&mut s.types, 21, &[u32_ty, 32, 0]);
    Spv::op(&mut s.types, 22, &[f32_ty, 32]);
    Spv::op(&mut s.types, 23, &[vec2_ty, f32_ty, 2]);
    Spv::op(&mut s.types, 23, &[vec4_ty, f32_ty, 4]);
    Spv::op(&mut s.types, 30, &[push_st, u32_ty, u32_ty, u32_ty, u32_ty]);
    Spv::op(&mut s.types, 32, &[in_u32_ptr, 1, u32_ty]);
    Spv::op(&mut s.types, 32, &[out_u32_ptr, 3, u32_ty]);
    Spv::op(&mut s.types, 32, &[out_vec2_ptr, 3, vec2_ty]);
    Spv::op(&mut s.types, 32, &[out_vec4_ptr, 3, vec4_ty]);
    Spv::op(&mut s.types, 32, &[push_st_ptr, 9, push_st]);
    Spv::op(&mut s.types, 32, &[push_u32_ptr, 9, u32_ty]);

    Spv::op(&mut s.decs, 71, &[push_st, 2]); // Block
    for i in 0..4u32 {
        Spv::op(&mut s.decs, 72, &[push_st, i, 35, i * 4]); // Offset
    }

    let c_u = |s: &mut Spv, v: u32| {
        let id = s.id();
        Spv::op(&mut s.types, 43, &[u32_ty, id, v]);
        id
    };
    let c_f = |s: &mut Spv, v: f32| {
        let id = s.id();
        Spv::op(&mut s.types, 43, &[f32_ty, id, v.to_bits()]);
        id
    };
    let c0 = c_u(&mut s, 0);
    let c1 = c_u(&mut s, 1);
    let c2 = c_u(&mut s, 2);
    let c3 = c_u(&mut s, 3);
    let c_tag1 = c_u(&mut s, 0x22);
    let c_tag2 = c_u(&mut s, 0x55);

    let cf0 = c_f(&mut s, 0.0);
    let cf1 = c_f(&mut s, 1.0);
    let cfm = c_f(&mut s, -0.5);
    let cfp = c_f(&mut s, 0.5);
    let cfm_w10 = c_f(&mut s, -5.0);
    let cfp_w10 = c_f(&mut s, 5.0);
    let cf10 = c_f(&mut s, 10.0);

    let pos_c = s.id();
    let pos_a = s.id();
    let pos_a_w10 = s.id();
    let pos_b = s.id();
    let uv_c = s.id();
    let uv_a = s.id();
    let uv_b = s.id();
    Spv::op(&mut s.types, 44, &[vec4_ty, pos_c, cfm, cfm, cf0, cf1]);
    Spv::op(&mut s.types, 44, &[vec4_ty, pos_a, cfp, cfm, cf0, cf1]);
    Spv::op(
        &mut s.types,
        44,
        &[vec4_ty, pos_a_w10, cfp_w10, cfm_w10, cf0, cf10],
    );
    Spv::op(&mut s.types, 44, &[vec4_ty, pos_b, cfm, cfp, cf0, cf1]);
    Spv::op(&mut s.types, 44, &[vec2_ty, uv_c, cf0, cf0]);
    Spv::op(&mut s.types, 44, &[vec2_ty, uv_a, cf1, cf0]);
    Spv::op(&mut s.types, 44, &[vec2_ty, uv_b, cf0, cf1]);

    let v_vid = s.id();
    let v_pos = s.id();
    let v_uv = s.id();
    let v_tag = s.id();
    let v_push = s.id();
    Spv::op(&mut s.vars, 59, &[in_u32_ptr, v_vid, 1]);
    Spv::op(&mut s.vars, 59, &[out_vec4_ptr, v_pos, 3]);
    Spv::op(&mut s.vars, 59, &[out_vec2_ptr, v_uv, 3]);
    Spv::op(&mut s.vars, 59, &[out_u32_ptr, v_tag, 3]);
    Spv::op(&mut s.vars, 59, &[push_st_ptr, v_push, 9]);

    Spv::op(&mut s.decs, 71, &[v_vid, 11, 42]); // BuiltIn VertexIndex
    Spv::op(&mut s.decs, 71, &[v_pos, 11, 0]); // BuiltIn Position
    Spv::op(&mut s.decs, 71, &[v_uv, 30, 0]); // Location 0
    Spv::op(&mut s.decs, 71, &[v_tag, 30, 1]); // Location 1
    Spv::op(&mut s.decs, 71, &[v_tag, 14]); // Flat

    let mut ep = vec![0, main_id];
    ep.extend(Spv::pack_str("main"));
    ep.extend([v_vid, v_pos, v_uv, v_tag, v_push]);
    Spv::op(&mut s.eps, 15, &ep);

    Spv::op(&mut s.body, 54, &[void_ty, main_id, 0, fn_ty]);
    let lbl = s.id();
    Spv::op(&mut s.body, 248, &[lbl]);

    let load_push = |s: &mut Spv, member: u32| {
        let p = s.id();
        let v = s.id();
        Spv::op(&mut s.body, 65, &[push_u32_ptr, p, v_push, member]);
        Spv::op(&mut s.body, 61, &[u32_ty, v, p]);
        v
    };
    let perm = load_push(&mut s, c0);
    let flip = load_push(&mut s, c1);
    let flat_v0 = load_push(&mut s, c2);
    let vary_w = load_push(&mut s, c3);

    let vid = s.id();
    Spv::op(&mut s.body, 61, &[u32_ty, vid, v_vid]);

    // Effective vertex index within the primitive: swap 1 and 2 if flip != 0.
    let flip_on = s.id();
    let is_1 = s.id();
    let is_2 = s.id();
    let swapped_1 = s.id();
    let swapped = s.id();
    let eff_v = s.id();
    Spv::op(&mut s.body, 171, &[bool_ty, flip_on, flip, c0]); // INotEqual
    Spv::op(&mut s.body, 170, &[bool_ty, is_1, vid, c1]); // IEqual
    Spv::op(&mut s.body, 170, &[bool_ty, is_2, vid, c2]);
    Spv::op(&mut s.body, 169, &[u32_ty, swapped_1, is_1, c2, vid]);
    Spv::op(&mut s.body, 169, &[u32_ty, swapped, is_2, c1, swapped_1]);
    Spv::op(&mut s.body, 169, &[u32_ty, eff_v, flip_on, swapped, vid]);

    // corner_idx = (eff_v + perm) % 3
    let sum = s.id();
    let corner = s.id();
    Spv::op(&mut s.body, 128, &[u32_ty, sum, eff_v, perm]);
    Spv::op(&mut s.body, 137, &[u32_ty, corner, sum, c3]); // UMod

    let c_eq_0 = s.id();
    let c_eq_1 = s.id();
    Spv::op(&mut s.body, 170, &[bool_ty, c_eq_0, corner, c0]);
    Spv::op(&mut s.body, 170, &[bool_ty, c_eq_1, corner, c1]);

    let vary_w_on = s.id();
    let pos_a_sel = s.id();
    let pos_12 = s.id();
    let pos = s.id();
    Spv::op(&mut s.body, 171, &[bool_ty, vary_w_on, vary_w, c0]); // INotEqual
    Spv::op(
        &mut s.body,
        169,
        &[vec4_ty, pos_a_sel, vary_w_on, pos_a_w10, pos_a],
    );
    Spv::op(
        &mut s.body,
        169,
        &[vec4_ty, pos_12, c_eq_1, pos_a_sel, pos_b],
    );
    Spv::op(&mut s.body, 169, &[vec4_ty, pos, c_eq_0, pos_c, pos_12]);

    let uv_12 = s.id();
    let uv = s.id();
    Spv::op(&mut s.body, 169, &[vec2_ty, uv_12, c_eq_1, uv_a, uv_b]);
    Spv::op(&mut s.body, 169, &[vec2_ty, uv, c_eq_0, uv_c, uv_12]);

    // Tag uses raw vid so provoking vertex v[0] ALWAYS carries flat_v0!
    let v_eq_0 = s.id();
    let v_eq_1 = s.id();
    let tag_12 = s.id();
    let tag = s.id();
    Spv::op(&mut s.body, 170, &[bool_ty, v_eq_0, vid, c0]);
    Spv::op(&mut s.body, 170, &[bool_ty, v_eq_1, vid, c1]);
    Spv::op(&mut s.body, 169, &[u32_ty, tag_12, v_eq_1, c_tag1, c_tag2]);
    Spv::op(&mut s.body, 169, &[u32_ty, tag, v_eq_0, flat_v0, tag_12]);

    Spv::op(&mut s.body, 62, &[v_pos, pos]);
    Spv::op(&mut s.body, 62, &[v_uv, uv]);
    Spv::op(&mut s.body, 62, &[v_tag, tag]);
    Spv::op(&mut s.body, 253, &[]);
    Spv::op(&mut s.body, 56, &[]);
    s.finish()
}

fn rect_list_fs() -> Vec<u32> {
    let mut s = Spv::new();
    Spv::op(&mut s.caps, 17, &[1]); // Shader

    let main_id = s.id();
    let void_ty = s.id();
    let fn_ty = s.id();
    let u32_ty = s.id();
    let f32_ty = s.id();
    let vec2_ty = s.id();
    let vec4_ty = s.id();
    let in_u32_ptr = s.id();
    let in_vec2_ptr = s.id();
    let out_vec4_ptr = s.id();
    let push_st = s.id();
    let push_st_ptr = s.id();

    Spv::op(&mut s.types, 19, &[void_ty]);
    Spv::op(&mut s.types, 33, &[fn_ty, void_ty]);
    Spv::op(&mut s.types, 21, &[u32_ty, 32, 0]);
    Spv::op(&mut s.types, 22, &[f32_ty, 32]);
    Spv::op(&mut s.types, 23, &[vec2_ty, f32_ty, 2]);
    Spv::op(&mut s.types, 23, &[vec4_ty, f32_ty, 4]);
    Spv::op(&mut s.types, 30, &[push_st, u32_ty, u32_ty, u32_ty, u32_ty]);
    Spv::op(&mut s.types, 32, &[in_u32_ptr, 1, u32_ty]);
    Spv::op(&mut s.types, 32, &[in_vec2_ptr, 1, vec2_ty]);
    Spv::op(&mut s.types, 32, &[out_vec4_ptr, 3, vec4_ty]);
    Spv::op(&mut s.types, 32, &[push_st_ptr, 9, push_st]);

    Spv::op(&mut s.decs, 71, &[push_st, 2]); // Block
    for i in 0..4u32 {
        Spv::op(&mut s.decs, 72, &[push_st, i, 35, i * 4]); // Offset
    }

    let c_255 = s.id();
    let c_1 = s.id();
    Spv::op(&mut s.types, 43, &[f32_ty, c_255, 255.0f32.to_bits()]);
    Spv::op(&mut s.types, 43, &[f32_ty, c_1, 1.0f32.to_bits()]);

    let v_uv = s.id();
    let v_tag = s.id();
    let v_col = s.id();
    let v_push = s.id();
    Spv::op(&mut s.vars, 59, &[in_vec2_ptr, v_uv, 1]);
    Spv::op(&mut s.vars, 59, &[in_u32_ptr, v_tag, 1]);
    Spv::op(&mut s.vars, 59, &[out_vec4_ptr, v_col, 3]);
    Spv::op(&mut s.vars, 59, &[push_st_ptr, v_push, 9]);

    Spv::op(&mut s.decs, 71, &[v_uv, 30, 0]); // Location 0
    Spv::op(&mut s.decs, 71, &[v_tag, 30, 1]); // Location 1
    Spv::op(&mut s.decs, 71, &[v_tag, 14]); // Flat
    Spv::op(&mut s.decs, 71, &[v_col, 30, 0]); // Location 0

    let mut ep = vec![4, main_id];
    ep.extend(Spv::pack_str("main"));
    ep.extend([v_uv, v_tag, v_col, v_push]);
    Spv::op(&mut s.eps, 15, &ep);
    Spv::op(&mut s.modes, 16, &[main_id, 7]); // OriginUpperLeft

    Spv::op(&mut s.body, 54, &[void_ty, main_id, 0, fn_ty]);
    let lbl = s.id();
    Spv::op(&mut s.body, 248, &[lbl]);
    let uv = s.id();
    let u = s.id();
    let v = s.id();
    let tag = s.id();
    let tag_f = s.id();
    let b = s.id();
    let col = s.id();
    Spv::op(&mut s.body, 61, &[vec2_ty, uv, v_uv]);
    Spv::op(&mut s.body, 81, &[f32_ty, u, uv, 0]);
    Spv::op(&mut s.body, 81, &[f32_ty, v, uv, 1]);
    Spv::op(&mut s.body, 61, &[u32_ty, tag, v_tag]);
    Spv::op(&mut s.body, 112, &[f32_ty, tag_f, tag]); // ConvertUToF
    Spv::op(&mut s.body, 136, &[f32_ty, b, tag_f, c_255]); // FDiv
    Spv::op(&mut s.body, 80, &[vec4_ty, col, u, v, b, c_1]);
    Spv::op(&mut s.body, 62, &[v_col, col]);
    Spv::op(&mut s.body, 253, &[]);
    Spv::op(&mut s.body, 56, &[]);
    s.finish()
}

/// Variant of [`rect_list_fs`] that also reads `BuiltIn SubgroupLocalInvocationId`
/// decorated with `Flat` and no `Location`, matching what `gfx10-spv` emits for
/// fragment shaders accessing the subgroup lane ID.
fn rect_list_fs_subgroup_lane(max_subgroup_size: u32) -> Vec<u32> {
    let mut s = Spv::new();
    Spv::op(&mut s.caps, 17, &[1]); // Shader
    Spv::op(&mut s.caps, 17, &[61]); // GroupNonUniform

    let main_id = s.id();
    let void_ty = s.id();
    let fn_ty = s.id();
    let bool_ty = s.id();
    let u32_ty = s.id();
    let f32_ty = s.id();
    let vec2_ty = s.id();
    let vec4_ty = s.id();
    let in_u32_ptr = s.id();
    let in_vec2_ptr = s.id();
    let out_vec4_ptr = s.id();
    let push_st = s.id();
    let push_st_ptr = s.id();

    Spv::op(&mut s.types, 19, &[void_ty]);
    Spv::op(&mut s.types, 33, &[fn_ty, void_ty]);
    Spv::op(&mut s.types, 20, &[bool_ty]);
    Spv::op(&mut s.types, 21, &[u32_ty, 32, 0]);
    Spv::op(&mut s.types, 22, &[f32_ty, 32]);
    Spv::op(&mut s.types, 23, &[vec2_ty, f32_ty, 2]);
    Spv::op(&mut s.types, 23, &[vec4_ty, f32_ty, 4]);
    Spv::op(&mut s.types, 30, &[push_st, u32_ty, u32_ty, u32_ty, u32_ty]);
    Spv::op(&mut s.types, 32, &[in_u32_ptr, 1, u32_ty]);
    Spv::op(&mut s.types, 32, &[in_vec2_ptr, 1, vec2_ty]);
    Spv::op(&mut s.types, 32, &[out_vec4_ptr, 3, vec4_ty]);
    Spv::op(&mut s.types, 32, &[push_st_ptr, 9, push_st]);

    Spv::op(&mut s.decs, 71, &[push_st, 2]); // Block
    for i in 0..4u32 {
        Spv::op(&mut s.decs, 72, &[push_st, i, 35, i * 4]); // Offset
    }

    let c_max_sg = s.id();
    let c_255 = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    Spv::op(&mut s.types, 43, &[u32_ty, c_max_sg, max_subgroup_size]);
    Spv::op(&mut s.types, 43, &[f32_ty, c_255, 255.0f32.to_bits()]);
    Spv::op(&mut s.types, 43, &[f32_ty, c_0, 0.0f32.to_bits()]);
    Spv::op(&mut s.types, 43, &[f32_ty, c_1, 1.0f32.to_bits()]);

    let v_uv = s.id();
    let v_tag = s.id();
    let v_lane = s.id();
    let v_col = s.id();
    let v_push = s.id();
    Spv::op(&mut s.vars, 59, &[in_vec2_ptr, v_uv, 1]);
    Spv::op(&mut s.vars, 59, &[in_u32_ptr, v_tag, 1]);
    Spv::op(&mut s.vars, 59, &[in_u32_ptr, v_lane, 1]);
    Spv::op(&mut s.vars, 59, &[out_vec4_ptr, v_col, 3]);
    Spv::op(&mut s.vars, 59, &[push_st_ptr, v_push, 9]);

    Spv::op(&mut s.decs, 71, &[v_uv, 30, 0]); // Location 0
    Spv::op(&mut s.decs, 71, &[v_tag, 30, 1]); // Location 1
    Spv::op(&mut s.decs, 71, &[v_tag, 14]); // Flat
    Spv::op(&mut s.decs, 71, &[v_lane, 11, 41]); // BuiltIn SubgroupLocalInvocationId
    Spv::op(&mut s.decs, 71, &[v_lane, 14]); // Flat
    Spv::op(&mut s.decs, 71, &[v_col, 30, 0]); // Location 0

    let mut ep = vec![4, main_id];
    ep.extend(Spv::pack_str("main"));
    ep.extend([v_uv, v_tag, v_lane, v_col, v_push]);
    Spv::op(&mut s.eps, 15, &ep);
    Spv::op(&mut s.modes, 16, &[main_id, 7]); // OriginUpperLeft

    Spv::op(&mut s.body, 54, &[void_ty, main_id, 0, fn_ty]);
    let lbl = s.id();
    Spv::op(&mut s.body, 248, &[lbl]);
    let uv = s.id();
    let u = s.id();
    let v = s.id();
    let tag = s.id();
    let tag_f = s.id();
    let b = s.id();
    let lane = s.id();
    let lane_ok = s.id();
    let a = s.id();
    let col = s.id();
    Spv::op(&mut s.body, 61, &[vec2_ty, uv, v_uv]);
    Spv::op(&mut s.body, 81, &[f32_ty, u, uv, 0]);
    Spv::op(&mut s.body, 81, &[f32_ty, v, uv, 1]);
    Spv::op(&mut s.body, 61, &[u32_ty, tag, v_tag]);
    Spv::op(&mut s.body, 112, &[f32_ty, tag_f, tag]); // ConvertUToF
    Spv::op(&mut s.body, 136, &[f32_ty, b, tag_f, c_255]); // FDiv
    Spv::op(&mut s.body, 61, &[u32_ty, lane, v_lane]);
    Spv::op(&mut s.body, 176, &[bool_ty, lane_ok, lane, c_max_sg]); // ULessThan
    Spv::op(&mut s.body, 169, &[f32_ty, a, lane_ok, c_1, c_0]); // Select
    Spv::op(&mut s.body, 80, &[vec4_ty, col, u, v, b, a]);
    Spv::op(&mut s.body, 62, &[v_col, col]);
    Spv::op(&mut s.body, 253, &[]);
    Spv::op(&mut s.body, 56, &[]);
    s.finish()
}

pub(crate) fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    let gpu: &dyn HostGpu = &host;

    if !gpu.features().rect_list {
        println!("SKIPPED: rect list: device {device_name} lacks geometryShader");
        return Ok(());
    }

    let vs_words = rect_list_vs();
    let fs_words = rect_list_fs();
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];

    let make_pipe = |front_face: FrontFace| {
        gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs_words), "main"),
            vertices: &[],
            topology: PrimitiveTopology::RectList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState {
                cull: CullMode::Back,
                front_face,
                ..RasterState::default()
            },
            sample_count: 1,
        })
    };

    // Debug: verify with CullMode::None first!
    let pipe_cw = make_pipe(FrontFace::Clockwise)?;
    let pipe_ccw = make_pipe(FrontFace::CounterClockwise)?;
    let (can_frag_subgroup, max_subgroup_size) = {
        let f = &host.context().features;
        (
            f.subgroup_supported_stages
                .contains(vk::ShaderStageFlags::FRAGMENT)
                && f.subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::BASIC)
                && f.max_subgroup_size > 0,
            f.max_subgroup_size,
        )
    };
    let pipe_subgroup_lane = if can_frag_subgroup {
        let fs_lane_words = rect_list_fs_subgroup_lane(max_subgroup_size);
        Some(gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fs_lane_words),
                "main",
            ),
            vertices: &[],
            topology: PrimitiveTopology::RectList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState {
                cull: CullMode::Back,
                front_face: FrontFace::Clockwise,
                ..RasterState::default()
            },
            sample_count: 1,
        })?)
    } else {
        println!(
            "SKIPPED: rect list subgroup_lane: device {device_name} lacks fragment BASIC subgroup support"
        );
        None
    };

    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rt_view = gpu.create_texture_view(&TextureViewDesc {
        texture: rt,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let rt_bytes = (SIZE * SIZE * 4) as u64;
    let readback = gpu.create_buffer(
        &BufferDesc::new(
            rt_bytes,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Readback),
    )?;
    // DrawIndirectCommand { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
    let indirect_buf = gpu.create_buffer(
        &BufferDesc::new(
            16,
            BufferUsage {
                indirect: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(indirect_buf, 0, 16)?;
        let cmd_words: [u32; 4] = [3, 1, 0, 0];
        let cmd_bytes: Vec<u8> = cmd_words.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write(0, &cmd_bytes)?;
        gpu.unmap_buffer(w);
    }
    let indirect_addr = gpu.buffer_address(indirect_buf)?;

    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let mut fence_val = 0u64;

    let mut run_case = |label: &str,
                        pipe: gantry_host_api::GraphicsPipelineId,
                        perm: u32,
                        flip: u32,
                        flat_v0: u32,
                        vary_w: bool,
                        indirect: bool,
                        expect_drawn: bool|
     -> Result<()> {
        fence_val += 1;
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                colour,
                if fence_val == 1 {
                    ResourceState::Common
                } else {
                    ResourceState::CopySource
                },
                ResourceState::RenderTarget,
            )],
        )?;
        let attach = [ColorAttachment::clear(rt_view, clear)];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, SIZE as f32, SIZE as f32)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipe)?;
        gpu.set_root_constants(
            list,
            RootConstants::new(0, &[perm, flip, flat_v0, u32::from(vary_w)]),
        )?;
        if indirect {
            gpu.draw_indirect(list, IndirectArgs::draws(indirect_addr, 1))?;
        } else {
            gpu.draw(list, DrawArgs::new(3))?;
        }
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: SIZE * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
        gpu.end_command_list(list)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))?;
        gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;

        let mut pixels = vec![0u8; rt_bytes as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, rt_bytes)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * SIZE + x) * 4) as usize;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        ensure!(
            pixel(4, 4) == CLEAR_RGBA,
            "{label}: outside pixel mismatch: {:?}",
            pixel(4, 4)
        );
        // Check all 4 quadrants including extrapolated V3 at (44, 44).
        for (qname, x, y) in [
            ("Q0(C)", 20u32, 20u32),
            ("Q1(A)", 44u32, 20u32),
            ("Q2(B)", 20u32, 44u32),
            ("Q3(V3)", 44u32, 44u32),
        ] {
            let p = pixel(x, y);
            if !expect_drawn {
                ensure!(
                    p == CLEAR_RGBA,
                    "{label} {qname}: expected culled clear color {CLEAR_RGBA:?}, got {p:?}"
                );
            } else if vary_w {
                // Under varying w (corner A scaled by w=10), verify full NDC coverage
                // including the extrapolated corner V3, plus flat provoking tag v[0].
                ensure!(
                    p[2] == flat_v0 as u8 && p[3] == 255,
                    "{label} {qname} at ({x},{y}): got {p:?}, want b={flat_v0} a=255"
                );
            } else {
                let u_want = (((x as f32 + 0.5) / SIZE as f32) * 2.0 - 1.0 + 0.5) * 255.0;
                let v_want = (((y as f32 + 0.5) / SIZE as f32) * 2.0 - 1.0 + 0.5) * 255.0;
                ensure!(
                    (f32::from(p[0]) - u_want).abs() <= 2.0
                        && (f32::from(p[1]) - v_want).abs() <= 2.0
                        && p[2] == flat_v0 as u8
                        && p[3] == 255,
                    "{label} {qname} at ({x},{y}): got {p:?}, want (~{u_want:.1}, ~{v_want:.1}, {flat_v0}, 255)"
                );
            }
        }
        Ok(())
    };

    // All 3 right-angle corner permutations with CW front face (unflipped drawn) and CCW (flipped drawn).
    for perm in 0..3u32 {
        let tag = 195 + perm * 5;
        run_case(
            &format!("perm={perm} cw_pipe unflipped(drawn)"),
            pipe_cw,
            perm,
            0,
            tag,
            false,
            false,
            true,
        )?;
        run_case(
            &format!("perm={perm} cw_pipe flipped(culled)"),
            pipe_cw,
            perm,
            1,
            tag,
            false,
            false,
            false,
        )?;
        run_case(
            &format!("perm={perm} ccw_pipe flipped(drawn)"),
            pipe_ccw,
            perm,
            1,
            tag,
            false,
            false,
            true,
        )?;
        run_case(
            &format!("perm={perm} ccw_pipe unflipped(culled)"),
            pipe_ccw,
            perm,
            0,
            tag,
            false,
            false,
            false,
        )?;
    }
    // Varying-w case: C=(-0.5,-0.5,0,1), A=(5,-5,0,10), B=(-0.5,0.5,0,1) -> V3 must land at NDC (0.5,0.5).
    run_case(
        "varying_w perm=0 cw_pipe",
        pipe_cw,
        0,
        0,
        219,
        true,
        false,
        true,
    )?;
    // Indirect draw with RectList.
    run_case(
        "indirect perm=2 cw_pipe",
        pipe_cw,
        2,
        0,
        211,
        false,
        true,
        true,
    )?;
    // FS declaring Flat BuiltIn SubgroupLocalInvocationId (no Location).
    if let Some(pipe_lane) = pipe_subgroup_lane {
        run_case(
            "subgroup_lane perm=1 cw_pipe",
            pipe_lane,
            1,
            0,
            223,
            false,
            false,
            true,
        )?;
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(indirect_buf);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    if let Some(pipe_lane) = pipe_subgroup_lane {
        gpu.destroy_graphics_pipeline(pipe_lane);
    }
    gpu.destroy_graphics_pipeline(pipe_ccw);
    gpu.destroy_graphics_pipeline(pipe_cw);
    gpu.destroy_root_signature(sig);
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    let lane_note = if can_frag_subgroup {
        " + subgroup_lane"
    } else {
        " + subgroup_lane(SKIPPED)"
    };
    println!(
        "device: {device_name} | gfxstage --rect-list PASS | 3 perms x CW/CCW cull + UV4Q + flat v[0] + varying_w + draw_indirect{lane_note}"
    );
    Ok(())
}
