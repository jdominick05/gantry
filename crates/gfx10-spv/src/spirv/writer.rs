//! SPIR-V binary encoding constants and word-stream [`Writer`].

// SPIR-V opcodes used by this slice.
pub(super) const OP_NAME: u32 = 5;
pub(super) const OP_CAPABILITY: u32 = 17;
pub(super) const OP_MEMORY_MODEL: u32 = 14;
pub(super) const OP_ENTRY_POINT: u32 = 15;
pub(super) const OP_EXECUTION_MODE: u32 = 16;
pub(super) const OP_TYPE_VOID: u32 = 19;
pub(super) const OP_TYPE_FUNCTION: u32 = 33;
pub(super) const OP_FUNCTION: u32 = 54;
/// SPIR-V FunctionControl::None (`0x0`).
pub(super) const FN_CONTROL_NONE: u32 = 0x0;
/// SPIR-V FunctionControl::DontInline (`0x2`): emit on outlined helpers so
/// compilers that honor the hint avoid re-inlining them into the entry point.
pub(super) const FN_CONTROL_DONT_INLINE: u32 = 0x2;
pub(super) const OP_FUNCTION_PARAMETER: u32 = 55;
pub(super) const OP_FUNCTION_END: u32 = 56;
pub(super) const OP_FUNCTION_CALL: u32 = 57;
pub(super) const OP_LABEL: u32 = 248;
pub(super) const OP_BRANCH: u32 = 249;
pub(super) const OP_RETURN: u32 = 253;
pub(super) const OP_RETURN_VALUE: u32 = 254;
pub(super) const OP_UNREACHABLE: u32 = 255;
pub(super) const OP_TYPE_FLOAT: u32 = 22;
pub(super) const OP_TYPE_VECTOR: u32 = 23;
pub(super) const OP_EXT_INST_IMPORT: u32 = 11;
pub(super) const OP_EXT_INST: u32 = 12;
pub(super) const OP_TYPE_POINTER: u32 = 32;
pub(super) const OP_CONSTANT: u32 = 43;
pub(super) const OP_VARIABLE: u32 = 59;
pub(super) const OP_LOAD: u32 = 61;
pub(super) const OP_STORE: u32 = 62;
pub(super) const OP_DECORATE: u32 = 71;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = 80;
pub(super) const DECORATION_LOCATION: u32 = 30;
/// SPIR-V ExecutionMode OriginUpperLeft: Vulkan's framebuffer origin.
pub(super) const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
/// SPIR-V ExecutionMode LocalSize.
pub(super) const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
/// SPIR-V Capability & ExecutionMode SignedZeroInfNanPreserve (core in SPIR-V 1.4+ / Vulkan 1.2+).
pub(super) const CAPABILITY_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
pub(super) const EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
/// SPIR-V Capability & ExecutionMode DenormFlushToZero (core in SPIR-V 1.4+ / Vulkan 1.2+).
pub(super) const CAPABILITY_DENORM_FLUSH_TO_ZERO: u32 = 4465;
pub(super) const EXECUTION_MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
pub(super) const STORAGE_OUTPUT: u32 = 3;

pub(super) const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.6: Vulkan 1.3 accepts it without extra features.
pub(super) const VERSION: u32 = 0x0001_0600;
/// Capability Shader, memory model Logical, addressing model GLSL450.
pub(super) const CAPABILITY_SHADER: u32 = 1;
pub(super) const CAPABILITY_FLOAT64: u32 = 10;
pub(super) const CAPABILITY_DOT_PRODUCT_4X8_PACKED: u32 = 6018;
pub(super) const CAPABILITY_DOT_PRODUCT: u32 = 6019;
pub(super) const MEMORY_MODEL_LOGICAL: u32 = 0;
pub(super) const ADDRESSING_GLSL450: u32 = 1;

// SPIR-V opcodes and types the multi-block emitter needs.
pub(super) const OP_UNDEF: u32 = 1;
pub(super) const OP_TYPE_BOOL: u32 = 20;
pub(super) const OP_ACCESS_CHAIN: u32 = 65;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = 81;
pub(super) const OP_U_CONVERT: u32 = 113;
pub(super) const OP_S_CONVERT: u32 = 114;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = 120;
pub(super) const OP_IADD: u32 = 128;
pub(super) const OP_IMUL: u32 = 132;
pub(super) const OP_U_MOD: u32 = 137;
pub(super) const MEMORY_ACCESS_ALIGNED: u32 = 2;
pub(super) const OP_CONSTANT_TRUE: u32 = 41;
pub(super) const OP_CONSTANT_FALSE: u32 = 42;
pub(super) const OP_COPY_OBJECT: u32 = 83;
pub(super) const OP_BITCAST: u32 = 124;
pub(super) const OP_IS_NAN: u32 = 156;
pub(super) const OP_BITWISE_AND: u32 = 199;
pub(super) const OP_NOT: u32 = 200;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
pub(super) const OP_SELECT: u32 = 169;
pub(super) const OP_LOGICAL_EQUAL: u32 = 164;
pub(super) const OP_LOGICAL_NOT_EQUAL: u32 = 165;
pub(super) const OP_LOGICAL_OR: u32 = 166;
pub(super) const OP_LOGICAL_AND: u32 = 167;
pub(super) const OP_LOGICAL_NOT: u32 = 168;
pub(super) const OP_I_EQUAL: u32 = 170;
pub(super) const OP_I_NOT_EQUAL: u32 = 171;
pub(super) const OP_U_GREATER_THAN: u32 = 172;
pub(super) const OP_S_GREATER_THAN: u32 = 173;
pub(super) const OP_U_GREATER_THAN_EQUAL: u32 = 174;
pub(super) const OP_S_GREATER_THAN_EQUAL: u32 = 175;
pub(super) const OP_U_LESS_THAN: u32 = 176;
pub(super) const OP_S_LESS_THAN: u32 = 177;
pub(super) const OP_U_LESS_THAN_EQUAL: u32 = 178;
pub(super) const OP_S_LESS_THAN_EQUAL: u32 = 179;
pub(super) const OP_F_ORD_EQUAL: u32 = 180;
pub(super) const OP_F_UNORD_EQUAL: u32 = 181;
pub(super) const OP_F_ORD_NOT_EQUAL: u32 = 182;
pub(super) const OP_F_UNORD_NOT_EQUAL: u32 = 183;
pub(super) const OP_F_ORD_LESS_THAN: u32 = 184;
pub(super) const OP_F_UNORD_LESS_THAN: u32 = 185;
pub(super) const OP_F_ORD_GREATER_THAN: u32 = 186;
pub(super) const OP_F_UNORD_GREATER_THAN: u32 = 187;
pub(super) const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
pub(super) const OP_F_UNORD_LESS_THAN_EQUAL: u32 = 189;
pub(super) const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
pub(super) const OP_F_UNORD_GREATER_THAN_EQUAL: u32 = 191;
pub(super) const OP_PHI: u32 = 245;
pub(super) const OP_LOOP_MERGE: u32 = 246;
pub(super) const OP_SELECTION_MERGE: u32 = 247;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = 250;
pub(super) const OP_SWITCH: u32 = 251;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
pub(super) const OP_BITWISE_OR: u32 = 197;

// S7b: the dword LDS atomics (RFC 0007 section 5.5).
pub(super) const OP_ATOMIC_LOAD: u32 = 227;
pub(super) const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
pub(super) const OP_ATOMIC_I_ADD: u32 = 234;
pub(super) const OP_ATOMIC_I_SUB: u32 = 235;
pub(super) const OP_ATOMIC_S_MIN: u32 = 236;
pub(super) const OP_ATOMIC_U_MIN: u32 = 237;
pub(super) const OP_ATOMIC_S_MAX: u32 = 238;
pub(super) const OP_ATOMIC_U_MAX: u32 = 239;
pub(super) const OP_ATOMIC_AND: u32 = 240;
pub(super) const OP_ATOMIC_OR: u32 = 241;
pub(super) const OP_ATOMIC_XOR: u32 = 242;
/// Relaxed: the atomic is indivisible, and the `s_barrier` (S7d) supplies the
/// acquire-release edge. Vulkan forbids `Relaxed | WorkgroupMemory` on an
/// atomic (VUID-StandaloneSpirv-MemorySemantics-10871), so no storage-class
/// bit is set; the pointer is Workgroup storage and the barrier's
/// `AcquireRelease | WorkgroupMemory` names the edge.
pub(super) const MEMORY_SEMANTICS_RELAXED: u32 = 0;
/// S7d: one `s_barrier` becomes one `OpControlBarrier` (RFC 0007 section 5.6).
pub(super) const OP_CONTROL_BARRIER: u32 = 224;
/// `AcquireRelease | WorkgroupMemory`: every LDS write before the barrier is
/// visible to every invocation after it (RFC 0007 section 5.6). `spirv-val`
/// requires a non-relaxed order to name one of Vulkan's storage classes, and
/// `WorkgroupMemory` is `0x100` (`CrossWorkgroupMemory` is `0x200`).
pub(super) const MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE: u32 = 0x108;
/// `s_waitcnt_vscnt` becomes one `OpMemoryBarrier`.
pub(super) const OP_MEMORY_BARRIER: u32 = 225;
/// `Acquire | UniformMemory`: Device-scope acquire load for coherent loads
/// that decide a wait loop.
pub(super) const MEMORY_SEMANTICS_DEVICE_ACQUIRE: u32 = 0x42;
/// `AcquireRelease | UniformMemory | ImageMemory`: buffer (including
/// `PhysicalStorageBuffer`) and image writes.
pub(super) const MEMORY_SEMANTICS_DEVICE_ACQUIRE_RELEASE: u32 = 0x848;
/// An `s_barrier` directly after `s_waitcnt_vscnt` also publishes those writes.
pub(super) const MEMORY_SEMANTICS_WORKGROUP_AND_DEVICE_ACQUIRE_RELEASE: u32 = 0x948;

// RFC 0006 section 4.2: a wave decision materialises the mask with one ballot,
// and the branch tests its zero. The ballot is a uvec4 bitfield in
// ScopeSubgroup, not a 64-bit integer.
/// Subgroup vote (`OpGroupNonUniformAny`) for wave zero/nonzero tests.
pub(super) const OP_GROUP_NON_UNIFORM_ANY: u32 = 335;
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT: u32 = 339;
/// S6b: broadcast one invocation's value (lane 0 or an explicit lane).
pub(super) const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
/// S6b: the first active lane of a ballot, for `v_readfirstlane_b32`.
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u32 = 343;
/// S7c: one DPP instruction's cross-lane move (RFC 0007 section 6.1).
pub(super) const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
/// S7c: whether a DPP source lane is active, for `fi = 0`.
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u32 = 341;
pub(super) const OP_GROUP_NON_UNIFORM_S_MIN: u32 = 353;
pub(super) const OP_GROUP_NON_UNIFORM_U_MIN: u32 = 354;
pub(super) const OP_GROUP_NON_UNIFORM_S_MAX: u32 = 356;
pub(super) const OP_GROUP_NON_UNIFORM_U_MAX: u32 = 357;
pub(super) const OP_GROUP_NON_UNIFORM_BITWISE_AND: u32 = 359;
pub(super) const OP_GROUP_NON_UNIFORM_BITWISE_OR: u32 = 360;
pub(super) const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
pub(super) const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
pub(super) const GROUP_OP_REDUCE: u32 = 0;
pub(super) const OP_BIT_COUNT: u32 = 205;
pub(super) const OP_BITWISE_XOR: u32 = 198;
pub(super) const OP_I_SUB: u32 = 130;
pub(super) const OP_I_MUL: u32 = 132;
pub(super) const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
pub(super) const CAPABILITY_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub(super) const CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub(super) const CAPABILITY_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
/// S7c: the DPP shuffle's capability.
pub(super) const CAPABILITY_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub(super) const SCOPE_SUBGROUP: u32 = 3;
/// SPIR-V `Scope` Workgroup: the LDS atomic's scope (RFC 0007 section 5.5).
pub(super) const SCOPE_WORKGROUP: u32 = 2;
/// `SubgroupLocalInvocationId`: the lane index `v_mbcnt` masks below.
pub(super) const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// RFC 0005's fixed texture set and the S5e1/S5e2/storage image shapes.
pub(super) const CAPABILITY_SAMPLED_1D: u32 = 43;
pub(super) const CAPABILITY_IMAGE_1D: u32 = 44;
pub(super) const CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub(super) const CAPABILITY_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub(super) const CAPABILITY_SHADER_NON_UNIFORM: u32 = 5301;
pub(super) const CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
pub(super) const CAPABILITY_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
pub(super) const CAPABILITY_STORAGE_IMAGE_ARRAY_NON_UNIFORM: u32 = 5309;
pub(super) const CAPABILITY_MIN_LOD: u32 = 42;
pub(super) const CAPABILITY_SAMPLED_CUBE_ARRAY: u32 = 45;
pub(super) const CAPABILITY_IMAGE_QUERY: u32 = 50;
pub(super) const CAPABILITY_INT64_ATOMICS: u32 = 12;
pub(super) const CAPABILITY_INT64_IMAGE_EXT: u32 = 5016;
pub(super) const OP_TYPE_IMAGE: u32 = 25;
pub(super) const OP_TYPE_SAMPLER: u32 = 26;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
pub(super) const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
/// RFC 0007 section 5.1: the LDS array's `OpTypeArray`.
pub(super) const OP_TYPE_ARRAY: u32 = 28;
pub(super) const OP_IMAGE_TEXEL_POINTER: u32 = 60;
pub(super) const OP_IMAGE_FETCH: u32 = 95;
pub(super) const OP_IMAGE_READ: u32 = 98;
pub(super) const OP_IMAGE_WRITE: u32 = 99;
pub(super) const OP_SAMPLED_IMAGE: u32 = 86;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
pub(super) const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 89;
pub(super) const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
pub(super) const OP_IMAGE_GATHER: u32 = 96;
pub(super) const OP_IMAGE_DREF_GATHER: u32 = 97;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
pub(super) const OP_IMAGE_QUERY_SIZE: u32 = 104;
pub(super) const OP_IMAGE_QUERY_LOD: u32 = 105;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = 106;
pub(super) const OP_ATOMIC_EXCHANGE: u32 = 229;
pub(super) const IMAGE_OPERAND_BIAS: u32 = 1;
/// `OpImageFetch`/`OpImageSampleExplicitLod`'s `Lod` image operand.
pub(super) const IMAGE_OPERAND_LOD: u32 = 2;
pub(super) const IMAGE_OPERAND_GRAD: u32 = 4;
pub(super) const IMAGE_OPERAND_CONST_OFFSET: u32 = 8;
pub(super) const IMAGE_OPERAND_MIN_LOD: u32 = 128;
pub(super) const IMAGE_FORMAT_R32UI: u32 = 33;
pub(super) const IMAGE_FORMAT_R64UI: u32 = 40;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for `VK_FORMAT_R32_UINT` (`IMG_FORMAT_32_UINT`).
pub(super) const FORMAT_R32_UINT: u32 = 0x14;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for non-`R32Uint` unsigned integer formats (`IMG_FORMAT_8_8_8_8_UINT`).
pub(super) const FORMAT_UINT_UNKNOWN: u32 = 0x3C;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for stencil-only views (`IMG_FORMAT_8_UINT`).
pub(super) const FORMAT_STENCIL_UINT: u32 = 0x05;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for signed integer formats (`IMG_FORMAT_32_SINT`).
pub(super) const FORMAT_SINT_UNKNOWN: u32 = 0x15;
/// Bit 29 of `SQ_IMG_RSRC_WORD1`, set on storage (`binding 2`) T# records so
/// `image_load`, `image_load_mip`, and `image_get_resinfo` dispatch to binding 2.
/// `FORMAT` occupies `[28:20]` and `WIDTH_LO` occupies `[31:30]`.
pub(super) const STORAGE_IMAGE_FLAG: u32 = 1 << 29;
/// S# `word 1` bit 0: set when sampler state is float-only (border, linear, aniso, compare).
pub(crate) const SAMPLER_FLOAT_ONLY: u32 = 1;
pub(super) const STORAGE_CLASS_IMAGE: u32 = 11;
pub(super) const SCOPE_DEVICE: u32 = 1;
pub(super) const DECORATION_BINDING: u32 = 33;
pub(super) const DECORATION_DESCRIPTOR_SET: u32 = 34;
pub(super) const DECORATION_NON_UNIFORM: u32 = 5300;
pub(super) const STORAGE_UNIFORM_CONSTANT: u32 = 0;
/// SPIR-V StorageClass Workgroup, the LDS address space (RFC 0007).
pub(super) const STORAGE_WORKGROUP: u32 = 4;
pub(super) const STORAGE_PRIVATE: u32 = 6;
/// SPIR-V StorageClass Function, used for private per-invocation scratch.
pub(super) const STORAGE_FUNCTION: u32 = 7;
/// MIMG `dim`: 0 is 1D, 1 is 2D, 2 is 3D, 3 is Cube/CubeArray, 4 is 1D array, 5 is 2D array (6/7 MSAA).
pub(super) const IMAGE_DIM_1D: u32 = 0;
pub(super) const IMAGE_DIM_2D: u32 = 1;
pub(super) const IMAGE_DIM_3D: u32 = 2;
pub(super) const IMAGE_DIM_CUBE: u32 = 3;
pub(super) const IMAGE_DIM_1D_ARRAY: u32 = 4;
pub(super) const IMAGE_DIM_2D_ARRAY: u32 = 5;

/// GLSL.std.450 `UMin`.
pub(super) const GLSL_U_MIN: u32 = 38;

pub(super) const OP_FADD: u32 = 129;
pub(super) const OP_FSUB: u32 = 131;
pub(super) const OP_FMUL: u32 = 133;

#[derive(Default)]
struct BranchPreds {
    cur_label: u32,
    preds: std::collections::HashMap<u32, Vec<u32>>,
}

impl BranchPreds {
    fn observe(&mut self, opcode: u32, operands: &[u32]) {
        match opcode {
            OP_FUNCTION => {
                self.cur_label = 0;
                self.preds.clear();
            }
            OP_LABEL => {
                if let Some(&label) = operands.first() {
                    self.cur_label = label;
                }
            }
            OP_BRANCH => {
                if let Some(&target) = operands.first() {
                    self.record(target);
                }
            }
            OP_BRANCH_CONDITIONAL => {
                if operands.len() >= 3 {
                    self.record(operands[1]);
                    self.record(operands[2]);
                }
            }
            OP_SWITCH => {
                if operands.len() >= 2 {
                    self.record(operands[1]);
                    for pair in operands[2..].chunks_exact(2) {
                        self.record(pair[1]);
                    }
                }
            }
            _ => {}
        }
    }

    fn record(&mut self, target: u32) {
        if self.cur_label != 0 {
            let list = self.preds.entry(target).or_default();
            if !list.contains(&self.cur_label) {
                list.push(self.cur_label);
            }
        }
    }
}

pub(super) struct Writer {
    words: Vec<u32>,
    next_id: u32,
    branch_preds: Option<BranchPreds>,
}

impl Writer {
    pub(super) fn new() -> Self {
        Self {
            words: vec![MAGIC, VERSION, 0, 0, 0],
            next_id: 1,
            branch_preds: None,
        }
    }

    pub(super) fn scratch_from(next_id: u32) -> Self {
        Self {
            words: Vec::new(),
            next_id,
            branch_preds: None,
        }
    }

    pub(super) fn next_id(&self) -> u32 {
        self.next_id
    }

    pub(super) fn words(&self) -> &[u32] {
        &self.words
    }

    pub(super) fn append_raw(&mut self, words: &[u32], next_id: u32) {
        self.words.extend_from_slice(words);
        self.next_id = next_id;
    }

    pub(super) fn enable_branch_preds(&mut self) {
        self.branch_preds = Some(BranchPreds::default());
    }

    pub(super) fn preds_of(&self, target: u32) -> Vec<u32> {
        self.branch_preds
            .as_ref()
            .and_then(|bp| bp.preds.get(&target))
            .cloned()
            .unwrap_or_default()
    }

    pub(super) fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(super) fn op(&mut self, opcode: u32, operands: &[u32]) {
        let word_count = operands.len() as u32 + 1;
        self.words.push((word_count << 16) | opcode);
        self.words.extend_from_slice(operands);
        if let Some(preds) = &mut self.branch_preds {
            preds.observe(opcode, operands);
        }
    }

    /// A SPIR-V literal string: UTF-8 plus a NUL, padded to whole words.
    pub(super) fn string(&mut self, text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    /// Insert instructions immediately after the instruction defining
    /// `after_id` inside `fn_id`. Used for hoisted lane-derived SSA values so
    /// they stay in the entry block after `OpVariable` declarations and the
    /// hoisted `SubgroupLocalInvocationId` load.
    pub(super) fn splice_after_def(&mut self, fn_id: u32, after_id: u32, ops: &[(u32, Vec<u32>)]) {
        if ops.is_empty() {
            return;
        }
        let mut at = 5;
        let mut in_fn = false;
        let mut insert_at = None;
        while at < self.words.len() {
            let word = self.words[at];
            let len = (word >> 16) as usize;
            let op = word & 0xFFFF;
            debug_assert!(len >= 1);
            if op == OP_FUNCTION && len >= 5 && self.words[at + 2] == fn_id {
                in_fn = true;
            } else if in_fn
                && matches!(op, OP_LOAD | OP_BITWISE_AND)
                && len >= 4
                && self.words[at + 2] == after_id
            {
                insert_at = Some(at + len);
                break;
            } else if in_fn && op == OP_FUNCTION_END {
                break;
            }
            at += len;
        }
        let pos = insert_at.expect("hoisted lane id definition in entry block");
        let total_words: usize = ops.iter().map(|(_, args)| 1 + args.len()).sum();
        let mut extra = Vec::with_capacity(total_words);
        for (op, args) in ops {
            let word_count = args.len() as u32 + 1;
            extra.push((word_count << 16) | op);
            extra.extend_from_slice(args);
        }
        self.words.splice(pos..pos, extra);
    }

    pub(super) fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}
