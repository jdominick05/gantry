#!/usr/bin/env bash
# Run the headless host demos on Mesa lavapipe (CPU Vulkan) with the Khronos
# validation layer enabled, so every run proves the Vulkan API usage on a
# second implementation. CI runs this on ubuntu-24.04.
#
# Locally this needs mesa-vulkan-drivers, vulkan-tools and
# vulkan-validationlayers installed. The script never calls sudo and never
# picks a device index: pointing the loader at lavapipe leaves exactly one
# device, which is the one the demos select by default.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

die() {
    echo "error: $*" >&2
    exit 1
}

icd=""
for candidate in \
    /usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    /usr/share/vulkan/icd.d/lvp_icd.json; do
    if [[ -f "$candidate" ]]; then
        icd="$candidate"
        break
    fi
done
[[ -n "$icd" ]] || die "lavapipe ICD not found in /usr/share/vulkan/icd.d (install mesa-vulkan-drivers)"

# VK_DRIVER_FILES is the current name; VK_ICD_FILENAMES is kept for loaders
# that predate it.
export VK_DRIVER_FILES="$icd"
export VK_ICD_FILENAMES="$icd"
echo "using lavapipe ICD: $icd"

command -v vulkaninfo >/dev/null 2>&1 || die "vulkaninfo not found (install vulkan-tools)"

summary="$(vulkaninfo --summary 2>&1)" || die "vulkaninfo --summary failed with the lavapipe ICD:
$summary"

# The demos need Vulkan 1.3. vulkaninfo prints apiVersion either as a dotted
# version or as the packed VkApiVersion value (sometimes both); accept either.
api_line="$(grep -m1 -E '^[[:space:]]*apiVersion' <<<"$summary" || true)"
[[ -n "$api_line" ]] || die "vulkaninfo --summary reported no Vulkan device:
$summary"
if [[ "$api_line" =~ ([0-9]+)\.([0-9]+) ]]; then
    major="${BASH_REMATCH[1]}"
    minor="${BASH_REMATCH[2]}"
else
    [[ "$api_line" =~ ([0-9]+) ]] || die "cannot parse apiVersion from: $api_line"
    packed="${BASH_REMATCH[1]}"
    major=$((packed >> 22))
    minor=$(((packed >> 12) & 0x3ff))
fi
if ((major < 1 || (major == 1 && minor < 3))); then
    die "lavapipe reports Vulkan $major.$minor; the demos need Vulkan 1.3:
$summary"
fi

# Context::new only enables the validation layer when it is installed and
# otherwise prints a warning and continues, so check it here.
grep -Fq 'VK_LAYER_KHRONOS_validation' <<<"$summary" ||
    die "VK_LAYER_KHRONOS_validation is not available (install vulkan-validationlayers)"

full="$(vulkaninfo 2>&1)" || die "vulkaninfo failed with the lavapipe ICD:
$full"
grep -Fq 'VK_EXT_descriptor_buffer' <<<"$full" ||
    die "lavapipe does not expose VK_EXT_descriptor_buffer (Mesa is too old for compute --descriptor-buffer)"

# RFC 0006: execguard, execwave and waveops are wave-state modules. They
# ballot the lane bit or broadcast a lane and request an exact 32-lane
# subgroup, so they need subgroupSizeControl, a 32-wide range, the BALLOT
# operation and subgroupBroadcastDynamicId. A device that cannot provide the
# exact width refuses the pipeline rather than splitting the wave; keep the
# lane-local demos on such a device.
wave_state=1
grep -Eq 'subgroupSizeControl[[:space:]]*=[[:space:]]*true' <<<"$full" || wave_state=0
grep -Eq 'VK_SUBGROUP_FEATURE_BALLOT_BIT|supportedOperations[[:space:]]*=[[:space:]]*0x[0-9a-fA-F]*[89a-fA-F]' <<<"$full" || wave_state=0
grep -Eq 'subgroupBroadcastDynamicId[[:space:]]*=[[:space:]]*true' <<<"$full" || wave_state=0
min_subgroup="$(sed -n 's/.*minSubgroupSize[[:space:]]*=[[:space:]]*\([0-9][0-9]*\).*/\1/p' <<<"$full" | head -n1)"
max_subgroup="$(sed -n 's/.*maxSubgroupSize[[:space:]]*=[[:space:]]*\([0-9][0-9]*\).*/\1/p' <<<"$full" | head -n1)"
if [[ -z "$min_subgroup" || -z "$max_subgroup" ]] ||
    ((min_subgroup > 32 || 32 > max_subgroup)); then
    wave_state=0
fi

# S7c's dpp needs the same exact 32-lane width and SHUFFLE operation on top of
# the wave-state guard. It ballots EXEC for fi:0, so BALLOT is required too.
shuffle_state=$wave_state
grep -Eq 'VK_SUBGROUP_FEATURE_SHUFFLE_BIT' <<<"$full" || shuffle_state=0

# (#274) `AddressMode::MirrorOnce` needs Vulkan 1.2's samplerMirrorClampToEdge.
# `texsample --vkhost` below reads mirror-once texels back exactly where the
# feature exists and checks the named refusal where it does not; say which
# branch lavapipe takes, by the feature's name.
if grep -Eq 'samplerMirrorClampToEdge[[:space:]]*=[[:space:]]*true' <<<"$full"; then
    echo "lavapipe reports samplerMirrorClampToEdge: texsample --vkhost reads mirror-once texels back"
else
    echo "lavapipe lacks samplerMirrorClampToEdge: texsample --vkhost checks the \"sampler mirror once\" refusal"
fi

# (RFC 0012 SX2) `Features::sampler_reduction` needs samplerFilterMinmax and
# filterMinmaxImageComponentMapping. `texsample --vkhost` reads min and max
# back where both exist (and prints the formats that lack the min/max feature)
# and checks the named refusal where one is missing; say which branch lavapipe
# takes, by the features' names.
if grep -Eq 'samplerFilterMinmax[[:space:]]*=[[:space:]]*true' <<<"$full" &&
    grep -Eq 'filterMinmaxImageComponentMapping[[:space:]]*=[[:space:]]*true' <<<"$full"; then
    echo "lavapipe reports samplerFilterMinmax and filterMinmaxImageComponentMapping: texsample --vkhost reads min/max reduction back"
else
    echo "lavapipe lacks samplerFilterMinmax or filterMinmaxImageComponentMapping: texsample --vkhost checks the \"sampler reduction\" refusal"
fi

# (RFC 0012 SX3) `Features::sampler_custom_border_colors` needs
# customBorderColors and customBorderColorWithoutFormat, and the A8 border run
# (section 14.3) needs borderColorSwizzleFromImage to compare the fallback
# path. `texsample --vkhost` reads the colour back exactly where the first two
# exist (and the descriptor-buffer sampler array took the sampler without a
# validation error) and checks the named refusal where one is missing; say
# which branch lavapipe takes, by the features' names.
if grep -Eq 'customBorderColors[[:space:]]*=[[:space:]]*true' <<<"$full" &&
    grep -Eq 'customBorderColorWithoutFormat[[:space:]]*=[[:space:]]*true' <<<"$full"; then
    echo "lavapipe reports customBorderColors and customBorderColorWithoutFormat: texsample --vkhost reads custom border colours back"
    if grep -Eq 'borderColorSwizzleFromImage[[:space:]]*=[[:space:]]*true' <<<"$full"; then
        echo "lavapipe reports borderColorSwizzleFromImage: texsample --vkhost compares the A8 fallback border"
    else
        echo "lavapipe lacks borderColorSwizzleFromImage: texsample --vkhost names the A8 fallback border as undefined and does not draw it"
    fi
else
    echo "lavapipe lacks customBorderColors or customBorderColorWithoutFormat: texsample --vkhost checks the \"sampler custom border colour\" refusal"
fi

# (RFC 0015 F4, open item O6) the native 16-bit interface needs
# `storageInputOutput16` and `shaderFloat16`. `gfxstage --f16io --native` below
# builds a `Float16` + `StorageInputOutput16` pair on a device that has both and
# prints what the driver's interpolation does (`native_f16_io: matches_isa=...`,
# a measurement, not a pass condition), and a named `SKIPPED:` line where one is
# missing; say which of the two lavapipe reports, by the features' names, so the
# CI log carries the answer. `fragmentShaderBarycentric` is the RFC's third line.
for feature in storageInputOutput16 shaderFloat16 fragmentShaderBarycentric; do
    if grep -Eq "$feature[[:space:]]*=[[:space:]]*true" <<<"$full"; then
        echo "lavapipe reports $feature"
    else
        echo "lavapipe lacks $feature"
    fi
done

# (RFC 0014 H2, H3) `VK_EXT_mesh_shader`: `probe` prints the mesh line from
# the same `MeshLimits` value `VkHost::mesh_limits()` returns, and
# `resources --vkhost` below runs the device-free mesh pipeline checks against
# the device's own limits, holds `Features::mesh_shaders` to the floor and, where
# it is met, draws a hand-assembled mesh module directly and from indirect
# records against a CPU reference, and (S8a, S8b) `gfxstage --mesh` draws a
# translated one-wave GFX10 mesh program and 128-lane two-wave64 join programs. Say which branch lavapipe takes, by the
# feature's name; a device that reports meshShader must show it in the probe,
# so the branch cannot pass by silently not running.
mesh_state=0
if grep -Eq 'meshShader[[:space:]]*=[[:space:]]*true' <<<"$full"; then
    mesh_state=1
fi

# Build all required release demo binaries up front to avoid repeated
# `cargo run` startup/fingerprint overhead across 60+ demo invocations.
# Default-feature binaries are built separately from the four
# `required-features = ["wgsl"]` binaries so each runs with the exact same
# feature set as before.
target_dir="${CARGO_TARGET_DIR:-target}"
bin_dir="${target_dir%/}/release"

plain_bins=(
    address
    alu
    alu2
    branches
    cbuffer
    descriptor
    execmem
    fidelity
    formats
    gfxstage
    global
    inline_bench
    mubuf
    placed_resources
    raymarch
    resources
    scc
    select
    smem
    texload
    texsample
    texstore
    threads
    visual_suite
)
if [[ "$mesh_state" == 1 ]]; then
    plain_bins+=(probe)
fi
if [[ "$wave_state" == 1 ]]; then
    plain_bins+=(execguard execwave waveops ldsatomics lds)
fi
if [[ "$shuffle_state" == 1 ]]; then
    plain_bins+=(dpp)
fi

plain_bin_args=()
for bin in "${plain_bins[@]}"; do
    plain_bin_args+=(--bin "$bin")
done

wgsl_bins=(commands compute edge graphics pipebin)
wgsl_bin_args=()
for bin in "${wgsl_bins[@]}"; do
    wgsl_bin_args+=(--bin "$bin")
done

echo "building release demo binaries (target dir: $target_dir)"
cargo build --release --locked -p gantry-host "${plain_bin_args[@]}"
cargo build --release --locked -p gantry-host --features wgsl "${wgsl_bin_args[@]}"

run_demo() {
    local bin="$1"
    shift
    [[ -x "$bin_dir/$bin" ]] || die "missing built binary: $bin_dir/$bin"
    echo "running: $bin $*"
    "$bin_dir/$bin" "$@"
}

if [[ "$mesh_state" == 1 ]]; then
    echo "lavapipe reports meshShader: probe prints mesh_extension=true and resources --vkhost draws the mesh module and checks the mesh refusals by name, and gfxstage --mesh draws the translated one-wave mesh program and the 128-lane two-wave64 join programs against an edge-function reference, and a mesh program with 16-bit parameter rows (RFC 0015) read by the f16 interpolation pair"
    [[ -x "$bin_dir/probe" ]] || die "missing built binary: $bin_dir/probe"
    probe_out="$("$bin_dir/probe")"
    grep -Fq 'mesh_extension=true' <<<"$probe_out" ||
        die "vulkaninfo reports meshShader, but probe does not print mesh_extension=true"
else
    echo "lavapipe lacks meshShader: probe prints mesh_extension=false and resources --vkhost checks that every mesh entry point answers \"mesh shaders\" and the flag is false, and gfxstage --mesh prints SKIPPED"
fi

echo "running headless demos with --validation"
# compute, graphics, commands and edge compile WGSL test shaders, so they are
# `required-features = ["wgsl"]` bins (naga is optional, off by default).
run_demo compute --descriptor-buffer --validation
# Prints "not supported" where the driver lacks VK_KHR_pipeline_binary.
run_demo pipebin --sets 2 --ops 20 --validation
run_demo texload --validation
run_demo texload --bvh-stub --validation
run_demo texload --bvh --bvh-telemetry --validation
run_demo texsample --validation
run_demo texsample --vkhost --validation
run_demo texsample --vkhost --heap --validation
# (RFC 0013 VH2) slot budgets and scrub on release: a released image slot's
# heap records read zero, a copy of one is zero, and the sampler array fills.
run_demo texsample --vkhost --heap --scrub --validation
# (#372) two static samplers sampled with no S# loaded into SGPRs.
run_demo texsample --vkhost --static --validation
run_demo texstore --validation
run_demo raymarch --validation
if [[ "$wave_state" == 1 ]]; then
    run_demo execguard --validation
    run_demo execwave --validation
    run_demo waveops --validation
    # (RFC 0013 G3) a non-uniform heap index through a v_cmpx_eq_u32 /
    # s_andn2_wrexec_b32 waterfall around image_load needs the same guard.
    run_demo texload --waterfall --validation
    # S7b's ldsatomics uses v_readfirstlane for the wave base and the add-tid
    # form pins the exact 32-lane width, so it needs the same guard.
    run_demo ldsatomics --validation
    # S7d's lds D1/D2 barriers are lane-local, but the binary is gated with
    # the RFC 0007 section 8.4 wave-state cases (B2's v_readfirstlane).
    run_demo lds --validation
else
    echo "lavapipe has no 32-lane subgroup with size control and BALLOT; skipping wave-state demos (execguard, execwave, waveops, texload --waterfall, ldsatomics, lds)"
fi
if [[ "$shuffle_state" == 1 ]]; then
    # S7c's dpp needs SHUFFLE as well as the wave-state guard.
    run_demo dpp --validation
else
    echo "lavapipe has no 32-lane subgroup with size control, BALLOT and SHUFFLE; skipping the DPP demo (dpp)"
fi
run_demo execmem --validation
run_demo smem --validation
# (RFC 0013 G1 / #191) guarded s_load_dword* through a descriptor-heap root:
# reads at, past and before a heap's size against a CPU model, one- and
# two-SGPR forms, including a byte offset about 4 GiB past the base and zeroed
# fields ({base=0, size=0} and {base=0, size=256}). A wave-uniform outer branch
# skips loads when base == 0 or size < 4, while the per-dword bounds/wrap guard
# inside stays branchless via a safe-address select so lavapipe's masked-load
# lowering (RFC 0004 / RFC 0017 / Mesa issue 16515) never dereferences an
# unmapped out-of-range lane under GALLIUM_OVERRIDE_CPU_CAPS=avx or sse2
# (RFC 0013 section 16); the demo is repeated under both, five runs each.
run_demo smem --heap --validation
for cpu_caps in avx sse2; do
    for run in 1 2 3 4 5; do
        echo "smem --heap: GALLIUM_OVERRIDE_CPU_CAPS=$cpu_caps run $run"
        [[ -x "$bin_dir/smem" ]] || die "missing built binary: $bin_dir/smem"
        GALLIUM_OVERRIDE_CPU_CAPS="$cpu_caps" "$bin_dir/smem" --heap --validation
    done
done
# (#485, SW-C1) PC-relative .rodata SMEM loads: static folded dwords across
# all five SMEM widths (zero Private OpVariables) plus dynamic soffset and
# s_add_u32/s_addc_u32 reads clamped to the trimmed .rodata array.
run_demo smem --rodata --validation
run_demo cbuffer --validation
run_demo mubuf --validation
# (#187) Repeat mubuf --validation under avx and sse2 CPU caps so llvmpipe's
# vector-load lowering is exercised repeatedly with zero crashes (Mesa issue
# 16515).
for cpu_caps in avx sse2; do
    for run in 1 2 3 4 5; do
        echo "mubuf: GALLIUM_OVERRIDE_CPU_CAPS=$cpu_caps run $run"
        [[ -x "$bin_dir/mubuf" ]] || die "missing built binary: $bin_dir/mubuf"
        GALLIUM_OVERRIDE_CPU_CAPS="$cpu_caps" "$bin_dir/mubuf" --validation
    done
done
# (#278, RFC 0012 TV1) tbuffer_{load,store}_format_* with a static FORMAT:
# stores, loads and raw bytes against an independent CPU reference.
run_demo mubuf --tbuffer --validation
# (#410, RFC 0012 TV3) host-encoded typed buffer views on VkHost: all 39
# section 7.4 formats through write_descriptors + descriptor table, 64-lane
# R32Uint buffer_atomic_add, OOB SEL_1, and every section 8 refusal.
run_demo mubuf --tbuffer --vkhost --validation
run_demo resources --validation
run_demo resources --vkhost --validation
# (RFC 0013 VH1) descriptor-heap roots through HostGpu: eight records, an
# unwritten slot and one past the heap, a heap switch with and without a
# re-bind, the unset and destroyed-heap refusals, a non-uniform waterfall
# index (it prints SKIPPED where the device has no 32-lane subgroup with size
# control, BALLOT and SHUFFLE) and RFC 0005's slot 0 sentinels.
run_demo resources --vkhost --heap --validation
# (#193, #509) RFC 0011's neutral formats through VkHost: round trips, image_load,
# draws, clears, copy groups, size-compatible compressed <-> uncompressed block
# copies (direct + tail-mip/edge-block staging fallback), the usage matrix and
# the named refusals. A usage lavapipe lacks for a mapped format is refused by
# name and the demo checks that against lavapipe's own format features.
run_demo formats --vkhost --validation
# (#198) RFC 0011's A8 fallback: `--a8 both` above is the default (it prints
# `SKIPPED: a8 cross-check: device has no native A8` and checks the fallback
# against the documented values when lavapipe has no native A8); the
# fallback host alone and the mixed host (which skips on a device without
# native A8) are named here so CI runs each.
run_demo formats --vkhost --validation --a8 fallback
run_demo formats --vkhost --validation --a8 mixed
# #174: the buffer-copy trace plays the same on MockHost and VkHost, with
# validation on. The portable-suite test in the same target stays ignored
# until descriptor heaps and the destroy-while-recording policy land (#170).
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --test conformance
# A transition also orders accesses through another buffer over the same memory.
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --test aliased_buffers
# Live GPU buffer address ranges cover caller buffers, descriptor heaps, placed aliases and imports.
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --test buffer_addresses
# Sampling a freed or never-written fixed-set slot reads zero and keeps the device alive.
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --test stale_slot
# The slots `texture_view_slots` answers are the indexes in the heap records
# shaders read; only a test inside the crate sees the record bytes.
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --lib -- texture_view_slots_are_the_indexes
# Reserved textures: the bind paths run on any device with sparse 2D images.
# The output says whether unbound reads were checked (that needs
# residencyNonResidentStrict) or why the tests did not run.
GANTRY_VKHOST_CONFORMANCE=1 cargo test --release --locked -p gantry-host --lib -- tests_reserved --nocapture --test-threads=1
# Again with binds that end after their queue is idle, as on a second queue.
GANTRY_VKHOST_CONFORMANCE=1 GANTRY_VKHOST_BIND_LAG_MS=20 cargo test --release --locked -p gantry-host --lib -- tests_reserved --test-threads=1
run_demo graphics --emitted --validation
run_demo gfxstage --validation
run_demo gfxstage --f16io --validation
# (RFC 0007 section 6.5) `fi = 1` DPP in the pixel stage: prints a named
# `SKIPPED:` line where the device lacks the demote feature or the pixel
# stage's subgroup operations, and exits 0.
run_demo gfxstage --dpp-pixel --validation
# (#430) v_permlane16_b32 / v_permlanex16_b32 in graphics stages: runs
# compile-time refusal checks and prints a named `SKIPPED:` line when
# subgroupSize < 32 or subgroup operations are missing, exiting 0.
run_demo gfxstage --permlane --validation
# (#446) Graphics-stage integer masks + fragment !HelperInvocation ballot:
# runs compile-time refusal checks and prints a named `SKIPPED:` line when
# fragment subgroup-size pinning (32/64) is absent, exiting 0.
run_demo gfxstage --int-mask --validation
# (RFC 0007 section 6.6) an implicit-LOD sample under a narrowed EXEC: the
# x-derivative comes only through the EXEC-masked lanes' coordinates and
# selects mip 1; prints a named `SKIPPED:` where a feature is missing.
run_demo gfxstage --masked-sample --validation
# (#369) a pixel selection whose merge is the virtual exit: prints a named
# `SKIPPED:` line where the device lacks the demote feature, and exits 0.
run_demo gfxstage --nest-exit --validation
# (#391) exports and memory side effects under whole-quad mode: prints a
# named `SKIPPED:` line where the device lacks the demote feature, and
# exits 0.
run_demo gfxstage --wqm-side --validation
# (#373) raw perspective-centre barycentrics via BaryCoordKHR across
# TriangleList, TriangleStrip, LineList/LineStrip and PointList: prints a
# named `SKIPPED:` line where VK_KHR_fragment_shader_barycentric is absent.
run_demo gfxstage --barycentric --validation
# (#455) opt-in PositionOutputs and Vertex exp pos1..pos3 (ClipDistance,
# CullDistance, PointSize, Layer, ViewportIndex via RDNA 2 side-bus): prints a
# named `SKIPPED:` line for any missing optional device feature or limit.
run_demo gfxstage --pos-outputs --validation
run_demo gfxstage --rect-list --validation
run_demo gfxstage --f16io --native --validation
run_demo gfxstage --mesh --validation
# (RFC 0014 S8d) the LDS/barrier mesh programs are lane-local (no subgroup
# size to pin), so they draw on lavapipe; the shared-memory budget section
# refuses and draws at lavapipe's own mesh shared-memory limit.
run_demo gfxstage --mesh --lds --validation
# (RFC 0014 S8c) the wave-state mesh program needs the mesh stage pinned to
# subgroup size 64, which lavapipe cannot do (its subgroup size is fixed and the
# mesh stage is not in requiredSubgroupSizeStages): there the demo prints a
# named `SKIPPED: mesh wave-state: ...` line (the host's `mesh subgroup size`
# answer, or subgroup operations that do not cover the mesh stage) and exits 0.
run_demo gfxstage --mesh --wave-state --validation
run_demo commands --validation
run_demo edge --validation
run_demo address --validation
run_demo global --validation
run_demo threads --validation
run_demo alu --validation
run_demo alu2 --validation
run_demo scc --validation
run_demo fidelity --validation
run_demo inline_bench --validation --runs 1
run_demo select --validation
run_demo branches --validation
run_demo descriptor --validation
run_demo placed_resources --validation
run_demo visual_suite --all --validation --dump-dir target/visual-actual
python3 -I tools/visual_check.py --self-test
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs
