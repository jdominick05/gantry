# Working on Gantry

Gantry is a standalone MIT workspace: an AMD RDNA2 (GFX10.3) compiler targeting
SPIR-V 1.6 and a Vulkan 1.3 host behind a neutral API. Keep emulator and consumer
runtime dependencies out of all three crates.

## Before editing

- Read [CONTRIBUTING.md](CONTRIBUTING.md), then the relevant section of
  [architecture.md](docs/architecture.md) and [design records](docs/rfc/).
  Check the current implementation and its callers before relying on an RFC's
  status or introducing a new helper.
- Check `git status -sb` and `git worktree list`. Fetch `origin main` and use a
  dedicated branch and sibling worktree per issue. Leave other worktrees alone.
- **Never run `cargo fmt --all` or `cargo fmt -p gfx10-spv`.** Preserve the
  imported layout of `gfx10/`, `ir.rs` and `io.rs`. Keep edited files under
  `crates/gfx10-spv/src/spirv/` rustfmt-clean. The host check is below.

## Where changes belong

- **[gantry-host-api](crates/gantry-host-api/)** is `std`-only. Keep backend and
  window types out of public signatures. [HostGpu](crates/gantry-host-api/src/host.rs)
  freezes required methods and existing signatures. Add capabilities through
  default methods (`GpuError::Unsupported`, no-op for destruction) and a
  default-off `Features` flag. Check `MockHost`, conformance and trace replay;
  run the [growth tests](crates/gantry-host-api/tests/growth.rs).
- **[gfx10-spv](crates/gfx10-spv/)** knows neither host crate. Return `ShaderError`.
  Reduce compiler bugs to hand-assembled ISA and test the affected lowering.
  For ABI changes, check both the emitter and the host's binding assumptions
  against section 5 of the architecture guide.
- **[gantry-host](crates/gantry-host/)** owns Vulkan calls and platform integration.
  Separate device-free validation from driver calls so invalid inputs can be
  tested without a GPU. Follow the [VkHost lock order](crates/gantry-host/src/vkhost/mod.rs)
  and check what keeps resources alive until submitted work completes.

## Clean room

Use public specifications and synthetic buffers, shaders and readbacks. Never
copy code or layouts from other runtimes. Keep commercial names, assets, firmware,
keys, shader dumps, captures, title-specific hashes or branches, local paths,
credentials and session IDs out of files, commits, issues and reviews. Record
new dependencies and derived tables in [THIRD_PARTY.md](THIRD_PARTY.md).

## Verification

Run from the workspace root with stable Rust 1.88 or newer. On shared machines,
use the designated Gantry `CARGO_TARGET_DIR` and acquire the workstation's CPU
lock for builds, checks, tests and docs and GPU lock for device runs. Release
only locks you acquired, including on failure.

```bash
cargo test --workspace
cargo fmt -p gantry-host -- --check
cargo check --workspace --all-targets
cargo check --workspace --all-targets --features wgsl
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

The scanner uses `git ls-files`. Include new files in the index before scanning;
require **0 hits** before pushing or opening a PR.

For shader or host changes, choose a [demo](docs/demos.md) that exercises the
changed path. Use `cargo run --release --bin probe` to pick a device. For example,
to exercise resource handling through `VkHost` on device 0:

```bash
cargo run --release --bin resources -- --device 0 --vkhost --validation
```

Check the expected readback and require **zero validation errors**. Report a
skipped capability as untested, not passed. Add new headless demos to
[scripts/linux-validation.sh](scripts/linux-validation.sh) in the same PR.

## Submission

Keep one change per PR. Update architecture, demo or user docs alongside changes
to contracts, flags and capabilities. Use the [PR template](.github/pull_request_template.md),
link the issue, disclose AI assistance and report actual commands and results.
For device runs include GPU, driver and readback evidence. Keep test totals out
of this guide and the README. Never push directly to `main`. Resolve review
threads and require all [CI jobs](.github/workflows/ci.yml) before merging.
After a squash merge, remove the merged worktree and local branch and prune
worktree metadata.
