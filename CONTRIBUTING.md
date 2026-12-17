# Contributing to Gantry

Gantry is an MIT-licensed Vulkan 1.3 host layer (`gantry-host-api` / `gantry-host`) and AMD RDNA2 (GFX10.3) machine-code to SPIR-V 1.6 compiler (`gfx10-spv`). Contributions backed by Vulkan validation and CPU readback checks are welcome.

Reference docs:
- [README.md](README.md) — workspace layout, hardware tiers, quickstart
- [docs/architecture.md](docs/architecture.md) — crate boundaries, shader ABI, `VkHost` locking and lifetimes
- [docs/demos.md](docs/demos.md) — integration proof binaries and readbacks
- [docs/rfc/](docs/rfc/) — design records `0002`–`0022`

All contributions are licensed under the [MIT License](LICENSE). No CLA is required.

---

## Build & Verification Gate

Requires stable Rust **`1.88+`** (edition 2024 / let chains).

```bash
cargo test --workspace
cargo fmt -p gantry-host -- --check
cargo check --workspace --all-targets
cargo check --workspace --all-targets --features wgsl
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

**Formatting rule:** Do **not** run `cargo fmt --all` or `cargo fmt -p gfx10-spv`. Imported decoder/IR files (`gfx10/`, `ir.rs`, `io.rs`) keep their original layout. Format `gantry-host` with `cargo fmt -p gantry-host` and keep edits under `crates/gfx10-spv/src/spirv/` rustfmt-clean.

### Running a Single Test

```bash
cargo test -p gfx10-spv follows_far_jumps
cargo test -p gfx10-spv spirv::tests::memory::descriptor_load_feeds_a_global_access -- --exact
```

### Vulkan Validation Gate

CPU unit tests do not prove emitted SPIR-V is valid Vulkan SPIR-V or executes accurately on a driver. The demo binaries in `crates/gantry-host/src/bin/` are the integration proofs:

```bash
cargo run --release --bin probe
cargo run --release --bin raymarch -- --device <N> --validation
cargo run --release --bin resources -- --device <N> --vkhost --validation
cargo run --release --features wgsl --bin edge -- --device <N> --validation
```

- **Any validation error fails the run.** Each demo counts `VK_LAYER_KHRONOS_validation` errors and exits non-zero if any occur.
- **CI coverage:** GitHub Actions runs `linux-lavapipe` (`cargo test --release --workspace` + `bash scripts/linux-validation.sh` on `ubuntu-24.04`), `linux-check`, `windows-check`, and `privacy`. Add any new headless demo to `scripts/linux-validation.sh` in the same PR.
- **Local `spirv-val`:** If the Vulkan SDK is installed, validate dumped modules with `spirv-val --target-env vulkan1.3`.

---

## Hardware & Bug Reports

Use the GitHub issue templates:

- **[Hardware Report](.github/ISSUE_TEMPLATE/hardware_report.yml)** — demo failures or validation errors on a specific GPU, driver, or OS.
- **[Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml)** — reproducible build, unit test, or compiler/host bugs.
- **[Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml)** — missing ISA opcodes, host capabilities, or platform surfaces.

For hardware reports, include:

```bash
cargo run --release --bin probe
vulkaninfo --summary
cargo run --release --bin <demo> -- --device <N> --validation
```

---

## Pull Request Guidelines

1. **Focused scope:** One capability, bug fix, or RFC slice per PR.
2. **Evidence:** Include unit tests; for shader or host changes, include the exact `--validation` demo command and pass output.
3. **Sync docs:** Update `README.md`, `docs/architecture.md`, or `docs/demos.md` in the same PR when changing crate boundaries, ABI layouts, CLI flags, or supported capabilities.
4. **Green CI:** All four CI checks (`linux-lavapipe`, `linux-check`, `windows-check`, `privacy`) must pass before merge.

---

## Clean-Room Policy

Gantry contains no game code, console firmware, game assets, shader dumps, or title-specific logic. This applies to git commits, issues, PRs, and comments:

- **Never** attach or paste game files, ROMs, executables, assets, firmware, shader dumps, GPU/RenderDoc captures, or screenshots of copyrighted content.
- **Never** name commercial titles, publishers, or levels in code, tests, commits, or issues. Describe the ISA sequence, API call, or synthetic readback instead.
- **Never** add title-specific conditionals or hashes. Reduce bugs to minimal hand-assembled ISA sequences or synthetic buffers.
- **Never** commit machine-specific paths, credentials, or session IDs (`python3 -I tools/privacy_scan.py .` must report 0 hits).
- **Attribution:** Record any new dependency or derived table in [THIRD_PARTY.md](THIRD_PARTY.md). Do not copy source code from other runtimes or emulators.

---

## AI Assistance Policy

AI-assisted contributions are welcome provided the author understands every line submitted, discloses AI assistance in the PR description, runs the verification gate locally, and can address review feedback directly.
