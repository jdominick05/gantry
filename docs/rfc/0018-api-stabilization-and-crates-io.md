# RFC 0018 — `0.1` -> `0.2` Public API Stabilization & `crates.io` Publishing

- **Status:** Proposed (Target: `v0.2.0`)
- **Crates:** `gantry-host-api`, `gfx10-spv`, `gantry-host`, `gantry-demos` (new)

## Problem

1. `gfx10-spv` currently exposes 18 `emit*` entry points (`emit`, `emit_io`, `emit_address_probe`, `emit_compute*`, `emit_vertex_root*`, `emit_fragment_root*`, `emit_mesh_root*`) and an unused `ShaderError::NotDxbc` variant.
2. `gantry-host` bundles all 33 demo binaries under `src/bin/`, exposes pre-`VkHost` modules publicly, and returns `anyhow::Result<Self>` from `VkHost::new`.
3. `gantry-host` uses Rust `edition = "2021"` while `gfx10-spv` and `gantry-host-api` use `edition = "2024"`.

## Proposed Design

1. **Unified `gfx10-spv` entry API:** Consolidate onto `emit_{compute,vertex,fragment,mesh}` (or a `ShaderCompiler` builder) taking `&EmitOptions`, move or deprecate minimal test helpers (`emit`, `emit_io`, `emit_address_probe`), remove `ShaderError::NotDxbc`, and enable `#![deny(missing_docs)]`.
2. **Split demo binaries:** Move `crates/gantry-host/src/bin/*` into a separate `crates/gantry-demos` (`publish = false`) workspace member so `gantry-host` stays a library crate.
3. **Typed `VkHost` errors & module visibility:** Replace `anyhow::Result` in `gantry-host` public APIs with a typed `VkHostError`; move pre-`VkHost` concrete helpers (`sync::Frames`, low-level wrappers) behind `pub(crate)` or an explicit `lowlevel` module.
4. **Edition alignment & publishing:** Upgrade `gantry-host` to `edition = "2024"`, add `version = "0.2.0"` to internal path dependencies, and publish `gantry-host-api`, `gfx10-spv`, and `gantry-host` to `crates.io`.

## Exit Criteria

- Clean `cargo publish --dry-run` for `gantry-host-api`, `gfx10-spv`, and `gantry-host`.
- Zero `missing_docs` warnings across all three crates.
- All demos passing from `crates/gantry-demos` under `--validation`.
