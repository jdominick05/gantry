---
name: Roadmap Task / RFC Slice
about: Track a focused implementation slice, ISA lowering, or host capability
title: "[task] "
labels: enhancement
assignees: ""
---

## Goal

<!-- One paragraph: what this change makes true, referencing the relevant RFC if applicable. -->

## Acceptance Criteria

- [ ] Implementation covers the documented behavior and fails closed (`Unsupported` / typed error) on unimplemented shapes.
- [ ] Unit tests and/or a demo readback prove correctness under `--validation` (0 validation errors).
- [ ] Relevant docs (`README.md`, `docs/architecture.md`, `docs/demos.md`, or RFC status) updated in the same PR.

## Verification

```bash
cargo test --workspace
cargo run --release --bin <demo> -- --device <N> --validation
cargo fmt -p gantry-host -- --check
python3 -I tools/privacy_scan.py .
```

## Out of Scope

<!-- Explicitly list what this task does NOT cover so follow-up work stays clean. -->
