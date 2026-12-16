Closes #

## What changed

<!-- One concise paragraph. -->

## Verification

- [ ] `cargo test --workspace` passes
- [ ] `cargo fmt -p gantry-host -- --check` passes (never run `cargo fmt --all` or `-p gfx10-spv`)
- [ ] `cargo check --workspace --all-targets` and `--features wgsl` pass
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passes
- [ ] Covering demo runs cleanly with `--validation` (include GPU model, driver, and output summary)
- [ ] `python3 -I tools/privacy_scan.py .` reports 0 hits

## Notes

<!-- Traps, follow-ups, or anything the reviewer should know. -->
