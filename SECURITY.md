# Security Policy

Gantry is a Vulkan 1.3 host layer and an AMD RDNA2 (GFX10.3) machine-code to SPIR-V 1.6 compiler. Because it parses untrusted shader machine words, descriptor records, and host API state, bugs in bounds checks, memory lifetimes, or SPIR-V emission can become memory-safety or correctness issues.

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.0-alpha.2` / `main` | Yes (best-effort alpha fixes on `main`) |
| Older commits / forks | No |

## Reporting a Vulnerability

**Do not open a public GitHub issue for a security vulnerability.**

Use GitHub private vulnerability reporting (**Security -> Advisories -> Report a vulnerability**):

`https://github.com/jdominick05/gantry/security/advisories/new`

Include:
- Commit or release tag tested and platform (OS, GPU, driver, Vulkan API version);
- Attacker-controlled input and security impact;
- Minimal reproduction built from hand-written GFX10 machine words, synthetic buffers, or a demo binary;
- Expected vs. actual behavior and any `[validation]` output.

**Clean-room rule:** Never attach game files, console firmware, shader dumps, or GPU captures, and never name commercial titles. Reduce the report to the minimal instruction sequence or byte layout.

## Scope

**In scope:**
- **`crates/gantry-host`**: Memory safety in Vulkan FFI wrappers, object lifetimes and deferred destruction, timeline ordering, barrier translation data races, descriptor/offset bounds checks, command-list validation bypasses.
- **`crates/gfx10-spv`**: Decoder, SSA IR, CFG planner, or SPIR-V emitter bugs where untrusted machine words trigger panics, out-of-bounds accesses, invalid SPIR-V, or broken bounds/predication guarantees.

**Out of scope:**
- Bugs inside upstream Vulkan drivers, loaders, or Khronos validation layers.
- Missing ISA opcodes or unimplemented features (open a normal issue).
- Guest CPU process sandboxing (isolating guest execution is the caller's responsibility).

## Response Process

Responses are best-effort: we aim to acknowledge reports within 5 business days, coordinate a fix on `main`, and publish a GitHub Security Advisory with credit (or anonymously on request). There is no bug bounty program.
