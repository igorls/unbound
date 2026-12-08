# Changelog

All notable changes to **Unbound** are documented in this file.

## [0.1.0] - 2026-12-07

### Added
- **Unbound Studio (`unbound studio`)**: Single-binary embedded local web workbench (`axum` + React/TypeScript SPA bundled via `rust-embed`) featuring:
  - Unified Overlay Rack supporting `kb_cartridge_v1`, `subspace_v1`, `lora_v1`, and `ple_engram_v1` with disk discovery, 1-click mount/unmount, strength scaling, overlay inspection, and opt-in server default management.
  - Real-time streaming Playground & Side-by-Side A/B Arena with collapsible `<think>` reasoning traces, live `event: kb_probe` cartridge hit telemetry, mock 9-tool agentic client toggle, vision image attachments, `ArrowUp`/`ArrowDown` prompt history, and explicit token-limit notices.
  - Cartridge Studio with multi-file Markdown editing, drag-and-drop/local directory ingestion, live chunk & entity inspection, sub-millisecond retrieval simulation (including `< 80`-char multi-turn follow-ups), and 1-click compile & hot-mount.
  - Universal Client Stress Lab verifying recall, reasoning loop resistance, multi-turn follow-ups, and close-cousin Stock parity.
- **Zero-VRAM Knowledge Cartridges (`unbound compile-kb`)**: Pure-Rust domain-agnostic compiler producing lightweight `kb_cartridge_v1` `.ninfer-overlay` artifacts matching NInfer's entity + BM25 precision gate with zero GPU VRAM cost.
- **Surgical Multi-Axis Alignment Pipeline (`unbound-core`, `unbound-math`, `unbound-eval`, `unbound-pack`)**:
  - CoT-shielded Gram-Schmidt orthogonalization, MPOA row-norm preservation, fused 3D MoE expert selective surgery (`recipes/qwen4-35b-a3b-unbound-v04e.toml`), ARA L-BFGS solver, and runtime overlay export (`subspace_v1`, `lora_v1`).
  - Incremental bit-exact `.ninfer` v3 FP8/NVFP4 tensor patching (`patch-ninfer`).
  - Standalone vendored `ninfer-capi` dynamic loader and HTTP NInfer bridge (`unbound-ninfer`).
