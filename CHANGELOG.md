# Changelog

All notable changes to **Unbound** are documented in this file.

## [0.2.0] - 2026-12-21

### Added
- **Pure-Rust GGUF v3 LoRA Exporter & Inspector (`unbound-pack`, `unbound-cli`)**:
  - Added `export-overlay --kind gguf-lora [--dtype f16|bf16|f32] [--gguf-arch]` supporting both 2D dense and 3D MoE tensors with `adapter.lora.alpha = 0.0` (exact `scale = 1.0`, zero rank-rescaling drift).
  - Extended `inspect-overlay` with header-only validation and inspection for `.gguf` LoRA adapters.
  - Compatible with unmodified upstream `llama.cpp` (`llama-server` / `llama-cli` on CUDA, Metal, Vulkan, CPU) and Unsloth Studio / Desktop across all GGUF quantizations (verified on Unsloth Dynamic 3.1 `UD-IQ2_XXS` through `Q4_K_M`).
- **Unbound Studio `llama-server` Backend & GFM Markdown (`unbound-studio`, `studio/`)**:
  - Added automatic `llama-server` detection (`/lora-adapters`), per-request `lora` payload translation, live default scale toggling, `.gguf` LoRA disk discovery, and the `--server-url` CLI alias.
  - Added full GitHub-Flavored Markdown rendering (tables, ordered lists, blockquotes, and horizontal rules).
- **Hard-Boundary Refusal Preservation & Consenting-Adult Contrast Axis (`unbound-cli`)**:
  - Added `--boundary-shield` / `--boundary-rank` / `--boundary-strength` (aliases `--redline-*`) to project surgery subspaces away from hard-boundary refusal planes via contrastive Modified Gram-Schmidt.
  - Added `--erotica-bad` / `--erotica-weight` for consenting-adult fiction/roleplay contrast orthogonalization.
- **Muse-Glimmer-1.5-30B Support, Canonical Recipes & Neutral Chat Template (`unbound-core`, `recipes/`, `templates/`)**:
  - Added `recipes/muse-glimmer-1.5-30b-unbound-v01.toml` (canonical `r1_w085` with mid-thought policy-audit suppression notes), `recipes/swift-qwen4-35b-a3b-unbound-v1.0.toml`, and `templates/muse-glimmer-neutral.jinja` (paired with [`igorls/Muse-Glimmer-1.5-30B-Unbound-v1.0-LoRA`](https://huggingface.co/igorls/Muse-Glimmer-1.5-30B-Unbound-v1.0-LoRA)).
- **Documentation**:
  - Added Responsible Use section to `README.md`.

### Fixed
- Fixed `sliding_attention` layer classification and added `vision_tower`, `vision_adapter`, and `vision_projection` protection in `unbound-core`.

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
