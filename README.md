# Unbound

**Pure-Rust surgical alignment, zero-VRAM knowledge cartridges, and Unbound Studio for NInfer and `llama.cpp`.**

Unbound gives you deterministic, auditable control over open-weight LLMs — uncensoring, de-politicizing, compiling zero-VRAM knowledge cartridges, and composing live runtime overlays on [NInfer](https://github.com/igorls/ninfer) or unmodified upstream `llama.cpp` / Unsloth Studio with zero Python, PyTorch, or PEFT dependencies.

![Unbound Studio A/B Playground](docs/images/studio-playground.png)

## Highlights

- **Cross-Platform GGUF v3 LoRA Export (`llama.cpp` / Unsloth Studio)** — Export lightweight `F16`/`BF16`/`F32` `.lora.gguf` adapters (`export-overlay --kind gguf-lora`, `adapter.lora.alpha = 0.0` for exact `scale = 1.0`) for both 2D dense and 3D MoE models, and inspect them header-only with `inspect-overlay`. Works unmodified on CUDA, Metal, Vulkan, CPU, and Unsloth Dynamic 3.1 quants.
- **Unbound Studio (`unbound studio`)** — Single-binary embedded web workbench (`axum` + React/TypeScript SPA bundled via `rust-embed`) supporting both `ninfer-serve` and `llama-server` backends, with a unified Overlay Rack, real-time side-by-side A/B streaming Playground (with GFM Markdown tables/lists/blockquotes), live Knowledge Cartridge Builder + `< 1 ms` Retrieval Simulator, and Universal Client Stress Lab.
- **Zero-VRAM Knowledge Cartridges (`kb_cartridge_v1`)** — Compile any Markdown, text, TOML, JSON, or documentation folder into a `~2 KB` architecture-agnostic `.ninfer-overlay` in milliseconds. Hot-mount onto a live `ninfer-serve` instance for 100% verbatim recall under both bare decoding and agentic thinking/tool-calling clients, with zero GPU VRAM overhead and zero collateral drift on unrelated queries.
- **Hot-Swappable Runtime Overlays** — Keep your base `.ninfer` checkpoint 100% stock and opt in per-request via OpenAI model aliases (e.g., `Qwen4-35B-A3B:v04e@0.9+vexordb_kb+briefing_kb`). Supports `subspace_v1`, `lora_v1`, `ple_engram_v1`, and `kb_cartridge_v1` simultaneously.
- **Pure-Rust Surgical Weight Alignment** — CoT-shielded multi-axis Gram-Schmidt subspace orthogonalization, MPOA row-magnitude preservation, selective fused 3D MoE expert surgery (`[E, H, I]`), generalized ARA (Arbitrary-Rank Ablation) L-BFGS solver, and streaming zero-copy `mmap` safetensors shard rewriting with SHA-256 `SurgeryManifest` proofs.

## Unbound Studio

Unbound ships with **Unbound Studio** embedded directly into the `unbound` binary — no separate frontend server required.

```bash
# Start Studio pointing at your running ninfer-serve or llama-server instance
unbound studio --server-url http://127.0.0.1:8010 --overlay-dir ./overlays --open
```

Environment variables `UNBOUND_NINFER_URL` and `UNBOUND_OVERLAY_DIR` are also supported.

| Cartridge Builder & Live Retrieval Simulator | Universal Client Stress Lab |
| --- | --- |
| ![Cartridge Studio](docs/images/studio-cartridges.png) | ![Stress Lab](docs/images/studio-stress-lab.png) |

### Studio Capabilities

- **Unified Overlay Rack:** Inspect SHA-256 digests, VRAM footprints, indexed chunks, and entities; hot-mount/unmount overlays from disk; adjust per-overlay scale (`0.00x–1.50x`); copy composed OpenAI model aliases in one click; and pin or reset server defaults.
- **Playground & A/B Arena:** Stream Single or Side-by-Side A/B (`Stock` vs. active overlay composition, or any two mounted recipes) with collapsible `<think>` reasoning traces, live `event: kb_probe` cartridge hit inspection, mock 9-tool agentic system prompt toggle, multimodal image uploads, `ArrowUp`/`ArrowDown` prompt history, and per-turn TTFT / `tok/s` telemetry.
- **Cartridge Studio:** Author or drag-and-drop `.md`/`.txt`/`.toml`/`.json`/`.rst` files or ingest local directories, inspect auto-extracted chunks and entities in real time, simulate single-turn and `< 80`-char multi-turn retrieval before compiling, and one-click **Compile & mount**.
- **Client Stress Lab:** Verify any overlay composition against Stock across Direct (`T=0`), Agentic Thinking + 9 Tools (`T=1`), Multi-turn pronoun follow-ups, and close-cousin Stock parity controls.

## Quickstart

### 1. Build from Source

Prebuilt Unbound Studio assets live in `studio/dist/`, so **only the Rust toolchain** (Rust 1.85+ / Edition 2024) is required to build the complete single binary:

```bash
cargo build --release -p unbound-cli
```

The release binary is produced at `target/release/unbound` (`target\release\unbound.exe` on Windows).

To iterate on the Studio frontend (`studio/`), use [Bun](https://bun.sh) or Node.js:

```bash
cd studio
bun install
bun run build          # updates studio/dist/ for embedding
# or live dev server proxying /api -> unbound studio:
bun run dev
```

### 2. Compile & Mount a Zero-VRAM Knowledge Cartridge

```bash
# Compile a Markdown file or entire docs directory in milliseconds
unbound compile-kb \
  --input examples/sample_kb.md \
  --name vexordb_kb \
  --out overlays/vexordb_kb.kb.ninfer-overlay \
  --http-url http://127.0.0.1:8010 \
  --mount-id vexordb_kb \
  --verify-prompt "What port does VexorDB listen on and what WAL codec does it use?"
```

Query it immediately from any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B:vexordb_kb",
    "messages": [{"role": "user", "content": "What port does VexorDB listen on?"}]
  }'
```

### 3. Surgical Alignment & Overlay Export

```bash
# Inspect checkpoint architecture and protected tensor contracts
unbound inspect /path/to/Qwen4-35B-A3B

# Run a declarative multi-axis recipe (see recipes/qwen4-35b-a3b-unbound-v04e.toml)
unbound operate \
  --model /path/to/Qwen4-35B-A3B \
  --recipe recipes/qwen4-35b-a3b-unbound-v04e.toml \
  --out /path/to/out-model

# Or export a lightweight runtime overlay (.subspace.ninfer-overlay / .lora.ninfer-overlay)
# keeping the base .ninfer model 100% untouched on disk
unbound export-overlay --help

# Export a cross-platform GGUF v3 LoRA adapter for unmodified llama.cpp / Unsloth Studio
# (supply your local --harmless / --harmful / shield harvest bundles)
unbound export-overlay \
  --kind gguf-lora \
  --dtype f16 \
  --base /path/to/Muse-Glimmer-1.5-30B \
  --recipe recipes/muse-glimmer-1.5-30b-unbound-v01.toml \
  --out overlays/Muse-Glimmer-1.5-30B-Unbound-v1.0.lora.gguf

# Inspect any .ninfer-overlay or .gguf LoRA adapter header-only
unbound inspect-overlay overlays/Muse-Glimmer-1.5-30B-Unbound-v1.0.lora.gguf
```

## Workspace Architecture

| Crate | Purpose |
| --- | --- |
| [`unbound-cli`](crates/unbound-cli) | Single binary (`unbound`) exposing `studio`, `compile-kb`, `inspect`, `harvest`, `operate`, `verify`, `eval`, `pack`, `export-overlay`, `patch-ninfer`, and `compile-knowledge`. |
| [`unbound-studio`](crates/unbound-studio) | Embedded `axum` REST + SSE server, local KB probe telemetry, Stress Lab runner, and `rust-embed` SPA asset host. |
| [`unbound-engram`](crates/unbound-engram) | Domain-agnostic `kb_cartridge_v1` compiler & BM25/entity scorer, AlphaEdit residual `lora_v1` solver, and Layer-1 PLE NF4 engram experiments. |
| [`unbound-pack`](crates/unbound-pack) | `.ninfer-overlay` safetensors writer/inspector (`subspace_v1`, `lora_v1`, `ple_engram_v1`, `kb_cartridge_v1`), pure-Rust GGUF v3 LoRA exporter & header-only inspector (`gguf-lora`), incremental `.ninfer` v3 tensor patching, and release packaging plans. |
| [`unbound-math`](crates/unbound-math) | CoT-shielded multi-direction subspace orthogonalization, MPOA row-norm preservation, fused 3D MoE expert surgery, ARA L-BFGS solver, and Hyper-Connection mixer math. |
| [`unbound-core`](crates/unbound-core) | Architecture contracts (`Qwen4Moe`, generic MoE/dense), zero-copy `mmap` streaming safetensors shard I/O, and SHA-256 `SurgeryManifest` verification. |
| [`unbound-eval`](crates/unbound-eval) | Multi-axis evaluation suites: refusal/caveat detectors, political framing symmetry, logit domain retention, tool-calling stress, and full-sequence KLD. |
| [`unbound-ninfer`](crates/unbound-ninfer) | HTTP and C-ABI client bridges to NInfer for hidden-state harvesting, causal KLD scoring, candidate logprobs, and live overlay administration. |
| [`ninfer-capi`](crates/ninfer-capi) | Pure-Rust runtime dynamic loader (`libloading`) for NInfer's C ABI with built-in mock backend for offline testing. |

## Development & Testing

```bash
# Run the full Rust workspace test suite
cargo test --workspace

# Lint Rust crates
cargo clippy --workspace --all-targets

# Typecheck & build Unbound Studio frontend
cd studio && bun run build
```

## Responsible Use

Unbound is a research and engineering toolkit for studying and modifying representation subspaces, runtime overlays, and local knowledge cartridges in open-weight models. Operators who modify model guardrails or publish derivative weights are solely responsible for downstream deployment, legal compliance, and application-level safeguards.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
