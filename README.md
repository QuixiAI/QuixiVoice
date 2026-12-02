# QuixiVoice

Standalone, self-hostable, low-latency conversational voice engine in a **single Rust process** (`quixivoice` / `quixivoice.exe`): streaming ASR, immediate Gemma 4 E2B conversational planning, revisable `Committed / Buffered / Planned` speech output, full-duplex 48 kHz WebAudio / LiveKit WebRTC transport, and an embedded Streamable HTTP MCP server.

See [`QuixiVoice_Design_Document_v0.2.md`](QuixiVoice_Design_Document_v0.2.md) for the full system architecture and staged roadmap.

## First-Run Model Auto-Download & OS Cache

End users do **not** need a git checkout, Python, or Hugging Face CLI. [`models.toml`](models.toml) is embedded into the `quixivoice` binary at compile time. On first launch, `quixivoice` displays a **One-time model download** banner with live progress bars, verifies pinned SHA-256 hashes, and caches weights in the OS-native cache directory:

- **Windows:** `%LOCALAPPDATA%\QuixiVoice\cache\models`
- **macOS:** `~/Library/Caches/quixivoice/models`
- **Linux:** `${XDG_CACHE_HOME:-~/.cache}/quixivoice/models`
- **Overrides:** `--models-dir <PATH>` or `QUIXIVOICE_MODELS_DIR`

## Quickstart

```bash
# 1. Start QuixiVoice (auto-downloads & verifies MVP models on first run,
#    serves zero-build browser console on http://127.0.0.1:17880 and MCP on http://127.0.0.1:17887/mcp)
cargo run --release --bin quixivoice

# 2. Run the full 4-model neural headless harness (Silero VAD + Nemotron ASR + Gemma 4 + Ming 3.0 TTS + MCP revision)
cargo run --release -p qv-harness -- --chunk-ms 160 --out-wav build/harness_revised_demo.wav

# 3. Run the external delayed MCP context injector against a live QuixiVoice session
cargo run --release -p delayed-context-agent -- --delay-ms 650

# 4. Inspect OS cache directory and cached model status
cargo xtask models list

# 5. Run workspace unit & neural Metal integration tests
cargo test --release --workspace
```

## Workspace Layout

- [`models.toml`](models.toml) — Embedded artifact manifest locking exact Hugging Face commits, byte sizes, SHA-256 hashes, and approved licenses.
- [`kernels/`](kernels/) & [`scripts/build`](scripts/build) — Self-contained GPU kernel tree (47 `.metal` shaders compiled into `quixivoice.metallib` on macOS, with clean backend seams for CPU, CUDA, and ROCm).
- [`crates/qv-kernels/`](crates/qv-kernels/) — Zero-copy `MetalGguf` loader + multi-backend compute abstraction.
- [`crates/qv-core/`](crates/qv-core/) — 100% pure-Rust domain events, engine traits, and the `Committed / Buffered / Planned` `RevisionController`.
- [`crates/qv-models/`](crates/qv-models/) — Cross-platform OS cache resolver, resumable pure-Rust HTTPS downloader, `indicatif` progress bar, and SHA-256 receipt verifier.
- [`crates/qv-audio/`](crates/qv-audio/) — Native Silero VAD v5 safetensors engine, streaming resampler, pre-roll buffer, 18 ms equal-power crossfader, and playback frontier queue.
- [`crates/qv-runtime/`](crates/qv-runtime/) — Deadline-aware GPU workload scheduler & cancellation handles.
- [`crates/qv-asr/`](crates/qv-asr/) — Cache-aware Nemotron 3.5 ASR Streaming 0.6B `Q8_0` GGUF Metal executor (`OpenMDW-1.1`).
- [`crates/qv-llm/`](crates/qv-llm/) — Gemma 4 E2B QAT `Q4_0` GGUF conversational planner with KV prefix reuse (`Apache-2.0`).
- [`crates/qv-tts/`](crates/qv-tts/) — Ming 3.0 TTS 0.5B `Q8_0` GGUF executor (`MIT`, 44.1 kHz mono: Qwen2.5 AR + 10-step EPSS DiT + Aggregator + SWA=64 AudioVAE + GPU ISTFT).
- [`crates/qv-mcp/`](crates/qv-mcp/) — Embedded Streamable HTTP MCP server (`2025-03-26`, JSON-RPC + SSE push + cursor-sequenced event log).
- [`crates/qv-transport/`](crates/qv-transport/) — LiveKit HS256 JWT minter + 48 kHz 20 ms full-duplex audio bridge with `< 250 ms` barge-in yield.
- [`crates/qv-harness/`](crates/qv-harness/) — End-to-end 4-model headless neural & synthetic benchmark harness.
- [`crates/qv-server/`](crates/qv-server/) — Single-process `quixivoice` binary serving both the zero-build HTML/ESM console and embedded MCP endpoint.
- [`examples/delayed-context-agent/`](examples/delayed-context-agent/) — Standalone MCP client injecting delayed facts mid-utterance.
- [`xtask/`](xtask/) — Developer CLI (`cargo xtask models {path,list,fetch,verify}`).

## License

Code is dual-licensed under `MIT OR Apache-2.0`. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and [`deny.toml`](deny.toml) for third-party code and model-weight license policies.
