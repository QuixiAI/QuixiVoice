# QuixiVoice

Standalone, self-hostable, low-latency conversational voice engine in a **single Rust process** (`quixivoice` / `quixivoice.exe`): streaming VAD and ASR, immediate Gemma 4 E2B conversational planning, revisable `Committed / Buffered / Planned` speech output, neural Ming 3.0 TTS with zero-shot voice cloning, full-duplex 48 kHz WebRTC / WebSocket / LiveKit audio transport, and an embedded Streamable HTTP MCP server.

QuixiVoice owns **real-time audio perception, immediate dialogue, synthesis, interruption, and mid-speech revision**. It is intentionally **not** an autonomous agent framework—external reasoning, memory, and tool use live in any external MCP client (such as Hermes Agent) connected over the built-in MCP control plane.

See [`QuixiVoice_Design_Document_v0.2.md`](QuixiVoice_Design_Document_v0.2.md) for the full system architecture, latency budgets, and staged roadmap.

---

## Architecture

```mermaid
flowchart TB
    USER["Browser / WebRTC Client<br/>(Zero-build ESM Console)"]
    AGENT["External MCP Agent<br/>(Hermes or any MCP client)"]

    subgraph QV["QuixiVoice — Single Rust Process"]
      direction TB
      subgraph MEDIA["Full-Duplex 48 kHz Transport (:17880)"]
        TRANSPORT["Direct WebRTC Opus (str0m + mousiki)<br/>WebSocket AudioWorklet (/ws/audio)<br/>Optional LiveKit SFU Worker"]
      end
      subgraph PIPELINE["Real-Time Audio & Speech Pipeline"]
        VAD["Silero VAD v5<br/>(Pure-Rust safetensors)"]
        ASR["Nemotron 3.5 ASR 0.6B<br/>(Q8_0 GGUF · cache-aware RNNT)"]
        LLM["Gemma 4 E2B IT QAT<br/>(Q4_0 GGUF · KV prefix reuse)"]
        REV["Revision Controller<br/>(Committed / Buffered / Planned<br/>+ 18 ms crossfade)"]
        TTS["Ming 3.0 TTS 0.5B<br/>(Q8_0 GGUF · 44.1 kHz + CAM++)"]
      end
      subgraph CONTROL["Control Plane (:17887/mcp)"]
        MCP["Embedded Streamable HTTP MCP Server<br/>(2025-03-26 · JSON-RPC + SSE + 16 tools)"]
      end

      TRANSPORT --> VAD --> ASR --> LLM --> REV --> TTS --> TRANSPORT
      VAD -. "barge-in yield" .-> TRANSPORT
      MCP <-->|"turns · events · scenario · voice"| LLM
      MCP -->|"context_inject · speech_say"| REV
    end

    USER <-->|"48 kHz full-duplex audio"| TRANSPORT
    AGENT <-->|"Streamable HTTP / SSE"| MCP
```

## Key Features

- **4-Model Local Neural Pipeline** — Silero VAD v5, cache-aware Nemotron 3.5 Streaming ASR (`80 / 160 / 320 ms` chunks), Gemma 4 E2B conversational planner with KV prefix reuse, and Ming 3.0 TTS (Qwen2.5-0.5B AR + 10-step EPSS DiT + Aggregator + SWA=64 AudioVAE + GPU ISTFT).
- **Mid-Speech Revision & Bounded Speculation** — Separates audio into immutable **Committed** playback, **Buffered** synthesis, and **Planned** text. When delayed facts arrive over MCP, uncommitted clauses are revised and spliced with an 18 ms equal-power crossfade. Configurable `SPECULATING → WINDING_DOWN → TIMED_OUT` timeouts (`--soft-timeout-ms`, `--hard-timeout-ms`) keep conversational turns bounded without cancelling external background tasks.
- **Zero-External-Server Audio Transport** — Ships with an embedded zero-build HTML/ESM browser console (`http://127.0.0.1:17880`) supporting:
  - **Direct WebRTC Opus** (`/api/webrtc/offer`) powered by pure-Rust `str0m` + `mousiki` (no LiveKit server required).
  - **Direct WebSocket AudioWorklet** (`/ws/audio`) with a 48 kHz ring buffer.
  - **LiveKit WebRTC SFU** (`--enable-livekit-worker`) with pure-Rust HS256 JWT minting and a dev config in [`infra/livekit.dev.yaml`](infra/livekit.dev.yaml).
- **Embedded Streamable HTTP MCP Server** — Exposes 16 tools and 6 `quixivoice://` resources on `http://127.0.0.1:17887/mcp` (loopback-bound by default, optional `--mcp-bearer-token`), including reactive turn waiting (`turn_wait_next`), mid-utterance hydration (`context_inject`), proactive speech (`speech_say`), persona/pinned-fact routing (`scenario_configure`, `context_pin`), and live VAD/barge-in tuning (`turn_taking_configure`).
- **Built-In Voices & Zero-Shot CAM++ Voice Cloning** — Includes 4 Ming 3.0 English presets (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`), zero-shot voice cloning from any local audio file or HTTP(S) URL, and built-in search/fetch over 6,064 reference voices in `laion/6k-diverse-reference-voices` (`voice_search` / `voice_configure`).
- **Self-Contained Compute Kernels & Zero-Python Setup** — Embeds [`models.toml`](models.toml) and 47 Metal shaders (`kernels/`) directly into the build. End users do not need Python, ONNX Runtime, or the Hugging Face CLI.

---

## Platform Support & Prerequisites

- **Rust:** `1.89+` (Edition 2024; [`rust-toolchain.toml`](rust-toolchain.toml) pins `stable`).
- **macOS (Apple Silicon / Metal):** Full native 4-model GPU inference. Requires Xcode Command Line Tools (`xcrun metal` / `metallib`), which `crates/qv-kernels/build.rs` invokes automatically to compile `quixivoice.metallib`.
- **Linux & Windows:** Compiles and runs the full server, browser console, MCP control plane, and pure-Rust Silero VAD v5 in synthetic stub mode today. Backend seams and build targets for CPU, CUDA (`nvcc`), and ROCm (`hipcc`) live in [`kernels/`](kernels/) and [`crates/qv-kernels/`](crates/qv-kernels/).

---

## Quickstart

```bash
# 1. Start QuixiVoice (auto-downloads & SHA-256 verifies MVP models on first run,
#    serves browser console on http://127.0.0.1:17880 and MCP on http://127.0.0.1:17887/mcp)
cargo run --release --bin quixivoice

# 2. Optional: start with a specific built-in voice or zero-shot reference WAV
cargo run --release --bin quixivoice -- --voice UK_George
cargo run --release --bin quixivoice -- --voice-ref-wav /path/to/reference.wav

# 3. Run the 4-model headless harness (VAD + ASR + Gemma 4 + Ming 3.0 TTS + MCP revision)
cargo run --release -p qv-harness -- --chunk-ms 160 --out-wav build/harness_revised_demo.wav

# 4. Run the §11 Acceptance Benchmark Suite (Markdown report)
cargo run --release -p qv-harness -- --benchmark

# 5. Run the standalone delayed-context MCP test agent against a live session
cargo run --release -p delayed-context-agent -- --delay-ms 650

# 6. Run workspace unit & neural integration tests
cargo test --release --workspace
```

### Common `quixivoice` Server Flags

| Flag | Default | Description |
|---|---|---|
| `--http-bind <ADDR>` | `127.0.0.1:17880` | Browser console & Direct WebRTC/WS bind address (also binds `[::1]` for loopback) |
| `--mcp-bind <ADDR>` | `127.0.0.1:17887` | Embedded Streamable HTTP MCP bind address |
| `--mcp-bearer-token <TOKEN>` | *(none)* | Require `Authorization: Bearer <TOKEN>` on `/mcp` |
| `--voice <ID>` | `US_Emma` | Built-in Ming 3.0 voice (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`) |
| `--voice-ref-wav <PATH>` | *(none)* | Reference WAV for zero-shot CAM++ speaker voice cloning |
| `--soft-timeout-ms <MS>` | `8000` | Soft speculation timeout (`SPECULATING → WINDING_DOWN`) |
| `--hard-timeout-ms <MS>` | `15000` | Hard speech deadline (`WINDING_DOWN → TIMED_OUT`) |
| `--models-dir <PATH>` | *(OS cache)* | Override model cache directory (also via `QUIXIVOICE_MODELS_DIR`) |
| `--verify-models` | `false` | Re-hash cached model files byte-for-byte on startup |
| `--skip-model-check` | `false` | Skip model download/check and start in synthetic stub mode |
| `--enable-livekit-worker` | `false` | Join an external LiveKit SFU room (`--livekit-url`, `--livekit-api-key`, `--livekit-api-secret`) |

### Headless Harness (`qv-harness`) Examples

```bash
# Synthetic stub run (no GPU weights required)
cargo run --release -p qv-harness -- --synthetic

# Test graceful speculation timeout when no MCP agent responds
cargo run --release -p qv-harness -- --no-mcp-response --soft-timeout-ms 4000 --hard-timeout-ms 8000

# Run with a custom input WAV and zero-shot voice clone
cargo run --release -p qv-harness -- --wav input.wav --voice-ref-wav speaker.wav --out-wav build/out.wav
```

---

## Models & OS Cache

[`models.toml`](models.toml) is embedded into `quixivoice` at compile time, pinning exact Hugging Face commits, byte sizes, SHA-256 hashes, and approved licenses. On first launch, QuixiVoice displays a **One-time model download** banner with resumable pure-Rust HTTPS transfers, live progress bars, and SHA-256 verification.

### MVP Model Stack (~5.84 GB total)

| Role | Artifact ID | Size | Quant / Format | License |
|---|---|---|---|---|
| **VAD** | `silero-vad-v5` | 1.2 MB | `f32` safetensors | `MIT` |
| **Streaming ASR** | `nemotron-3.5-asr-streaming-0.6b-q8_0` | 742 MB | `Q8_0` GGUF | `OpenMDW-1.1` |
| **Dialogue Planner** | `gemma-4-e2b-it-qat-q4_0` | 3.35 GB | `Q4_0` GGUF | `Apache-2.0` |
| **Neural TTS + CAM++** | `ming-3.0-tts-0.5b-q8_0` | 1.74 GB | `Q8_0` GGUF | `MIT` |

Optional / staged artifacts (`kokoro-82m`, `parakeet-realtime-eou-120m-v1`, `multitalker-parakeet-streaming-0.6b-v1`) are declared in [`models.toml`](models.toml) and gated by license approval.

### OS-Native Cache Locations

- **macOS:** `~/Library/Caches/quixivoice/models`
- **Linux:** `${XDG_CACHE_HOME:-~/.cache}/quixivoice/models`
- **Windows:** `%LOCALAPPDATA%\QuixiVoice\cache\models`
- **Overrides:** `--models-dir <PATH>` or `QUIXIVOICE_MODELS_DIR`

Persisted MCP session preferences (voice, scenario, pinned facts, turn-taking) are stored in `../state/mcp_session_state.json` next to the cache directory.

### Model Cache CLI (`xtask`)

```bash
cargo xtask models path                 # Print resolved OS cache directory
cargo xtask models list                 # Show all manifest models, licenses, and cache status
cargo xtask models fetch --mvp          # Pre-download all required MVP models
cargo xtask models verify --require-mvp # Deep byte-for-byte SHA-256 verification
```

---

## Embedded MCP Server (`127.0.0.1:17887/mcp`)

QuixiVoice implements MCP Streamable HTTP (`2025-03-26`) directly inside the `quixivoice` process:

- `POST /mcp` — JSON-RPC 2.0 requests (`initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `resources/read`)
- `GET /mcp` — Server-Sent Events (SSE) push stream (`notifications/quixivoice.event`)
- `DELETE /mcp` — Session teardown
- `GET /healthz` — Liveness & active session count

### MCP Tools

| Category | Tool | Purpose |
|---|---|---|
| **Sessions & Turns** | `sessions_list`, `sessions_get` | Enumerate active sessions and inspect turn, floor, scenario, voice, and speech state |
| **Reactive Subscriptions** | `turn_wait_next`, `events_wait` | Cursor-sequenced long-poll for live spoken turns (`turn.awaiting_mcp`, `turn.completed_locally`) and session events without loss |
| **Mid-Speech Hydration** | `context_inject` | Submit verified facts and/or authoritative `response_text` (idempotent on `session_id`, `turn_id`, `revision_id`; supports `silent: true` and `deliver_if_stale: true`) |
| **Speech Control** | `speech_say`, `speech_state`, `speech_interrupt`, `dialogue_steer` | Speak proactively, inspect `Committed / Buffered / Planned` clauses, interrupt/yield the floor, or steer future turns |
| **Persona & Context** | `scenario_configure`, `context_pin` | Configure persona, capabilities, `routing_mode`, and persistent pinned facts answered locally in `< 250 ms` |
| **Voices & Cloning** | `voice_list`, `voice_search`, `voice_configure` | Inspect built-in presets, search 6,064 voices in `laion/6k-diverse-reference-voices` (including 99 VoiceNet/EmoNet dimensions), and switch presets or zero-shot reference audio live |
| **Timing & VAD** | `speculation_configure`, `turn_taking_configure` | Tune soft/hard speculation timeouts, late-result policy, Silero VAD thresholds, turn-end silence, and barge-in mode (`enabled \| strict \| disabled`) |

*(Legacy dot-separated aliases such as `context.inject` and `speech.state` are also transparently accepted in `tools/call`.)*

### MCP Resources

- `quixivoice://sessions/{session_id}/state`
- `quixivoice://sessions/{session_id}/scenario`
- `quixivoice://sessions/{session_id}/transcript`
- `quixivoice://sessions/{session_id}/speech`
- `quixivoice://sessions/{session_id}/events`
- `quixivoice://voices/catalog`

---

## Browser Console & HTTP Routes (`127.0.0.1:17880`)

The browser UI assets in [`web/browser-demo/`](web/browser-demo/) are served directly (and embedded into the binary as a fallback so `quixivoice` runs standalone from any directory):

- `GET /` — Zero-build HTML/ESM voice console (transport selector, mic/mute/barge-in controls, live speculation policy controls, and simulated MCP injection)
- `POST /api/webrtc/offer` — SDP offer/answer exchange for Direct WebRTC Opus (`str0m` + `mousiki`)
- `GET /ws/audio` — Full-duplex WebSocket 48 kHz AudioWorklet bridge
- `POST /api/dev-token` — Mints HS256 JWTs for local LiveKit development (`infra/livekit.dev.yaml`)
- `POST /api/simulate-mcp-inject` — Triggers a delayed `context_inject` from the browser UI for testing
- `GET /api/client-config`, `GET /healthz` — Runtime mode, timeouts, and health inspection

---

## Workspace Layout

- [`models.toml`](models.toml) — Embedded artifact manifest locking Hugging Face commits, sizes, SHA-256 hashes, and licenses.
- [`kernels/`](kernels/) & [`scripts/build`](scripts/build) — Self-contained GPU/CPU kernel tree (47 `.metal` shaders compiled into `quixivoice.metallib` on macOS, plus CPU, CUDA, and ROCm targets).
- [`crates/qv-kernels/`](crates/qv-kernels/) — Zero-copy `MetalGguf` loader + multi-backend compute abstraction.
- [`crates/qv-core/`](crates/qv-core/) — Pure-Rust domain events, engine traits, floor manager, speculation state machine, and `Committed / Buffered / Planned` `RevisionController`.
- [`crates/qv-models/`](crates/qv-models/) — Cross-platform OS cache resolver, resumable pure-Rust HTTPS downloader, `indicatif` progress bar, and SHA-256 receipt verifier.
- [`crates/qv-audio/`](crates/qv-audio/) — Pure-Rust Silero VAD v5 safetensors engine, streaming resampler, pre-roll buffer, 18 ms equal-power crossfader, and playback frontier queue.
- [`crates/qv-runtime/`](crates/qv-runtime/) — Deadline-aware GPU workload scheduler and cancellation handles.
- [`crates/qv-asr/`](crates/qv-asr/) — Cache-aware Nemotron 3.5 ASR Streaming 0.6B `Q8_0` GGUF Metal executor.
- [`crates/qv-llm/`](crates/qv-llm/) — Gemma 4 E2B IT QAT `Q4_0` GGUF conversational planner with KV prefix reuse.
- [`crates/qv-tts/`](crates/qv-tts/) — Ming 3.0 TTS 0.5B `Q8_0` GGUF executor (Qwen2.5 AR + 10-step EPSS DiT + Aggregator + SWA=64 AudioVAE + GPU ISTFT + CAM++ speaker encoder).
- [`crates/qv-mcp/`](crates/qv-mcp/) — Embedded Streamable HTTP MCP server (`2025-03-26`), SSE push, cursor-sequenced event log, and `laion/6k-diverse-reference-voices` catalog integration.
- [`crates/qv-transport/`](crates/qv-transport/) — Direct WebRTC Opus (`str0m` + `mousiki`), LiveKit room worker + HS256 JWT minter, and 48 kHz 20 ms full-duplex audio framing with `< 250 ms` barge-in yield.
- [`crates/qv-harness/`](crates/qv-harness/) — End-to-end 4-model headless harness and §11 Acceptance Benchmark Suite.
- [`crates/qv-server/`](crates/qv-server/) — Single-process `quixivoice` binary serving the browser console, audio transport, and embedded MCP server.
- [`web/browser-demo/`](web/browser-demo/) — Zero-build HTML/ESM conversational voice console.
- [`infra/livekit.dev.yaml`](infra/livekit.dev.yaml) — Local development configuration for optional LiveKit SFU testing.
- [`examples/delayed-context-agent/`](examples/delayed-context-agent/) — Standalone MCP client injecting delayed facts mid-utterance.
- [`xtask/`](xtask/) — Workspace CLI (`cargo xtask models {path,list,fetch,verify}`).

## License

QuixiVoice source code is dual-licensed under `MIT OR Apache-2.0`. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), [`kernels/THIRD_PARTY_NOTICES.md`](kernels/THIRD_PARTY_NOTICES.md), and [`deny.toml`](deny.toml) for third-party kernel notices and model-weight license policies.
