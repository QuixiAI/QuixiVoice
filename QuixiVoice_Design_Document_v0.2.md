# QuixiVoice — System Design Document

**Status:** Draft v0.2  
**Date:** 2026-11-14  
**Scope:** One-week MVP and the architectural foundations needed to extend it  
**Proposed project license:** MIT OR Apache-2.0 (subject to a complete third-party license audit)

## 1. Executive summary

**QuixiVoice** is a standalone, self-hostable, low-latency conversational voice engine. It receives live audio, understands speech incrementally, starts an appropriate spoken response immediately, and revises the *unspoken portion* of that response when an external agent supplies new information.

QuixiVoice is **not** an autonomous agent framework. It does not own web search, long-term memory, tools, or independent reasoning tasks. Those belong to an optional external agent—Hermes Agent for the initial demonstration—which connects through QuixiVoice's built-in **Model Context Protocol (MCP)** interface.

The initial implementation is **one Rust process** containing the inference runtime, voice/conversation controllers, WebRTC integration, and MCP server. Its primary speech recognizer is NVIDIA Nemotron 3.5 ASR Streaming 0.6B using the explicitly pinned **Q8_0 GGUF checkpoint**. Long-running inference runs on dedicated workers; networking and control are asynchronous tasks. No separate MCP gateway process is required.

The first demonstration is **one browser user over WebRTC**, without an avatar or multiple speakers. The distinguishing experience is an answer that begins before a slow lookup finishes and smoothly incorporates the answer while speech is in progress.

### Key design decisions

1. **One process:** QuixiVoice embeds its MCP server and coordinates its own inference workloads.
2. **Separate media and control planes:** WebRTC carries continuous audio; MCP carries agent observations and commands, not PCM media.
3. **Fast conversational model:** Google `google/gemma-4-E2B-it-qat-q4_0-gguf` drives immediate conversational speech planning.
4. **Custom inference runtime:** Rust + Burn + Metal, reusing compatible kernels and implementation ideas from llama.cpp where useful.
5. **External reasoning:** Hermes Agent is optional and remains outside QuixiVoice. No Dory or autonomous agent loop is built into QuixiVoice.
6. **Revisable output:** Previously emitted audio is immutable; future speech can change at controlled boundaries.
7. **Permissive licensing:** MIT/Apache-2.0 code and model licenses are preferred; **OpenMDW 1.1 is explicitly accepted** for model weights. Pin and review exact checkpoints and transitive dependencies before distribution.
8. **Pinned streaming ASR:** Use `nvidia/nemotron-3.5-asr-streaming-0.6b` with the `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` artifact for the MVP. Moonshine is no longer the selected ASR.
9. **Deferred conversational speech models:** Parakeet Realtime EOU and Multitalker Parakeet are planned future integrations, not dependencies of the first-week demo.

## 2. Goals and non-goals

### MVP goals

- Connect a single browser participant by WebRTC and exchange low-latency, full-duplex audio.
- Run VAD and **Nemotron 3.5 ASR Streaming 0.6B Q8_0 GGUF** while continuously accepting microphone audio.
- Preserve per-session ASR streaming caches and publish versioned partial/stable/final transcription events; benchmark 80/160/320 ms audio chunks (start at 160 ms).
- Use Gemma 4 E2B to begin a contextually appropriate response **without waiting for an external agent**.
- Stream speech synthesis to the user as text becomes available.
- Run an MCP server **inside the QuixiVoice process**, allowing an external agent to subscribe to conversation state and inject facts or dialogue intent.
- Revise pending speech when asynchronous facts arrive; preserve already played speech and avoid unnecessary restarts.
- Detect barge-in and promptly yield or cancel stale output.
- Continue functioning when the MCP client disconnects or no agent is attached.
- Instrument end-to-end latency, audio buffering, model execution, and speech revisions.

### Explicitly out of scope for week one

- A persistent autonomous reasoning loop or agent swarm inside QuixiVoice.
- Multi-speaker diarization, name association, spatial audio, robotic I/O, telephony, or smart-speaker adapters.
- Parakeet Realtime EOU, learned semantic end-of-utterance detection, and Multitalker Parakeet. These are **staged post-MVP** additions (Section 13).
- An animated video avatar; WebRTC is **audio-first** for this demonstration.
- Long-term memory, vector databases, built-in web search, or tool orchestration.
- Training or fine-tuning models.
- Arbitrary phoneme-level or mid-word changes to already-generating speech.
- Guaranteed identical prosody across cancellation and restart of every TTS backend.

## 3. High-level architecture

```mermaid
flowchart TB
    USER["Browser user"]
    LIVEKIT["LiveKit / WebRTC media transport"]
    AGENT["Optional external agent<br/>Hermes or any MCP client"]

    subgraph QV["QuixiVoice — SINGLE RUST PROCESS"]
      direction TB
      subgraph CTRL["Async control tasks"]
        MCP["Embedded MCP server<br/>tools · resources · updates"]
        SESSION["Session manager / event bus"]
        DIALOGUE["Dialogue controller<br/>Gemma 4 E2B"]
        REVISE["Revision controller<br/>spoken / buffered / planned"]
      end
      subgraph REALTIME["Audio pipeline"]
        VAD["VAD and barge-in"]
        ASR["Nemotron 3.5 ASR 0.6B<br/>Q8_0 GGUF · cache-aware RNNT"]
        TTS["Streaming TTS"]
        PLAY["Audio queue / playback frontier"]
      end
      subgraph ENGINE["Shared inference runtime"]
        SCHED["Deadline-aware scheduler"]
        GPU["Burn + Metal + selected kernels"]
        SCHED --> GPU
      end
      VAD --> ASR
      ASR --> DIALOGUE
      DIALOGUE --> REVISE
      REVISE --> TTS --> PLAY
      VAD -. "yield / cancel" .-> PLAY
      PLAY -. "committed progress" .-> REVISE
      ASR --> SESSION
      PLAY --> SESSION
      MCP <--> SESSION
      MCP -->|"context / intent"| REVISE
      ASR -. "inference jobs" .-> SCHED
      DIALOGUE -. "inference jobs" .-> SCHED
      TTS -. "inference jobs" .-> SCHED
    end

    USER <--> LIVEKIT
    LIVEKIT --> VAD
    PLAY --> LIVEKIT
    AGENT <-->|"MCP (control plane)"| MCP
```

**Deployment clarification:** “One process” applies to the QuixiVoice application. A LiveKit server (self-hosted or managed) is separate transport infrastructure and is not part of the QuixiVoice inference process.

### Ownership boundaries

| Boundary | Owns | Does not own |
|---|---|---|
| QuixiVoice | Audio perception, immediate dialogue, voice synthesis, interruption, revision, session state, MCP endpoint | Tool calls, web lookups, long-term agent memory, autonomous goals |
| External agent | Reasoning, memory retrieval, tools, policy and high-level intentions | TTS chunks, playback timing, low-level turn interruption |
| LiveKit/WebRTC | Audio transport, connection and media delivery | Conversation semantics and speech plans |

## 4. Model and software choices

| Function | Initial choice | Notes |
|---|---|---|
| Fast dialogue | `google/gemma-4-E2B-it-qat-q4_0-gguf` | User-selected GGUF; use for immediate response and continuation planning. Verify tokenizer/chat-template behavior against its published model card. |
| **ASR (pinned)** | [NVIDIA Nemotron 3.5 ASR Streaming 0.6B, **Q8_0 GGUF**](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf) | **OpenMDW 1.1 accepted.** Cache-aware FastConformer–RNNT, multilingual with incremental output; benchmark 80/160/320 ms chunks, starting at 160 ms. |
| **VAD (pinned)** | [Silero VAD v5, **safetensors**](https://huggingface.co/idle-intelligence/silero-vad-v5-safetensors) | **MIT license.** BN-fused `f32` safetensors (`1.24 MB`, 16 kHz, 512-sample/32 ms window + 64-sample context); runs natively in Rust/Burn with zero ONNX Runtime dependency. |
| **TTS (pinned)** | [Ming 3.0 TTS 0.5B, **Q8_0 GGUF**](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/blob/main/ming-3.0-tts-0.5b-q8_0.gguf) | **MIT license.** Single-file GGUF (`Qwen2.5-0.5B` + DiT + AudioVAE + CAM++, 44.1 kHz mono) executed on Metal via `audio.cpp` (`Apache-2.0`). |
| TTS (fallback) | Kokoro-82M | Smaller clause-by-clause fallback supported via the same `audio.cpp` C FFI (`kokoro_tts`). |
| Inference | Custom Rust/Burn/Metal | Multiple model executors coordinated by a central scheduler; selected llama.cpp kernel reuse where compatible. |
| WebRTC | LiveKit | Transport and browser-side media. |
| MCP | Rust MCP SDK (`rmcp`) | Embedded Streamable HTTP server; stdio may be added later. |
| External agent | Hermes Agent (optional) | Used only in the demonstration; QuixiVoice remains agent-agnostic. |

**License gate:** Project code remains MIT/Apache-2.0-oriented. **OpenMDW 1.1 is an explicitly approved permissive model license** for the chosen Nemotron 3.5 checkpoint, but it must be identified under its *actual* license, not relabeled as Apache 2.0. Code licenses do not automatically cover checkpoints, tokenizers, voice assets, bundled datasets, or codecs. The later Parakeet EOU and Multitalker Parakeet checkpoints currently declare the **NVIDIA Open Model License**, which is **not the same as OpenMDW** and requires a separate license decision before they are bundled or distributed.

### 4.1 Exact MVP ASR artifact (locked)

- **Repository:** [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
- **File:** [`nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf)
- **Quantization:** Q8_0 (not Q4 or unquantized NeMo weights)
- **Published file size:** approximately 742 MB
- **Published SHA-256:** `3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1`
- **Model-weight license:** OpenMDW 1.1, explicitly accepted for QuixiVoice
- **Runtime reference:** [NVIDIA/NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (Apache-2.0 code), which has GGUF support and a native SDK suitable for in-process Rust FFI initially; custom Rust/Burn/Metal execution can progressively replace this adapter.

Download and integrity check:

```bash
hf download nvidia/nemotron-3.5-asr-streaming-0.6b \
  nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
  --local-dir models
shasum -a 256 models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
```

The checksum must match the pinned value above. For reproducible deployments, also record the resolved Hugging Face repository commit in the model manifest; do not silently follow an updated `main` artifact. The model uses **streaming encoder/decoder caches**; these are per-session inference state, not just a repeatedly retranscribed rolling audio window. It can perform automatic language detection when supported by the runtime. In the MVP, start with explicit `en-US` to remove language-ID overhead during baseline latency measurements; test `auto` separately.

**Chunk configuration:** The model card documents `[56,0]` (80 ms), `[56,1]` (160 ms), and `[56,3]` (320 ms) attention-context settings. These are audio chunk/lookahead configurations, **not end-to-end response times**. Start with 160 ms, record word-error rate and partial-text revisions, then choose based on measured first-useful-transcript latency and interaction with simultaneous TTS/Gemma execution.

### 4.2 Exact MVP TTS artifact (locked)

- **Repository:** [`audio-cpp/Ming-3.0-TTS-0.5B-GGUF`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF) (upstream base: [`inclusionAI/Ming-3.0-tts-0.5B`](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B))
- **Pinned repository commit:** `2eb8d37c7f10672e69c8aa33091baa04c461b66c`
- **File:** [`ming-3.0-tts-0.5b-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/blob/main/ming-3.0-tts-0.5b-q8_0.gguf)
- **Quantization:** Q8_0 (BF16 stop head and F32 CAMPPlus speaker encoder retained in single GGUF)
- **Published file size:** 1,742,280,896 bytes (~1,662 MiB)
- **Published SHA-256:** `fcf2aa25e8e9cf2065a936e506581735c64d6255fb7869f09fbb61a2dde09aa1`
- **Model-weight license:** MIT
- **Runtime reference:** [`0xShug0/audio.cpp`](https://github.com/0xShug0/audio.cpp) (Apache-2.0 code, family `ming3_tts`, native Apple Silicon Metal backend + C ABI via `qv-audiocpp-sys`). Outputs 44.1 kHz mono PCM, resampled in `qv-audio` to 48 kHz for WebRTC. Pin a session-consistent reference voice (`--voice-ref`) so revised clauses retain identical speaker timbre.

### 4.3 Later models (not loaded in MVP)

| Future component | Checkpoint | Function | Model-weight license |
|---|---|---|---|
| Semantic utterance endpointing | [`nvidia/parakeet_realtime_eou_120m-v1`](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) | Emits an `<EOU>` token to indicate likely completion; English-only | NVIDIA Open Model License — requires separate approval |
| Overlap-aware ASR | [`nvidia/multitalker-parakeet-streaming-0.6b-v1`](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) | Uses external speaker-diarization activity and per-speaker inference to recover simultaneous speech | NVIDIA Open Model License — requires separate approval |

These models add different capabilities. **EOU is an endpointing signal, not a replacement for the floor manager; Multitalker is overlapping-speech ASR, not by itself a persistent speaker identity/name system.**

## 5. Internal components

### 5.1 Session manager and event bus

A session contains a `session_id`, active media connection(s), transcript state, dialogue context, revision counters, playback state, and optional MCP subscribers. The event bus uses **bounded** queues and sequence IDs. Raw high-frequency media does not flow through MCP.

The MVP supports one active session; the data model must not hard-code singleton assumptions so future sessions can be added without redesigning the protocol.

### 5.2 Streaming perception

VAD operates continuously and can trigger an immediate barge-in response without waiting for recognized words. The ASR executor runs **the pinned Nemotron 3.5 Q8_0 GGUF**, retaining its encoder/decoder streaming cache for each session. It emits tentative partials, confidence/stability metadata where available, and committed finals. The dialogue controller may prepare a response from stable partials, but must not treat revisable hypotheses as confirmed statements.

**MVP policy:** distinguish `speech_detected`, `utterance_partial`, `utterance_stable`, `utterance_final`, and `barge_in_detected`. An onset of noise or a single tentative word should not always cancel the voice. Until the dedicated EOU stage, use a conservative **VAD + pause duration + transcript/stability heuristic** for turn completion; document its failures on thoughtful pauses and short backchannels. Preserve a small audio pre-roll so gating does not clip initial phonemes.

**Future-proof output contract:** transcriptions include `session_id`, `utterance_id`, `revision`, capture timestamps, stability/finality, `speaker_id` (nullable in the MVP), and recognized text. Reserve a separate `end_of_utterance` event and optional `overlap` / `speaker_activity` fields now without activating extra models. The downstream dialogue and MCP layers must never depend on one particular ASR model's output format.

### 5.3 Fast dialogue controller (conversational time-filling & bridging)

Gemma 4 E2B is a **conversational reflex and time-filling model, not an autonomous reasoning agent**. Its primary purpose in QuixiVoice is **to fill conversational time naturally while the external MCP client (e.g., Hermes) produces the real dialogue**, and then **bridge seamlessly** into that authoritative response when it arrives:

1. **Immediate sub-500 ms entry (`0 s`):** Begin speaking an appropriate, low-latency opening clause immediately after user turn completion without waiting for the MCP client.
2. **Sustained conversational improvisation (`0 .. soft_timeout_ms`):** Rather than uttering a single canned phrase (`"Let me check"`) and falling into an awkward multi-second silence, Gemma actively sustains relevant, thoughtful, non-committal conversational dialogue whenever queued unspoken audio runs low—acknowledging context, framing what is being checked, or reflecting briefly on the topic **without fabricating tool outputs or facts**.
3. **Seamless hydration bridge:** When the MCP client injects either structured `facts` or authoritative `response_text`, QuixiVoice discards unspoken speculative filler (`Buffered` + `Planned`) and uses Gemma (conditioned on the exact `Committed` spoken prefix) to transition smoothly into the MCP client's real dialogue without restarting sentences or repeating words.

### 5.4 Speech-plan revision controller & bounded speculation timeouts

> **Core design principle:** *QuixiVoice may sustain speculative dialogue while waiting for an authoritative response, but it must have a bounded conversational waiting period. When that period expires, it gracefully concludes the speculative turn without inventing an answer or blocking future conversation.*

The revision controller maintains three speech horizon zones alongside a per-turn **speculation timeout state machine**:

1. **Committed:** audio already released to the transport/playback frontier; not retractable.
2. **Buffered:** synthesized audio not yet released; replaceable if cancellation is supported at that boundary.
3. **Planned:** text/intent not yet synthesized; freely revisable.

#### Speech deadline vs. external agent task deadline

QuixiVoice strictly separates two deadlines so ending a spoken turn **never** terminates a valuable long-running background task on the external agent:

| Concept | Default | Meaning |
|---|---|---|
| **Soft speech timeout (`soft_timeout_ms`)** | `8_000 ms` (`8 s`) | Stop extending speculative improvisation (`SPECULATING -> WINDING_DOWN`); wrap up the current thought cleanly and hold a final window for the external MCP result. |
| **Hard speech timeout (`hard_timeout_ms`)** | `15_000 ms` (`15 s`) | Abandon waiting on this spoken turn (`WINDING_DOWN -> TIMED_OUT`); speak a natural graceful fallback (*"I don't have enough information to give you a reliable answer just yet. We can come back to that, or move on to something else."*) and close the turn (`COMPLETE`). |
| **Agent task deadline (`agent_task_timeout_ms`)** | `None` (independent) | The external MCP agent may continue working independently. For the MVP (`LateResultPolicy::MarkStale`), a `context.inject` arriving after `hard_timeout_ms` is recorded as stale (`context.stale`) rather than spliced into a closed turn; `LateResultPolicy::DeferForFutureTurn` reserves a post-MVP hook so Hermes can surface deferred answers later. |

- **Clock origin:** Both `soft_timeout_ms` and `hard_timeout_ms` are measured strictly from **`dispatched_at_ms`** (the instant QuixiVoice dispatches the user request / `speech.final` event), **never** from when TTS audio first starts playing.
- **Scoping:** Timeouts are configurable **per conversation (session)** and overridable **per request / turn** via CLI flags, browser UI controls, or the MCP `speculation.configure` tool—never globally hardcoded.

```mermaid
stateDiagram-v2
    [*] --> SPECULATING: Request dispatched (t = 0s)
    SPECULATING --> HYDRATED: MCP context.inject arrives (0..8s)
    SPECULATING --> WINDING_DOWN: Soft timeout reached (default 8s)
    WINDING_DOWN --> HYDRATED: MCP context.inject arrives (8..15s)
    WINDING_DOWN --> TIMED_OUT: Hard timeout reached (default 15s)
    HYDRATED --> COMPLETE: Authoritative response spoken
    TIMED_OUT --> COMPLETE: Graceful fallback spoken
    SPECULATING --> INTERRUPTED: User barge-in / cancel
    WINDING_DOWN --> INTERRUPTED: User barge-in / cancel
    HYDRATED --> INTERRUPTED: User barge-in / cancel
    COMPLETE --> [*]
    INTERRUPTED --> [*]
```

When a live context update arrives before `hard_timeout_ms` (`SPECULATING` or `WINDING_DOWN -> HYDRATED`), the controller:

1. Validates session, turn, revision, freshness, and speech deadline (`elapsed < hard_timeout_ms`).
2. Captures what has actually been committed to playback (not merely generated).
3. Determines the next safe phrase or clause transition.
4. Discards obsolete speculative planned text and cancellable buffered audio.
5. Requests a bridged continuation from Gemma using **committed dialogue plus the MCP client's `response_text` and/or `facts`**.
6. Feeds the revised text into TTS and resumes output at the safe boundary.

For week one, “seamless” means **no sentence restart, no duplicate words, no long silent gap, and a natural clause transition**. Rewriting an already synthesized phoneme is not part of the claim.

**Transport caveat:** QuixiVoice can reliably know which audio it has submitted to the transport, but not necessarily the exact millisecond a remote listener heard it. Track the local emission frontier; add receiver playback acknowledgements later if supported.

### 5.5 Audio scheduler

Maintain a short output buffer sufficient to avoid underruns but small enough that revisions remain timely. The scheduler owns cancellation, output sequence numbers, audio-to-text alignment where available, and coordination with interruption detection.

Prefer small TTS units at punctuation or prosodically reasonable boundaries. If the chosen TTS engine cannot replace queued text mid-session, create a continuation at the next boundary and preserve voice/acoustic context where supported.

### 5.6 Shared inference runtime

Keep model-specific execution behind independent executors. Models may require different computational graphs and streaming states; do not force ASR, Gemma, and TTS through one “token decoder” interface.

The Rust runtime manages memory residency, dispatch, cancellation boundaries, and telemetry. Metal execution is scheduled in bounded workloads; a GPU kernel already submitted may not be immediately preemptible.

**Scheduling objectives:**

1. Keep capture, playback, and VAD responsive.
2. Prioritize TTS work with imminent playback deadlines.
3. Provide frequent **cache-aware Nemotron ASR** progress, preserving per-session streaming state and chunk deadlines.
4. Favor low time-to-first-token for Gemma.
5. Avoid speculative generation that causes a large backlog of unusable audio.

Run blocking model execution outside Tokio's general async worker pool. Use channels or small state handles; never hold shared locks across inference calls.

## 6. Built-in MCP interface

The MCP server is **always hosted by the QuixiVoice process** and shares authoritative session state with the conversation controller. A standalone gateway is unnecessary for this MVP.

Use **Streamable HTTP** for Hermes and other remote/local MCP clients. Bind to loopback by default, with explicit authentication and authorization before exposing it on a network.

### Proposed MCP tools

| Tool | Behavior |
|---|---|
| `sessions.list` | Enumerate sessions visible to the authenticated client. |
| `sessions.get` | Read active state, speculation state/deadlines, and capabilities. |
| `context.inject` | Submit structured `facts` and/or authoritative `response_text` for a current session/turn. |
| `speculation.configure` | Configure soft/hard speculation timeouts, independent `agent_task_timeout_ms`, `late_result_policy`, and `fallback_conclusion` per conversation (`session_id`) or per turn (`turn_id`). |
| `dialogue.steer` | Submit a high-level future-speaking goal or guidance. |
| `speech.state` | Read committed, buffered, and planned output state at safe granularity. |
| `speech.interrupt` | Request cancellation or yielding; subject to authorization. |

For the MVP, implement `sessions.get`, `context.inject`, `speculation.configure`, `dialogue.steer`, and `speech.state` first. The remaining tools are straightforward additions.

### Proposed MCP resources/events

- `quixivoice://sessions/{session_id}/state`
- `quixivoice://sessions/{session_id}/transcript`
- `quixivoice://sessions/{session_id}/speech`
- `quixivoice://sessions/{session_id}/events`

Useful events include `speech.partial`, `speech.final`, `assistant.started`, `assistant.committed`, `assistant.interrupted`, `speculation.winding_down`, `speculation.hydrated`, `speculation.timed_out`, `context.accepted`, `context.applied`, `context.stale`, and `session.ended`.

Resource subscriptions and notification delivery depend on the client capabilities and supported MCP specification version. Provide a **cursor-based event read** fallback so the integration never depends on an unimplemented push feature.

### Example context injection

```json
{
  "session_id": "session_001",
  "turn_id": "turn_042",
  "revision_id": 3,
  "facts": [
    {"text": "The package arrives tomorrow", "source": "order_lookup"}
  ],
  "guidance": "Incorporate the verified delivery date naturally.",
  "expires_at": null
}
```

An MCP tool response confirms that an update was **accepted, rejected, or superseded**, not that it has already been spoken. Emit a later `context.applied` event when the plan consumes the update. All commands are idempotent on an appropriate `(session_id, turn_id, revision_id)` key.

### Security and isolation

- Default MCP listener: `127.0.0.1` only.
- Authorize commands per session and per capability; do not equate every MCP client with the session owner.
- Bound context payload sizes, event backlogs, and client request rates.
- Treat injected facts as **untrusted input**, preserving their source and confidence.
- Avoid exposing raw audio or transcripts to unrelated agents.

## 7. Runtime behavior

### Normal flow

1. Browser joins LiveKit audio session.
2. QuixiVoice receives audio; Silero VAD and **Nemotron 3.5 ASR Q8_0** begin streaming with a session-local cache.
3. A stable user utterance reaches Gemma and is independently made available to MCP subscribers.
4. Gemma generates a safe immediate response; TTS starts sending audio chunks.
5. An optional agent performs tools and calls `context.inject`.
6. The revision controller swaps the unspoken response plan at a natural boundary.
7. Gemma and TTS continue; the spoken history remains coherent.

### Barge-in flow

1. VAD detects new user speech while QuixiVoice is speaking.
2. A short validation policy distinguishes a real interruption from noise/backchannel.
3. The audio scheduler promptly yields or cancels output.
4. ASR captures the new utterance; planned speech is invalidated or suspended.
5. Gemma resumes conversational handling for the new turn.

### External agent slow response, timeout, or failure

- **Sustained speculation (`0 .. soft_timeout_ms`, default `0–8 s`):** While the MCP client works, Gemma 4 E2B keeps the conversational floor warm by generating natural low-water-mark continuation clauses whenever unspoken queued audio runs low, never inventing facts.
- **Wind-down window (`soft_timeout_ms .. hard_timeout_ms`, default `8–15 s`):** At `soft_timeout_ms`, QuixiVoice enters `WINDING_DOWN`, stops extending speculative filler, wraps up its current thought cleanly, and leaves a final window for `context.inject` to hydrate the turn.
- **Graceful speech deadline (`>= hard_timeout_ms`, default `15 s`):** If no authoritative response arrives by `hard_timeout_ms` (measured from `dispatched_at_ms`), QuixiVoice enters `TIMED_OUT`, speaks the configured graceful conclusion (*"I don't have enough information to give you a reliable answer just yet. We can come back to that, or move on to something else."*), and closes the spoken turn (`COMPLETE`) **without terminating the external agent's background task**. Any later `context.inject` for that turn is recorded as `StaleAfterTimeout` (`context.stale`) per `LateResultPolicy`.
- **Agent disconnect:** If Hermes disconnects or no MCP client is attached, the MCP endpoint remains available and QuixiVoice never blocks its voice loop indefinitely.

## 8. Example demonstration

**User:** “When is my order arriving?”

**QuixiVoice (immediately):** “Let me check the latest delivery update…”

*The external agent asynchronously queries the order system and injects: `delivery_date = tomorrow`.*

**QuixiVoice (continuing):** “…okay, I have it. It’s now scheduled for tomorrow.”

This should sound like one ongoing conversational response. Avoid constructing a demo that works only because a fixed phrase is hard-coded; use deliberately delayed context injection and several randomized outcomes to validate the planner.

## 9. Suggested Rust workspace

```text
quixivoice/
├── Cargo.toml
├── crates/
│   ├── qv-server/        # Binary: starts everything
│   ├── qv-core/          # Session state, events, dialogue controller
│   ├── qv-inference/     # Burn/Metal runtime and model executors
│   ├── qv-asr/           # Nemotron GGUF adapter + future ASR/EOU backends
│   ├── qv-audio/         # VAD, capture, buffering, TTS output
│   ├── qv-mcp/           # Embedded MCP tools and resources
│   └── qv-transport/     # LiveKit / WebRTC adapter
├── examples/
│   ├── browser-demo/
│   └── delayed-context-agent/
└── docs/
    └── design.md
```

These are crates within **one application process**, not six services.

## 10. One-week plan

| Day | Work | Deliverable |
|---|---|---|
| 1 | Rust workspace, Metal/Burn runtime, Gemma model execution | Working low-latency text-stream output |
| 2 | Silero VAD, **pinned Nemotron 3.5 Q8_0 GGUF** (NeMo-Speech.cpp native integration first if fastest), initial WebRTC capture/playback, streaming-cache lifecycle | Browser speech appears as incremental text; 160 ms baseline chunk and verified GGUF checksum |
| 3 | TTS integration and audio scheduler | Browser hears streamed Gemma responses |
| 4 | Embedded MCP server, state/resources, test injector | External program can observe and inject context |
| 5 | Speech revision and committed/buffered/planned state | Pending speech changes on delayed information |
| 6 | Barge-in, cancellation, stale-event handling, telemetry | Robust interactive loop |
| 7 | End-to-end benchmark, regressions, README, reproducible demo | Recorded demo and launch instructions |

**Risk-reduction move:** Validate Nemotron GGUF loading and first streaming partial on day 1, alongside the `ming-3.0-tts-0.5b-q8_0.gguf` (`audio.cpp` Metal) clause synthesis test. Reuse NVIDIA's Apache-2.0 NeMo-Speech.cpp and `0xShug0/audio.cpp` (Apache-2.0) native runtimes through in-process FFI if custom Burn/Metal kernels would jeopardize week one. Keep Kokoro (`kokoro_tts` in `audio.cpp`) available as a drop-in fallback behind `qv-tts`. Neither fallback adds a separate server process.

## 11. Acceptance criteria and measurements

| Metric / behavior | Initial target |
|---|---|
| First audible response | Median under 1 second after enough user speech is understood; measure p95 too |
| ASR & TTS artifact integrity | Exact Nemotron Q8_0 and Ming 3.0 TTS 0.5B Q8_0 GGUFs loaded; checksums match pinned SHA-256 values |
| Streaming ASR | Compare 80/160/320 ms chunks for first stable text, hypothesis churn, WER, CPU/GPU demand and downstream response latency |
| Turn detection baseline | VAD + silence + transcript stability; measure premature cuts and delayed responses before the later EOU model is introduced |
| Agent-independent response | Works with **no MCP client connected** |
| Parallelism | External context can arrive while audio is already playing |
| Revision quality | No replay of committed words; future speech adapts by the next safe clause boundary |
| Interrupt handling | Aim for under 250 ms from confirmed barge-in to output yield |
| Stale event handling | Old turn/revision updates cannot overwrite a newer plan |
| Robustness | MCP disconnect or slow agent does not block inference or playback |
| Packaging | One QuixiVoice binary; LiveKit transport configured separately |
| Licensing | Exact runtime and checkpoint dependency audit passes before release |

Targets are **engineering goals, not guarantees**. Instrument ASR timing, Gemma TTFT, TTS TTFA, playback queue duration, revision-to-audible time, underflows, and GPU busy periods on the actual Apple Silicon target.

## 12. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Ming 3.0 TTS DiT lookahead delays long opening sentences | Keep initial bridge clauses short (4–8 words so AudioVAE flushes immediately) and retain Kokoro fallback in `audio.cpp`. |
| Speech revisions sound stitched together | Replan at natural clauses, pin a consistent CAM++ speaker reference across the session, crossfade 15–20 ms at boundaries, and cap queue depth. |
| Partial ASR triggers incorrect responses | Gate on stable partials, allow confirmation, keep generation cancellable; record chunk-related hypothesis revisions. |
| Streaming ASR runtime integration consumes too much time | Pin Q8_0 and checksum; start with in-process NeMo-Speech.cpp C API/FFI, then replace with native Burn kernels incrementally. |
| 80 ms chunk creates more scheduling pressure than expected | Benchmark 160 ms first, 80 and 320 ms as alternatives; prioritize measured end-to-end latency, not chunk size alone. |
| Shared Metal compute causes audio stalls | Bound GPU dispatch duration, prioritize deadlines, and keep audio callback independent. |
| Client heard-audio frontier differs from server emission frontier | Treat transmitted audio as committed; add client playback acknowledgements later. |
| MCP client stalls or crashes | Nonblocking bounded event queues, timeouts, local conversation fallback. |
| Model or asset license conflicts with permissive-only target | Pin exact artifacts and audit/reselect before publishing. |

## 13. Staged roadmap after the one-week MVP

The **MVP ships with only Nemotron 3.5 ASR + Silero VAD** for speech perception. Later models attach to the **same ASR/reflex/event interfaces**, downstream of transport adapters, so a video call, phone call, smart speaker or physical robot uses identical conversational logic.

### Stage 2 — Parakeet Realtime EOU: learn when an utterance is actually finished

**Checkpoint:** [`nvidia/parakeet_realtime_eou_120m-v1`](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1), 120M parameters. Its model card describes English-only streaming RNNT ASR that emits an explicit `<EOU>` token at the likely end of an utterance. It does **not** output punctuation or capitalization, so it is not a drop-in replacement for the multilingual Nemotron transcript. Its weight license is **NVIDIA Open Model License** (not OpenMDW); review and approve it before bundling.

**Integration plan:**

1. **Keep Nemotron 3.5 Q8_0 as the authoritative transcript source.** Feed the same normalized, echo-cancelled audio stream into an optional EOU executor in parallel. If the EOU model's own partial transcript is useful, use it as secondary evidence rather than replacing Nemotron text.
2. The EOU executor emits `utterance_end_candidate { utterance_id, timestamp, confidence?, source: parakeet_eou }` when it detects `<EOU>`. Provide confidence only if a calibrated score is actually available; do not fabricate probabilities from a boolean token.
3. Add a **single shared turn/floor manager** consuming VAD activity, Nemotron partial stability, EOU predictions, and currently playing assistant audio. Use a state machine (`LISTENING`, `USER_ACTIVE`, `END_CANDIDATE`, `ASSISTANT_RESPONDING`, `YIELDING`) to decide when to start Gemma, hold speech, or let the user continue.
4. For English sessions with the optional model enabled, compare false endpoints, missed endpoints, turn-latency and interruptions against the MVP's silence-duration baseline. **Fail open:** if EOU inference is late, unavailable, or inconclusive, the VAD/ASR path remains operational.
5. Introduce EOU as a pluggable `EndpointDetector` trait/executor in QuixiVoice's Rust scheduler. Preserve a bounded latency budget; prioritize playback and ongoing ASR over noncritical endpoint re-evaluation.

**Important distinction:** `<EOU>` predicts **end of utterance**, not whether QuixiVoice has permission to take the floor, whether a human is talking to another human, or whether it should interrupt. Those decisions remain in QuixiVoice's shared reflex/floor manager. The model card targets low-latency streaming; its quoted 80–160 ms figure must not be misrepresented as overall conversational latency.

**Exit criterion:** Measurably fewer premature interruptions of users who pause mid-thought, without an unacceptable increase in latency to begin a response.

### Stage 3 — Multitalker Parakeet: transcribe simultaneous voices

**Checkpoint:** [`nvidia/multitalker-parakeet-streaming-0.6b-v1`](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1). This model is designed for overlapping speech. It needs **external speaker activity/diarization** and runs **speaker-conditioned inference per active speaker** over the shared mixed audio. No enrollment audio is required in its documented architecture. Its weight license is **NVIDIA Open Model License** (not OpenMDW); review separately before distribution.

**Integration plan:**

1. Extend the normalized audio input adapter to preserve **source track IDs**, timestamps and optional spatial/visual evidence. Individual WebRTC participant tracks provide a high-confidence initial speaker anchor; a robot or room microphone usually provides only mixed audio.
2. Add a pluggable **streaming diarization / speaker-activity** component (the model card's reference pipeline uses Streaming Sortformer). This detects `speaker_001`, `speaker_002`, etc. and produces per-speaker activity masks or aligned intervals; audit its checkpoint license independently.
3. When the adapter supplies separate human audio tracks, normally transcribe them independently without deploying Multitalker. **Activate Multitalker for mixed or overlapping audio** where separation and attribution are necessary.
4. For mixed audio, run one Multitalker inference stream **per active speaker**, passing that speaker's activity conditioning along with the shared audio. Bound concurrency and GPU memory; retain speaker-specific streaming caches while a speaker remains active.
5. Merge results into an **overlap-preserving timeline**, rather than flattening the conversation into one line of text. Each transcript segment carries speaker ID, start/end timestamps, transcript revision, confidence where available, source-track evidence and overlap flags.
6. Keep **speaker identity separate from human names**. When someone later says "I'm Sarah," resolve the relevant stable `speaker_id` to a name with evidence and confidence. Historical statements retain the same speaker ID, so earlier attribution changes automatically. Support diarization split/merge correction without rewriting audio evidence.
7. Feed all speakers' activity into the **same QuixiVoice floor manager** introduced in Stage 2; combine EOU, overlap, addressee likelihood and current playback to decide whether to listen, acknowledge, yield or speak. This policy is modality-agnostic.

**Sizing and limitation:** NVIDIA's documented implementation uses per-speaker instances, so GPU cost grows with the number of active speakers. The published evaluation discusses about **1.12 seconds of lookahead** in one configuration; do not assume it is as fast as the single-speaker Nemotron 80 ms chunk setting. Verify streaming latency and overlap quality on the target Apple Silicon implementation. The model alone does not provide a robust real-world identity database or accurate name association.

**Exit criterion:** In a three-person recorded conversation with interruptions and simultaneous speech, QuixiVoice preserves separate correctly attributed transcripts and avoids responding as though all voices belonged to one user.

### Stage 4 — Shared conversational engine across embodiments

Once Stages 2 and 3 are tested, connect the same conversation engine to **phone calls, video calls, robot microphone arrays and smart speakers** through device-specific input/output adapters. The **reflex loop must remain downstream of all adapters**; transport/hardware supplies evidence, not an alternative conversational policy.

The core event schema should support:

```text
AudioObservation  { session_id, source_track_id?, timestamp, pcm, spatial_evidence? }
SpeechHypothesis  { utterance_id, speaker_id?, revision, start, end, text, stability }
SpeakerActivity   { speaker_id, start, end, confidence?, source_evidence }
EndOfUtterance    { utterance_id, timestamp, detector, confidence? }
IdentityUpdated   { speaker_id, name?, evidence, revision }
FloorDecision     { action: LISTEN|WAIT|ACKNOWLEDGE|SPEAK|YIELD|INTERRUPT }
```

Use the **same** scheduling, backpressure, state correction, speech planning, and MCP interface regardless of embodiment. Longer-term identity retention must be configurable and consent-aware, especially on shared household devices.

A persistent agent or swarm remains a **separate project** connected over MCP. QuixiVoice should require no changes when Hermes is replaced with another agent.

## 14. Decisions locked for v0.2

- QuixiVoice is a **single Rust process with embedded MCP**.
- The initial deployment targets **Apple Silicon / Metal**.
- Gemma 4 E2B QAT Q4_0 GGUF is the fast dialogue model.
- **Nemotron 3.5 ASR Streaming 0.6B Q8_0 GGUF + Silero** provide ASR and VAD, respectively; **Moonshine is not the selected MVP model**.
- **OpenMDW 1.1 is approved** for the chosen Nemotron checkpoint; NVIDIA Open Model License for future Parakeet models needs separate review.
- **Parakeet Realtime EOU** is planned as an optional future endpointing signal, *alongside* Nemotron transcription.
- **Multitalker Parakeet** is planned for overlap-aware multi-person recognition *after* a streaming speaker-activity/diarization subsystem exists.
- **Ming 3.0 TTS 0.5B Q8_0 GGUF** (`audio-cpp/Ming-3.0-TTS-0.5B-GGUF`, MIT) via `audio.cpp` (`Apache-2.0`, Metal) is the pinned MVP speech engine; Kokoro-82M is the fallback.
- LiveKit provides WebRTC transport to **one browser user**.
- The critical custom components are the inference scheduler and **continuously revisable speech controller**.
- External knowledge is injected over MCP; autonomous agent logic, including Hermes, remains out of process and out of scope.

**Definition of done:** A fresh checkout can start one QuixiVoice Rust binary, connect a browser microphone/speaker, begin talking before delayed external facts arrive, consume an MCP context injection, continue the answer naturally without replaying spoken words, and yield when interrupted.

## 15. Primary reference links

- [Pinned Silero VAD v5 safetensors artifact](https://huggingface.co/idle-intelligence/silero-vad-v5-safetensors) (MIT weights, BN-fused `f32` safetensors for native Rust execution)
- [Pinned Nemotron 3.5 ASR Q8_0 GGUF artifact](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf) (file hash and size)
- [Nemotron 3.5 ASR model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (cache-aware streaming, language support, chunk settings, OpenMDW 1.1)
- [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (Apache-2.0 code, GGUF inference and native integration)
- [Pinned Ming 3.0 TTS 0.5B Q8_0 GGUF artifact](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/blob/main/ming-3.0-tts-0.5b-q8_0.gguf) (MIT weights, single-file GGUF for `audio.cpp`)
- [audio.cpp](https://github.com/0xShug0/audio.cpp) (Apache-2.0 C++ runtime with Apple Silicon Metal support and C ABI)
- [Parakeet Realtime EOU 120M model card](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) (`<EOU>` semantics, English-only, checkpoint license)
- [Multitalker Parakeet Streaming 0.6B model card](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) (external diarization, per-speaker execution, overlap handling and checkpoint license)
