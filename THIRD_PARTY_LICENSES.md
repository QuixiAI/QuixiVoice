# Third-Party & Model Weight Licenses

QuixiVoice source code is dual-licensed under **MIT OR Apache-2.0**.

Code licenses do **not** automatically cover model weights, tokenizers, voice prompts, or bundled codecs. All model artifacts must be declared in [`models.toml`](models.toml) with their exact upstream license and approval status before download or distribution.

## Self-Contained Kernel Sources (`kernels/`)

QuixiVoice embeds self-contained GPU/CPU compute kernels under `kernels/` (following the `QuixiCore` / `QuixiCore-Metal` contract & semantic family taxonomy):

1. **QuixiCore / QuixiCore-Metal (and ThunderKittens/ThunderMittens substrate)** — `MIT` License
   - Copyright (c) 2024-2026 HazyResearch
   - Copyright (c) 2024-2026 QuixiAI
   - Paths: `kernels/include/quixicore/`, `kernels/include/metal/`, `kernels/Configs/`, and `kernels/backends/metal/kernels/**` (`norms/`, `activations/`, `attention/`, `matmul/`, `quantization/`, `audio/`, `serving/`, `sampling/`, `utils/`).
2. **ggml / llama.cpp Metal Kernels** — `MIT` License
   - Copyright (c) 2023-2026 The ggml authors
   - Paths: `kernels/include/ggml/` and `kernels/backends/metal/kernels/**/ggml_*/*.metal`.
   - Includes YaRN rotary interpolation derived from `jquesnelle/yarn` (`MIT` License, Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng).

Full MIT license texts are preserved in [`kernels/THIRD_PARTY_NOTICES.md`](kernels/THIRD_PARTY_NOTICES.md).

## Model Artifact Policy

| Artifact ID | Upstream Repo | License | Status | Notes |
|---|---|---|---|---|
| `nemotron-3.5-asr-streaming-0.6b-q8_0` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | `OpenMDW-1.1` | **Approved (MVP)** | Explicitly accepted permissive model-weight license. Do not relabel as Apache-2.0. |
| `ming-3.0-tts-0.5b-q8_0` | `audio-cpp/Ming-3.0-TTS-0.5B-GGUF` (`inclusionAI/Ming-3.0-tts-0.5B`) | `MIT` | **Approved (MVP)** | Single-file Q8_0 GGUF (Qwen2.5-0.5B + DiT + AudioVAE + CAM++, 44.1 kHz mono). |
| `gemma-4-e2b-it-qat-q4_0` | `google/gemma-4-E2B-it-qat-q4_0-gguf` | `Apache-2.0` | **Approved (MVP)** | Verified `general.license = apache-2.0` in GGUF metadata. |
| `silero-vad-v5` | `idle-intelligence/silero-vad-v5-safetensors` (`snakers4/silero-vad`) | `MIT` | **Approved (MVP)** | BN-fused `f32` safetensors (pure Rust, no ONNX Runtime required). |
| `kokoro-82m` | `hexgrad/Kokoro-82M` | `Apache-2.0` | **Approved (Fallback)** | Optional lightweight fallback TTS. |
| `parakeet-realtime-eou-120m-v1` | `nvidia/parakeet_realtime_eou_120m-v1` | `NVIDIA-Open-Model-License` | **Blocked (Stage 2)** | Requires separate license sign-off before bundling. |
| `multitalker-parakeet-streaming-0.6b-v1` | `nvidia/multitalker-parakeet-streaming-0.6b-v1` | `NVIDIA-Open-Model-License` | **Blocked (Stage 3)** | Requires separate license sign-off before bundling. |
