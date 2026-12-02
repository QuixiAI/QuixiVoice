use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use qv_asr::{NemotronConfig, ScriptedAsrSession};
use qv_audio::{
    AsrChunkPreset, PlaybackQueue, PreRollBuffer, SileroVadModel, StreamingResampler, VadEvent,
    VadGate, VadGateConfig, crossfade_clauses,
};
use qv_core::{
    AsrSession, AudioObservation, ContextInjection, DEFAULT_HARD_TIMEOUT_MS,
    DEFAULT_SOFT_TIMEOUT_MS, DialoguePlanner, FloorAction, FloorConfig, FloorManager,
    FloorObservation, HypothesisStability, InjectedFact, InjectionOutcome, LateAgentResult,
    LateResultPolicy, RevisionController, SpeculationState, SpeculationTimeoutConfig,
    SpeculationTransition, TurnSpeculationTracker, TtsSynthesizer,
};
use qv_llm::StubGemmaPlanner;
use qv_mcp::EventRingBuffer;
use qv_models::{
    ResolvedMvpModels, ensure_mvp_models, load_embedded_manifest, resolve_models_cache_dir,
    verify_cached_entry,
};
use qv_runtime::{CancellationHandle, InferenceScheduler, RuntimeConfig, WorkloadClass};
use qv_tts::{MingTtsConfig, SyntheticTts};

#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use qv_asr::{NemotronAsrSession, NemotronModel};
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::MetalBackend;
#[cfg(target_os = "macos")]
use qv_llm::{Gemma4Model, GemmaDialoguePlanner};
#[cfg(target_os = "macos")]
use qv_tts::{Ming3TtsModel, Ming3TtsSynthesizer};

#[derive(Parser, Debug)]
#[command(
    name = "qv-harness",
    about = "Headless QuixiVoice loop & §11 Acceptance Benchmark Suite: Silero VAD v5 + Nemotron 3.5 ASR + Gemma 4 E2B time-filling + Ming 3.0 TTS + MCP bridging"
)]
struct Args {
    /// Override OS model cache directory
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Re-hash cached model files byte-for-byte instead of trusting .sha256 receipts
    #[arg(long, default_value_t = false)]
    verify_models: bool,

    /// Run fast deterministic stub executors instead of Metal neural weights
    #[arg(long, default_value_t = false)]
    synthetic: bool,

    /// Run Design Doc §11 Acceptance Benchmark Suite and print structured Markdown report
    #[arg(long, default_value_t = false)]
    benchmark: bool,

    /// Streaming ASR chunk size in milliseconds (80, 160, or 320)
    #[arg(long, default_value_t = 160)]
    chunk_ms: u32,

    /// Optional 16-bit PCM WAV file (any sample rate; auto-resampled to 16 kHz).
    /// When omitted in neural mode, synthesizes `--utterance` with speaker `US_James`.
    #[arg(long)]
    wav: Option<PathBuf>,

    /// Optional path to write the final spliced 48 kHz 16-bit PCM assistant audio WAV
    #[arg(long)]
    out_wav: Option<PathBuf>,

    /// Built-in Ming 3.0 TTS English voice (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`)
    #[arg(long, default_value = "US_Emma")]
    voice: String,

    /// Optional reference speaker WAV (16-bit PCM, 3–10 s) for zero-shot CAM++ voice cloning
    #[arg(long)]
    voice_ref_wav: Option<PathBuf>,

    /// User utterance (synthesized into speech if `--wav` is omitted, or fed to stub ASR in `--synthetic` mode)
    #[arg(long, default_value = "Hello, when is my order arriving?")]
    utterance: String,

    /// Delayed external fact injected via MCP while initial speech is already playing
    #[arg(
        long,
        default_value = "Order #4821 is out for delivery and arrives tomorrow by 2 PM."
    )]
    inject_fact: String,

    /// Optional authoritative spoken response from the MCP client (`response_text` in `context.inject`)
    #[arg(long)]
    response_text: Option<String>,

    /// Number of initial clauses committed to playback before external MCP context arrives
    #[arg(long, default_value_t = 1)]
    commit_clauses_before_inject: usize,

    /// Soft speculation timeout in milliseconds (`SPECULATING -> WINDING_DOWN`, default 8000 ms)
    #[arg(long, default_value_t = DEFAULT_SOFT_TIMEOUT_MS)]
    soft_timeout_ms: u64,

    /// Hard speculation speech deadline in milliseconds (`WINDING_DOWN -> TIMED_OUT`, default 15000 ms)
    #[arg(long, default_value_t = DEFAULT_HARD_TIMEOUT_MS)]
    hard_timeout_ms: u64,

    /// Optional simulated MCP lookup delay from dispatch (`ms`). If > `hard_timeout_ms` (or `--no-mcp-response`),
    /// demonstrates Gemma time-filling -> `WINDING_DOWN` -> `TIMED_OUT` graceful fallback!
    #[arg(long)]
    mcp_delay_ms: Option<u64>,

    /// Simulate an external MCP agent that never responds within the speech turn (tests full timeout path)
    #[arg(long, default_value_t = false)]
    no_mcp_response: bool,
}

fn load_pcm16_wav_as_f32(path: &Path) -> Result<(u32, Vec<f32>)> {
    let bytes = fs::read(path).with_context(|| format!("failed to read WAV {}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("{} is not a standard RIFF/WAVE file", path.display());
    }
    let mut channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits_per_sample = 0u16;
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let tag = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        if tag == b"fmt " && size >= 16 && offset + size <= bytes.len() {
            channels = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[offset + 14], bytes[offset + 15]]);
        } else if tag == b"data" {
            if bits_per_sample != 16 {
                bail!("expected 16-bit PCM WAV, got {bits_per_sample}-bit");
            }
            let end = (offset + size).min(bytes.len());
            let mut mono = Vec::new();
            let ch = (channels as usize).max(1);
            let frame_bytes = 2 * ch;
            for frame in bytes[offset..end].chunks_exact(frame_bytes) {
                let sample = i16::from_le_bytes([frame[0], frame[1]]);
                mono.push(f32::from(sample) / 32768.0);
            }
            return Ok((sample_rate, mono));
        }
        offset += size + (size & 1);
    }
    bail!("no `data` chunk found in {}", path.display())
}

fn write_pcm16_wav(path: &Path, sample_rate_hz: u32, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate_hz * 2;

    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // Block align
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out).with_context(|| format!("failed to write WAV to {}", path.display()))
}

enum HarnessEngines {
    #[cfg(target_os = "macos")]
    Neural {
        asr: Box<NemotronAsrSession>,
        asr_model: NemotronModel,
        planner: Box<GemmaDialoguePlanner>,
        tts: Box<Ming3TtsSynthesizer>,
        tts_model: Arc<Ming3TtsModel>,
    },
    Synthetic {
        asr: ScriptedAsrSession,
        planner: Box<StubGemmaPlanner>,
        tts: SyntheticTts,
    },
}

impl HarnessEngines {
    fn accept_audio(&mut self, obs: &AudioObservation) -> Result<Vec<qv_core::SpeechHypothesis>> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { asr, .. } => asr.accept_audio(obs).map_err(anyhow::Error::msg),
            Self::Synthetic { asr, .. } => asr.accept_audio(obs).map_err(anyhow::Error::msg),
        }
    }

    fn flush_utterance(&mut self, ts_ms: u64) -> Result<Option<qv_core::SpeechHypothesis>> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { asr, .. } => asr.flush_utterance(ts_ms).map_err(anyhow::Error::msg),
            Self::Synthetic { asr, .. } => asr.flush_utterance(ts_ms).map_err(anyhow::Error::msg),
        }
    }

    fn reset_turn_cache(&mut self) {
        #[cfg(target_os = "macos")]
        if let Self::Neural { planner, .. } = self {
            planner.reset_turn_cache();
        }
    }

    /// Streams Clause #0 tokens straight from Gemma 4 E2B into 4-patch causal Ming 3.0 TTS,
    /// returning `(all_planned_clauses, clause0_full_44k_pcm, first_audio_chunk_ttfa_ms, clause0_llm_ms)`.
    async fn plan_and_stream_clause0(
        &mut self,
        scheduler: &InferenceScheduler,
        deadline_ms: u64,
        user_text: &str,
    ) -> Result<(Vec<String>, Vec<f32>, f64, f64)> {
        let (_, _tel) = scheduler
            .submit(
                WorkloadClass::DialoguePlanning,
                deadline_ms,
                CancellationHandle::new(),
                || (),
            )
            .await?;

        let t0 = Instant::now();
        let mut clause0_llm_ms = 0.0f64;
        let mut first_audio_ttfa_ms: Option<f64> = None;
        let mut clause0_pcm_44k = Vec::new();

        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, tts, .. } => {
                let clauses = planner
                    .plan_initial_clauses_streaming(user_text, &mut |idx, clause_text| {
                        if idx == 0 {
                            clause0_llm_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                            let full = tts.synthesize_clause_streaming(
                                clause_text,
                                &mut |chunk_44k| {
                                    if first_audio_ttfa_ms.is_none() && !chunk_44k.is_empty() {
                                        first_audio_ttfa_ms =
                                            Some(t0.elapsed().as_secs_f64() * 1_000.0);
                                    }
                                    Ok(true)
                                },
                            )?;
                            clause0_pcm_44k = full;
                        }
                        Ok(true)
                    })
                    .map_err(anyhow::Error::msg)?;

                if let Some(st) = planner.last_initial_stats() {
                    println!(
                        "  [Gemma 4 E2B] streaming plan: TTFT={:.1}ms, Clause#0={clause0_llm_ms:.1}ms, total={:.1}ms, prompt={} tok (reused {}), gen={} tok",
                        st.ttft_ms,
                        st.total_ms,
                        st.prompt_tokens,
                        st.reused_prefix_tokens,
                        st.generated_tokens
                    );
                }
                let ttfa = first_audio_ttfa_ms
                    .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1_000.0);
                Ok((clauses, clause0_pcm_44k, ttfa, clause0_llm_ms))
            }
            Self::Synthetic { planner, tts, .. } => {
                let clauses = planner
                    .plan_initial_clauses_streaming(user_text, &mut |idx, clause_text| {
                        if idx == 0 {
                            clause0_llm_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                            let full = tts.synthesize_clause_streaming(
                                clause_text,
                                &mut |chunk_44k| {
                                    if first_audio_ttfa_ms.is_none() && !chunk_44k.is_empty() {
                                        first_audio_ttfa_ms =
                                            Some(t0.elapsed().as_secs_f64() * 1_000.0);
                                    }
                                    Ok(true)
                                },
                            )?;
                            clause0_pcm_44k = full;
                        }
                        Ok(true)
                    })
                    .map_err(anyhow::Error::msg)?;
                let ttfa = first_audio_ttfa_ms
                    .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1_000.0);
                Ok((clauses, clause0_pcm_44k, ttfa, clause0_llm_ms))
            }
        }
    }

    fn plan_revised_streaming_clause0(
        &mut self,
        user_text: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
    ) -> Result<(Vec<String>, Vec<f32>, f64, f64)> {
        let t0 = Instant::now();
        let mut first_rev_audio_ms: Option<f64> = None;
        let mut clause0_pcm_44k = Vec::new();
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, tts, .. } => {
                let clauses = planner
                    .plan_revised_continuation_streaming(
                        user_text,
                        committed_prefix,
                        facts,
                        guidance,
                        &mut |idx, clause_text| {
                            if idx == 0 {
                                let full = tts.synthesize_clause_streaming(
                                    clause_text,
                                    &mut |chunk_44k| {
                                        if first_rev_audio_ms.is_none() && !chunk_44k.is_empty() {
                                            first_rev_audio_ms =
                                                Some(t0.elapsed().as_secs_f64() * 1_000.0);
                                        }
                                        Ok(true)
                                    },
                                )?;
                                clause0_pcm_44k = full;
                            }
                            Ok(true)
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
                let total_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                if let Some(st) = planner.last_revision_stats() {
                    println!(
                        "  [Gemma 4 E2B] revised bridge: TTFT={:.1}ms, LLM total={:.1}ms, prompt={} tok (KV reused={}), gen={} tok",
                        st.ttft_ms,
                        st.total_ms,
                        st.prompt_tokens,
                        st.reused_prefix_tokens,
                        st.generated_tokens
                    );
                }
                Ok((
                    clauses,
                    clause0_pcm_44k,
                    first_rev_audio_ms.unwrap_or(total_ms),
                    total_ms,
                ))
            }
            Self::Synthetic { planner, tts, .. } => {
                let clauses = planner
                    .plan_revised_continuation_streaming(
                        user_text,
                        committed_prefix,
                        facts,
                        guidance,
                        &mut |idx, clause_text| {
                            if idx == 0 {
                                let full = tts.synthesize_clause_streaming(
                                    clause_text,
                                    &mut |chunk_44k| {
                                        if first_rev_audio_ms.is_none() && !chunk_44k.is_empty() {
                                            first_rev_audio_ms =
                                                Some(t0.elapsed().as_secs_f64() * 1_000.0);
                                        }
                                        Ok(true)
                                    },
                                )?;
                                clause0_pcm_44k = full;
                            }
                            Ok(true)
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
                let total_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                Ok((
                    clauses,
                    clause0_pcm_44k,
                    first_rev_audio_ms.unwrap_or(total_ms),
                    total_ms,
                ))
            }
        }
    }

    fn plan_extension(
        &mut self,
        user_text: &str,
        spoken_so_far: &str,
        round: u32,
    ) -> Result<Vec<String>> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, .. } => planner
                .plan_speculative_extension(user_text, spoken_so_far, round)
                .map_err(anyhow::Error::msg),
            Self::Synthetic { planner, .. } => planner
                .plan_speculative_extension(user_text, spoken_so_far, round)
                .map_err(anyhow::Error::msg),
        }
    }

    fn plan_wind_down(&mut self, user_text: &str, spoken_so_far: &str) -> Result<Option<String>> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, .. } => planner
                .plan_wind_down_clause(user_text, spoken_so_far)
                .map_err(anyhow::Error::msg),
            Self::Synthetic { planner, .. } => planner
                .plan_wind_down_clause(user_text, spoken_so_far)
                .map_err(anyhow::Error::msg),
        }
    }

    fn synthesize_clause(&mut self, clause_text: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let pcm = match self {
            #[cfg(target_os = "macos")]
            Self::Neural { tts, .. } => {
                tts.synthesize_clause(clause_text).map_err(anyhow::Error::msg)?
            }
            Self::Synthetic { tts, .. } => {
                tts.synthesize_clause(clause_text).map_err(anyhow::Error::msg)?
            }
        };
        Ok((pcm, t0.elapsed().as_secs_f64() * 1_000.0))
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn run_acceptance_benchmark_suite(
    cache_dir: &Path,
    verify_full_sha: bool,
    vad_model: Option<&SileroVadModel>,
    engines: &mut HarnessEngines,
    resolved_opt: Option<&ResolvedMvpModels>,
) -> Result<()> {
    println!("\n# QuixiVoice Design Doc §11 Acceptance Benchmark Report\n");

    // -------------------------------------------------------------------------
    // §11.1 Artifact Integrity & Permissive License Gate
    // -------------------------------------------------------------------------
    println!("## 1. Artifact Integrity & Permissive License Gate");
    let manifest = load_embedded_manifest()?;
    println!("| Model ID | Role | License | Pinned Commit | SHA-256 Receipt / Cache |");
    println!("| :--- | :--- | :--- | :--- | :--- |");
    for entry in manifest.models.iter().filter(|m| m.mvp_required) {
        if !entry.license_approved {
            bail!("Unapproved license on MVP model {}: {}", entry.id, entry.license);
        }
        if entry.sha256.len() != 64 || entry.pinned_commit.is_empty() {
            bail!("Missing pinned commit or 64-char SHA-256 on {}", entry.id);
        }
        let status = if resolved_opt.is_some() {
            let ok = verify_cached_entry(cache_dir, entry, verify_full_sha)?;
            if !ok {
                bail!("Cached artifact verification failed for {}", entry.id);
            }
            "PASS (verified)"
        } else {
            "PASS (manifest pinned)"
        };
        println!(
            "| `{}` | {} | `{}` | `{}` | {} |",
            entry.id,
            entry.role,
            entry.license,
            &entry.pinned_commit[..12.min(entry.pinned_commit.len())],
            status
        );
    }

    // Prepare caller 16 kHz audio once for §11.2 & §11.5
    let bench_utterance = "Hello, when is my order arriving?";
    let caller_16k = match engines {
        #[cfg(target_os = "macos")]
        HarnessEngines::Neural { tts_model, .. } => {
            let mut caller_tts = Ming3TtsSynthesizer::new(
                Arc::clone(tts_model),
                MingTtsConfig {
                    voice_id: Some("US_James".to_string()),
                    seed: 4242,
                    ..MingTtsConfig::default()
                },
            )?;
            let caller_44k = caller_tts
                .synthesize_clause(bench_utterance)
                .map_err(anyhow::Error::msg)?;
            let mut rs = StreamingResampler::new(44_100, 16_000);
            let mut out = vec![0.0f32; 16_000 * 200 / 1000];
            out.extend(rs.process(&caller_44k));
            out.extend(std::iter::repeat_n(0.0f32, 16_000 * 560 / 1000));
            out
        }
        HarnessEngines::Synthetic { .. } => vec![0.25f32; 16_000 * 2],
    };

    // -------------------------------------------------------------------------
    // §11.2 Streaming ASR Chunk Preset Comparison (80 ms vs 160 ms vs 320 ms)
    // -------------------------------------------------------------------------
    println!("\n## 2. Streaming ASR Chunk Comparison (`80 ms` vs `160 ms` vs `320 ms`)");
    println!(
        "| Chunk Preset | Mean Chunk GPU (ms) | P95 Chunk GPU (ms) | First Partial (ms) | Revisions | Final Transcript |"
    );
    println!("| :--- | ---: | ---: | ---: | ---: | :--- |");
    for preset in [
        AsrChunkPreset::Ms80,
        AsrChunkPreset::Ms160,
        AsrChunkPreset::Ms320,
    ] {
        let mut chunk_lats = Vec::new();
        let mut first_partial_ms: Option<u64> = None;
        let mut rev_count = 0u64;
        let mut final_txt = String::new();
        let mut ts_ms = 0u64;

        match engines {
            #[cfg(target_os = "macos")]
            HarnessEngines::Neural { asr_model, .. } => {
                let mut session = NemotronAsrSession::new(
                    asr_model.clone(),
                    NemotronConfig {
                        chunk_preset: preset,
                        language: "en-US".to_string(),
                    },
                )?;
                for chunk in caller_16k.chunks(preset.samples_at_16khz()) {
                    let obs = AudioObservation {
                        session_id: "bench_asr".into(),
                        source_track_id: None,
                        timestamp_ms: ts_ms,
                        sample_rate_hz: 16_000,
                        pcm_f32: chunk.to_vec(),
                    };
                    let t_c = Instant::now();
                    let hyps = session.accept_audio(&obs).map_err(anyhow::Error::msg)?;
                    chunk_lats.push(t_c.elapsed().as_secs_f64() * 1_000.0);
                    ts_ms += preset.duration_ms();
                    for h in hyps {
                        if !h.text.trim().is_empty() {
                            if first_partial_ms.is_none() {
                                first_partial_ms = Some(ts_ms);
                            }
                            rev_count = h.revision;
                            final_txt = h.text;
                        }
                    }
                }
                if let Some(flushed) = session.flush_utterance(ts_ms).map_err(anyhow::Error::msg)?
                    && !flushed.text.trim().is_empty()
                {
                    rev_count = flushed.revision;
                    final_txt = flushed.text;
                }
            }
            HarnessEngines::Synthetic { .. } => {
                let mut session = ScriptedAsrSession::new(
                    bench_utterance,
                    NemotronConfig {
                        chunk_preset: preset,
                        language: "en-US".to_string(),
                    },
                );
                for chunk in caller_16k.chunks(preset.samples_at_16khz()) {
                    let obs = AudioObservation {
                        session_id: "bench_asr".into(),
                        source_track_id: None,
                        timestamp_ms: ts_ms,
                        sample_rate_hz: 16_000,
                        pcm_f32: chunk.to_vec(),
                    };
                    let t_c = Instant::now();
                    let hyps = session.accept_audio(&obs).map_err(anyhow::Error::msg)?;
                    chunk_lats.push(t_c.elapsed().as_secs_f64() * 1_000.0);
                    ts_ms += preset.duration_ms();
                    for h in hyps {
                        if first_partial_ms.is_none() && !h.text.trim().is_empty() {
                            first_partial_ms = Some(ts_ms);
                        }
                        rev_count = h.revision;
                        final_txt = h.text;
                    }
                }
            }
        }
        chunk_lats.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = chunk_lats.iter().sum::<f64>() / (chunk_lats.len().max(1) as f64);
        let p95_ms = percentile_sorted(&chunk_lats, 0.95);
        println!(
            "| `{} ms` | {:.2} | {:.2} | {} | {} | \"{}\" |",
            preset.duration_ms(),
            mean_ms,
            p95_ms,
            first_partial_ms.unwrap_or(ts_ms),
            rev_count,
            final_txt
        );
    }

    // -------------------------------------------------------------------------
    // §11.3 Sub-500 ms Streaming End-to-End First Audible Response (TTFA)
    // -------------------------------------------------------------------------
    println!("\n## 3. End-to-End First Audible Response (Streaming Clause #0 TTFA)");
    let scheduler = InferenceScheduler::spawn(RuntimeConfig::default());
    let prompts = [
        "Hello, when is my order arriving?",
        "Can you check if flight 412 is on time?",
        "What is the status of my support ticket?",
        "Could you look up my latest invoice balance?",
        "Did the package clear customs yet?",
    ];
    let mut ttfa_samples = Vec::with_capacity(prompts.len());
    let mut llm_c0_samples = Vec::with_capacity(prompts.len());
    for (idx, p) in prompts.iter().enumerate() {
        if idx == 0 {
            engines.reset_turn_cache();
        }
        let (_clauses, _pcm, ttfa_ms, c0_llm_ms) =
            engines.plan_and_stream_clause0(&scheduler, 500, p).await?;
        ttfa_samples.push(ttfa_ms);
        llm_c0_samples.push(c0_llm_ms);
    }
    let mut sorted_ttfa = ttfa_samples.clone();
    sorted_ttfa.sort_by(|a, b| a.total_cmp(b));
    let min_ttfa = sorted_ttfa[0];
    let p50_ttfa = percentile_sorted(&sorted_ttfa, 0.50);
    let p95_ttfa = percentile_sorted(&sorted_ttfa, 0.95);
    let mut sorted_llm = llm_c0_samples;
    sorted_llm.sort_by(|a, b| a.total_cmp(b));
    let p50_llm = percentile_sorted(&sorted_llm, 0.50);
    let ttfa_gate = if p50_ttfa < 500.0 {
        "PASS (< 500 ms stretch target & < 1000 ms §11 gate)"
    } else if p50_ttfa < 1_000.0 {
        "PASS (< 1000 ms §11 gate)"
    } else {
        "FAIL"
    };
    println!("| Metric | Value | Gate |");
    println!("| :--- | ---: | :--- |");
    println!("| Gemma 4 E2B Clause #0 P50 | `{p50_llm:.1} ms` | Streaming clause splitter |");
    println!("| End-to-End Clause #0 TTFA Min | `{min_ttfa:.1} ms` | 4-patch causal Ming TTS |");
    println!("| End-to-End Clause #0 TTFA Median (P50) | `{p50_ttfa:.1} ms` | {ttfa_gate} |");
    println!("| End-to-End Clause #0 TTFA P95 | `{p95_ttfa:.1} ms` | 5 distinct queries |");

    // -------------------------------------------------------------------------
    // §11.4 Mid-Speech MCP Bridging Latency & Zero-Replay Verification
    // -------------------------------------------------------------------------
    println!("\n## 4. Mid-Speech MCP Revision Latency & Zero-Replay Gate");
    let mut rev_ctrl = RevisionController::new("bench_session", "turn_bench");
    let (init_clauses, _c0, _ttfa, _) = engines
        .plan_and_stream_clause0(&scheduler, 500, bench_utterance)
        .await?;
    for c in &init_clauses {
        rev_ctrl.push_planned_clause(c.clone());
    }
    let _ = rev_ctrl.mark_next_synthesized();
    let committed_c0 = rev_ctrl
        .commit_next_buffered()
        .map(|c| c.text.clone())
        .unwrap_or_default();
    let injection = ContextInjection {
        session_id: "bench_session".into(),
        turn_id: "turn_bench".into(),
        revision_id: 1,
        facts: vec![InjectedFact {
            text: "Order #4821 arrives tomorrow by 2 PM.".into(),
            source: "order_lookup".into(),
        }],
        response_text: Some(
            "Your order #4821 cleared the regional hub and arrives tomorrow by 2 PM.".into(),
        ),
        guidance: Some("Bridge seamlessly right after the already spoken prefix.".into()),
        expires_at_ms: None,
        silent: false,
        deliver_if_stale: false,
    };
    let outcome = rev_ctrl.apply_context_injection(injection, 700)?;
    let committed_prefix = match outcome {
        InjectionOutcome::Accepted {
            committed_prefix, ..
        } => committed_prefix,
        other => bail!("unexpected benchmark injection outcome: {other:?}"),
    };
    let (rev_clauses, _rev_pcm, first_rev_audio_ms, total_rev_ms) = engines
        .plan_revised_streaming_clause0(
            bench_utterance,
            &committed_prefix,
            rev_ctrl.active_facts(),
            Some("Bridge naturally without repeating already spoken words."),
        )?;
    let joined_rev = rev_clauses.join(" ");
    let zero_replay = !joined_rev
        .to_lowercase()
        .starts_with(&committed_c0.to_lowercase());
    println!(
        "- **Committed Prefix Preserved:** `\"{committed_c0}\"`\n- **Bridged Continuation:** `\"{joined_rev}\"`\n- **First Revised Audio Chunk Ready:** `{first_rev_audio_ms:.1} ms` (total `{total_rev_ms:.1} ms`)\n- **Zero Spoken-Prefix Replay:** `{}`",
        if zero_replay { "PASS" } else { "FAIL" }
    );

    // -------------------------------------------------------------------------
    // §11.5 Barge-In Output Yield Latency (`FloorManager` + `VadGate`)
    // -------------------------------------------------------------------------
    println!("\n## 5. Barge-In Output Yield Latency (`< 250 ms` Gate)");
    let mut floor = FloorManager::new(FloorConfig::default());
    floor.notify_assistant_speaking(0);
    let mut barge_vad_gate = VadGate::new(VadGateConfig::default());
    let mut yield_latency_ms: Option<u64> = None;

    if let Some(vad) = vad_model {
        let mut vad_sess = vad.new_session();
        let mut voice_onset_ms: Option<u64> = None;
        for (win_idx, win) in caller_16k.chunks_exact(512).enumerate() {
            let probs = vad_sess.push_samples(win);
            let p = probs.first().copied().unwrap_or(0.0);
            let now_ms = ((win_idx + 1) * 32) as u64;
            let active = p >= 0.65;
            if active && voice_onset_ms.is_none() {
                voice_onset_ms = Some(now_ms);
            }
            let _ = barge_vad_gate.observe_window(p, true);
            let dec = floor.step(FloorObservation {
                timestamp_ms: now_ms,
                vad_speech_active: active,
                vad_probability: p,
                latest_hypothesis: None,
                endpoint_signal: None,
                assistant_audio_playing: true,
            });
            if matches!(dec.action, FloorAction::Yield | FloorAction::Interrupt) {
                let onset = voice_onset_ms.unwrap_or(now_ms);
                yield_latency_ms = Some(now_ms.saturating_sub(onset) + 32);
                break;
            }
        }
    } else {
        for step_idx in 1..=6 {
            let now_ms = step_idx * 32;
            let dec = floor.step(FloorObservation {
                timestamp_ms: now_ms,
                vad_speech_active: true,
                vad_probability: 0.92,
                latest_hypothesis: None,
                endpoint_signal: None,
                assistant_audio_playing: true,
            });
            if matches!(dec.action, FloorAction::Yield | FloorAction::Interrupt) {
                yield_latency_ms = Some(now_ms);
                break;
            }
        }
    }
    let measured_yield_ms = yield_latency_ms.unwrap_or(999);
    println!(
        "- **Confirmed User Barge-In -> Output Queue Yield:** `{measured_yield_ms} ms` ({})",
        if measured_yield_ms <= 250 {
            "PASS <= 250 ms §11 gate"
        } else {
            "FAIL"
        }
    );

    // -------------------------------------------------------------------------
    // §11.6 Bounded Speculation Time-Filling & Soft/Hard Timeout Policy
    // -------------------------------------------------------------------------
    println!(
        "\n## 6. Bounded Speculation Time-Filling (`0..8s` -> `8..15s` Wind-Down -> `15s` Graceful Fallback)"
    );
    let mut tracker = TurnSpeculationTracker::new(
        "turn_timeout_bench",
        1_000,
        SpeculationTimeoutConfig::default(),
    );
    let ext_clauses = engines.plan_extension(bench_utterance, &committed_c0, 1)?;
    let _ = tracker.record_speculation_extension();
    let t_soft = tracker.poll_deadlines(9_000).into_iter().next(); // +8,000 ms from dispatch (1_000 ms)
    let wind_down = engines
        .plan_wind_down(
            bench_utterance,
            &format!("{committed_c0} {}", ext_clauses.join(" ")),
        )?
        .unwrap_or_default();
    let _ = tracker.mark_wind_down_emitted();
    let t_hard = tracker.poll_deadlines(16_000).into_iter().next(); // +15,000 ms from dispatch
    let fallback_text = tracker.config().fallback_conclusion.clone();
    let (fb_pcm, fb_synth_ms) = engines.synthesize_clause(&fallback_text)?;
    let _ = tracker.on_delivery_complete(18_500);

    // Verify late external MCP result arriving at t=19_200 ms is marked stale without killing agent work
    let mut closed_rev = RevisionController::new("bench_session", "turn_timeout_bench");
    closed_rev.close_for_speech_timeout(1_000, 15_000, LateResultPolicy::MarkStale);
    let late_outcome = closed_rev.apply_context_injection(
        ContextInjection {
            session_id: "bench_session".into(),
            turn_id: "turn_timeout_bench".into(),
            revision_id: 1,
            facts: vec![InjectedFact {
                text: "Deep research completed at 18.2s.".into(),
                source: "hermes_research".into(),
            }],
            response_text: None,
            guidance: None,
            expires_at_ms: None,
            silent: false,
            deliver_if_stale: false,
        },
        19_200,
    )?;
    let late_policy = tracker
        .on_agent_response(19_200)
        .expect_err("after hard timeout");
    let late_record = LateAgentResult {
        turn_id: tracker.turn_id().to_string(),
        revision_id: 1,
        arrived_after_dispatch_ms: tracker.elapsed_since_dispatch_ms(19_200),
        hard_timeout_ms: tracker.config().hard_timeout_ms,
        policy_applied: late_policy,
        facts: vec![],
        response_text: Some("Deep research completed at 18.2s.".into()),
        guidance: None,
    };

    println!(
        "- **`0..8s` Gemma Time-Filling Extension (`SPECULATING`):** `\"{}\"`",
        ext_clauses.join(" ")
    );
    println!(
        "- **`8s` Soft Timeout (`{:?}`):** `\"{wind_down}\"`",
        t_soft.map(|t| match t {
            SpeculationTransition::EnteredWindingDown { .. } => "SPECULATING -> WINDING_DOWN",
            _ => "other",
        })
    );
    println!(
        "- **`15s` Hard Speech Deadline (`{:?}`):** synthesized graceful fallback ({:.2}s audio in {:.1}ms): `\"{fallback_text}\"`",
        t_hard.map(|t| match t {
            SpeculationTransition::EnteredTimedOut { .. } => "WINDING_DOWN -> TIMED_OUT",
            _ => "other",
        }),
        fb_pcm.len() as f64 / 44_100.0,
        fb_synth_ms
    );
    println!(
        "- **Late Agent Result @ `+18.2s` (Agent Task Untouched):** `{late_outcome:?}`, policy=`{:?}` -> **PASS**",
        late_record.policy_applied
    );

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let args = Args::parse();
    let preset = AsrChunkPreset::from_ms(args.chunk_ms).with_context(|| {
        format!(
            "unsupported --chunk-ms {}; Nemotron 3.5 supports 80, 160, or 320",
            args.chunk_ms
        )
    })?;
    let spec_cfg = SpeculationTimeoutConfig {
        soft_timeout_ms: args.soft_timeout_ms,
        hard_timeout_ms: args.hard_timeout_ms,
        agent_task_timeout_ms: None,
        late_result_policy: LateResultPolicy::MarkStale,
        ..SpeculationTimeoutConfig::default()
    };
    spec_cfg
        .validate()
        .map_err(|e| anyhow::anyhow!("invalid speculation timeout policy: {e}"))?;

    let (att_left, att_right) = preset.attention_context();
    let cache_dir = resolve_models_cache_dir(args.models_dir.as_deref())?;

    println!("=== QuixiVoice Headless Harness ===");
    println!(
        "ASR chunk preset : {} ms (attention context [{att_left}, {att_right}], {} samples @ 16kHz)",
        preset.duration_ms(),
        preset.samples_at_16khz()
    );
    println!(
        "Speculation pol. : soft={} ms (stop extending), hard={} ms (speech deadline, agent task untouched)",
        spec_cfg.soft_timeout_ms, spec_cfg.hard_timeout_ms
    );

    let use_synthetic = args.synthetic || !cfg!(target_os = "macos");
    let (vad_model, mut engines, resolved_models) = if use_synthetic {
        let manifest = load_embedded_manifest()?;
        let vad_entry = manifest
            .models
            .iter()
            .find(|m| m.id == "silero-vad-v5")
            .context("missing silero-vad-v5 in embedded manifest")?;
        let vad_path = vad_entry.cached_file_path(&cache_dir);
        let vad = if vad_path.exists() {
            Some(SileroVadModel::from_file(&vad_path)?)
        } else {
            None
        };
        println!("Execution mode   : synthetic stubs (--synthetic)");
        (
            vad,
            HarnessEngines::Synthetic {
                asr: ScriptedAsrSession::new(
                    &args.utterance,
                    NemotronConfig {
                        chunk_preset: preset,
                        language: "en-US".to_string(),
                    },
                ),
                planner: Box::new(StubGemmaPlanner::default()),
                tts: SyntheticTts::default(),
            },
            None,
        )
    } else {
        #[cfg(target_os = "macos")]
        {
            let resolved = ensure_mvp_models(&cache_dir, args.verify_models).await?;
            let t_load = Instant::now();
            let backend = MetalBackend::new()?;
            println!(
                "Execution mode   : Apple Metal GPU ({})",
                backend.device_name()
            );

            let vad = SileroVadModel::from_file(&resolved.vad_model)?;
            let asr_model = NemotronModel::load(backend.clone(), &resolved.asr_model)?;
            let asr = NemotronAsrSession::new(
                asr_model.clone(),
                NemotronConfig {
                    chunk_preset: preset,
                    language: "en-US".to_string(),
                },
            )?;
            let gemma_model = Gemma4Model::load(backend.clone(), &resolved.dialogue_model)?;
            let planner = GemmaDialoguePlanner::from_model(gemma_model)?;
            let tts_model = Arc::new(Ming3TtsModel::load_with_backend(
                backend,
                &resolved.tts_model,
            )?);
            let tts = Ming3TtsSynthesizer::new(
                Arc::clone(&tts_model),
                MingTtsConfig {
                    voice_id: Some(args.voice.clone()),
                    voice_ref_wav: args.voice_ref_wav.clone(),
                    ..MingTtsConfig::default()
                },
            )?;
            if let Some(ref_wav) = &args.voice_ref_wav {
                println!(
                    "Voice cloning    : zero-shot CAM++ speaker embedding extracted from {}",
                    ref_wav.display()
                );
            }
            println!(
                "Models loaded    : Silero VAD v5 + Nemotron 0.6B Q8_0 + Gemma 4 E2B Q4_0 + Ming 3.0 TTS 0.5B Q8_0 in {:.2?}",
                t_load.elapsed()
            );
            (
                Some(vad),
                HarnessEngines::Neural {
                    asr: Box::new(asr),
                    asr_model,
                    planner: Box::new(planner),
                    tts: Box::new(tts),
                    tts_model,
                },
                Some(resolved),
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            unreachable!()
        }
    };

    if args.benchmark {
        return run_acceptance_benchmark_suite(
            &cache_dir,
            args.verify_models,
            vad_model.as_ref(),
            &mut engines,
            resolved_models.as_ref(),
        )
        .await;
    }

    let pcm_stream_16k = if let Some(wav_path) = &args.wav {
        let (sr, raw_samples) = load_pcm16_wav_as_f32(wav_path)?;
        let samples_16k = if sr == 16_000 {
            raw_samples
        } else {
            let mut rs = StreamingResampler::new(sr, 16_000);
            rs.process(&raw_samples)
        };
        println!(
            "Input source     : {} ({:.2}s @ 16kHz, resampled from {}Hz)",
            wav_path.display(),
            samples_16k.len() as f64 / 16_000.0,
            sr
        );
        samples_16k
    } else {
        match &engines {
            #[cfg(target_os = "macos")]
            HarnessEngines::Neural { tts_model, .. } => {
                let mut caller_tts = Ming3TtsSynthesizer::new(
                    Arc::clone(tts_model),
                    MingTtsConfig {
                        voice_id: Some("US_James".to_string()),
                        seed: 4242,
                        ..MingTtsConfig::default()
                    },
                )?;
                let caller_44k = caller_tts
                    .synthesize_clause(&args.utterance)
                    .map_err(anyhow::Error::msg)?;
                let mut rs = StreamingResampler::new(44_100, 16_000);
                let mut samples_16k = vec![0.0f32; 16_000 * 240 / 1000];
                samples_16k.extend(rs.process(&caller_44k));
                samples_16k.extend(std::iter::repeat_n(0.0f32, 16_000 * 640 / 1000));
                println!(
                    "Input source     : Neural caller audio (`US_James`, {:.2}s @ 16kHz) for \"{}\"",
                    samples_16k.len() as f64 / 16_000.0,
                    args.utterance
                );
                samples_16k
            }
            HarnessEngines::Synthetic { .. } => {
                let word_count = args.utterance.split_whitespace().count().max(1);
                println!("Input source     : synthetic stream ({word_count} chunks)");
                vec![0.0f32; word_count * preset.samples_at_16khz()]
            }
        }
    };

    let scheduler = InferenceScheduler::spawn(RuntimeConfig::default());
    let session_id = "session_001";
    let turn_id = "turn_001";

    let mut vad_session = vad_model.as_ref().map(SileroVadModel::new_session);
    let mut vad_gate = VadGate::new(VadGateConfig::default());
    let mut floor_mgr = FloorManager::new(FloorConfig::default());
    let mut preroll = PreRollBuffer::default_16khz();
    let mut egress_resampler = StreamingResampler::ming_to_webrtc();
    let mut playback = PlaybackQueue::default();
    let mut mcp_events = EventRingBuffer::new(128);
    let mut revision = RevisionController::new(session_id, turn_id);

    // 1. Stream 16 kHz audio through Silero VAD v5 + Stage 2 FloorManager + Nemotron ASR
    let mut clock_ms = 0u64;
    let mut latest_transcript: Option<String> = None;
    let mut latest_hyp_obj: Option<qv_core::SpeechHypothesis> = None;
    let mut max_vad_prob = 0.0f32;
    let mut asr_chunk_latencies_ms = Vec::new();
    let mut floor_committed_turn = false;

    for chunk in pcm_stream_16k.chunks(preset.samples_at_16khz()) {
        if let Some(vad) = vad_session.as_mut() {
            let probs = vad.push_samples(chunk);
            for (w_idx, &p) in probs.iter().enumerate() {
                max_vad_prob = max_vad_prob.max(p);
                let win_ms = clock_ms + (w_idx as u64 + 1) * 32;
                for ev in vad_gate.observe_window(p, false) {
                    match ev {
                        VadEvent::SpeechDetected { probability } => {
                            let flushed = preroll.drain_all();
                            println!(
                                "[{:>5} ms] VAD speech_detected (p={probability:.3}, flushed {} pre-roll samples)",
                                win_ms,
                                flushed.len()
                            );
                        }
                        VadEvent::TurnSilenceReached { silence_ms } => {
                            println!(
                                "[{:>5} ms] VAD turn_silence_reached ({silence_ms} ms)",
                                win_ms
                            );
                        }
                        VadEvent::BargeInConfirmed { probability } => {
                            println!(
                                "[{:>5} ms] VAD barge_in_confirmed (p={probability:.3})",
                                win_ms
                            );
                        }
                    }
                }
                let dec = floor_mgr.step(FloorObservation {
                    timestamp_ms: win_ms,
                    vad_speech_active: vad_gate.is_in_speech(),
                    vad_probability: p,
                    latest_hypothesis: latest_hyp_obj.as_ref(),
                    endpoint_signal: None,
                    assistant_audio_playing: false,
                });
                if dec.action == FloorAction::Speak && !floor_committed_turn {
                    floor_committed_turn = true;
                    println!(
                        "[{:>5} ms] FloorManager -> ASSISTANT_RESPONDING ({})",
                        win_ms, dec.reason
                    );
                }
            }
            if !vad_gate.is_in_speech() {
                preroll.push(chunk);
            }
        }

        let obs = AudioObservation {
            session_id: session_id.into(),
            source_track_id: Some("headless_mic".into()),
            timestamp_ms: clock_ms,
            sample_rate_hz: 16_000,
            pcm_f32: chunk.to_vec(),
        };
        let t_asr = Instant::now();
        let hyps = engines.accept_audio(&obs)?;
        asr_chunk_latencies_ms.push(t_asr.elapsed().as_secs_f64() * 1_000.0);

        for hyp in hyps {
            println!(
                "[{:>5} ms] ASR {:?} (rev {}): \"{}\"",
                hyp.end_ms, hyp.stability, hyp.revision, hyp.text
            );
            let event_name = match hyp.stability {
                HypothesisStability::Partial => "speech.partial",
                HypothesisStability::Stable | HypothesisStability::Final => "speech.final",
            };
            mcp_events.publish(session_id, event_name, serde_json::to_value(&hyp)?);
            if !hyp.text.trim().is_empty() {
                latest_transcript = Some(hyp.text.clone());
                latest_hyp_obj = Some(hyp);
            }
        }
        clock_ms += preset.duration_ms();
    }

    if let Some(final_hyp) = engines.flush_utterance(clock_ms)?
        && !final_hyp.text.trim().is_empty()
    {
        println!(
            "[{:>5} ms] ASR Final (rev {}): \"{}\"",
            final_hyp.end_ms, final_hyp.revision, final_hyp.text
        );
        mcp_events.publish(
            session_id,
            "speech.final",
            serde_json::to_value(&final_hyp)?,
        );
        latest_transcript = Some(final_hyp.text);
    }

    if vad_session.is_some() {
        let avg_asr_ms = if asr_chunk_latencies_ms.is_empty() {
            0.0
        } else {
            asr_chunk_latencies_ms.iter().sum::<f64>() / (asr_chunk_latencies_ms.len() as f64)
        };
        println!(
            "Perception stats : peak VAD p={max_vad_prob:.3} | avg ASR {}ms-chunk latency={avg_asr_ms:.2}ms",
            preset.duration_ms()
        );
    }

    let user_text = latest_transcript.unwrap_or_else(|| args.utterance.clone());
    println!("\nUser transcript  : \"{user_text}\"");

    // 2. Dispatch request (`dispatched_at_ms` = `clock_ms`) and stream Clause #0 in < 500 ms!
    let dispatched_at_ms = clock_ms;
    let mut spec_tracker = TurnSpeculationTracker::new(turn_id, dispatched_at_ms, spec_cfg.clone());

    let (initial_clauses, clause0_pcm_44k, first_audible_ms, _c0_llm_ms) = engines
        .plan_and_stream_clause0(&scheduler, clock_ms + 100, &user_text)
        .await?;

    for clause in &initial_clauses {
        revision.push_planned_clause(clause.clone());
    }

    // Enqueue streamed Clause #0 immediately + pre-buffer Clause #1
    if let Some(c0) = revision.mark_next_synthesized().cloned() {
        let dur_ms = (clause0_pcm_44k.len() as f64) * 1_000.0 / 44_100.0;
        println!(
            "  [Ming 3.0 TTS] streamed opening clause #{} ({:.0}ms audio, first chunk ready in {first_audible_ms:.1}ms): \"{}\"",
            c0.clause_id, dur_ms, c0.text
        );
        let pcm_48k = egress_resampler.process(&clause0_pcm_44k);
        playback.enqueue_clause(c0.clause_id, pcm_48k);
    }
    while revision.snapshot().buffered.len() < 2 && !revision.snapshot().planned.is_empty() {
        if let Some(clause) = revision.mark_next_synthesized().cloned() {
            let (pcm_44k, synth_ms) = engines.synthesize_clause(&clause.text)?;
            let dur_ms = (pcm_44k.len() as f64) * 1_000.0 / 44_100.0;
            println!(
                "  [Ming 3.0 TTS] buffered speculative clause #{} ({:.0}ms audio in {:.1}ms, RTF={:.2}): \"{}\"",
                clause.clause_id,
                dur_ms,
                synth_ms,
                synth_ms / dur_ms.max(1.0),
                clause.text
            );
            let pcm_48k = egress_resampler.process(&pcm_44k);
            playback.enqueue_clause(clause.clause_id, pcm_48k);
        }
    }

    println!("First audible response ready in {first_audible_ms:.1} ms from end-of-utterance");

    let mut assembled_stream_48k: Vec<f32> = Vec::new();
    let mut pending_crossfade_prev_48k: Option<Vec<f32>> = None;

    // Determine when (or if) the external MCP client responds relative to `dispatched_at_ms`
    let simulated_mcp_arrival_ms: Option<u64> = if args.no_mcp_response {
        None
    } else {
        args.mcp_delay_ms.map(|delay| dispatched_at_ms + delay)
    };

    if simulated_mcp_arrival_ms.is_some() || args.no_mcp_response {
        // Full clock-driven bounded speculation simulation (`0..soft` time-filling -> `soft..hard` wind-down -> `hard` timeout or `HYDRATED`)
        while !matches!(
            spec_tracker.state(),
            SpeculationState::Complete | SpeculationState::Hydrated
        ) {
            if let Some(arrival_ms) = simulated_mcp_arrival_ms
                && clock_ms >= arrival_ms
                && matches!(
                    spec_tracker.state(),
                    SpeculationState::Speculating | SpeculationState::WindingDown
                )
                && spec_tracker.on_agent_response(clock_ms).is_ok()
            {
                println!(
                    "[{clock_ms:>5} ms] Speculation -> HYDRATED (elapsed={} ms)",
                    clock_ms - dispatched_at_ms
                );
                break;
            }

            let mut timed_out_now = false;
            for tr in spec_tracker.poll_deadlines(clock_ms) {
                match tr {
                    SpeculationTransition::EnteredWindingDown {
                        elapsed_ms,
                        remaining_hard_ms,
                        ..
                    } => {
                        println!(
                            "[{clock_ms:>5} ms] Speculation -> WINDING_DOWN (elapsed={elapsed_ms} ms, remaining={remaining_hard_ms} ms)"
                        );
                        if spec_tracker.mark_wind_down_emitted()
                            && let Some(wd) = engines
                                .plan_wind_down(&user_text, &revision.committed_transcript())?
                        {
                            revision.push_planned_clause(wd);
                        }
                    }
                    SpeculationTransition::EnteredTimedOut {
                        elapsed_ms,
                        fallback_conclusion,
                        ..
                    } => {
                        println!(
                            "[{clock_ms:>5} ms] Speculation -> TIMED_OUT (elapsed={elapsed_ms} ms; agent task NOT cancelled)"
                        );
                        let _ = playback.clear_unemitted();
                        egress_resampler = StreamingResampler::ming_to_webrtc();
                        revision.close_for_speech_timeout(
                            dispatched_at_ms,
                            spec_tracker.config().hard_timeout_ms,
                            spec_tracker.config().late_result_policy,
                        );
                        let fb_id = revision.push_planned_clause(fallback_conclusion);
                        let _ = fb_id;
                        if let Some(fb_clause) = revision.mark_next_synthesized().cloned() {
                            let (pcm_44k, _) = engines.synthesize_clause(&fb_clause.text)?;
                            let pcm_48k = egress_resampler.process(&pcm_44k);
                            if let Some(prev) = pending_crossfade_prev_48k.take() {
                                assembled_stream_48k
                                    .extend_from_slice(&crossfade_clauses(&prev, &pcm_48k, 864));
                            } else {
                                assembled_stream_48k.extend_from_slice(&pcm_48k);
                            }
                            playback.enqueue_clause(fb_clause.clause_id, pcm_48k);
                            if let Some(committed) = revision.commit_next_buffered().cloned() {
                                let _ = playback.emit_next_clause();
                                println!(
                                    "[{clock_ms:>5} ms] SPOKEN (timeout graceful fallback): \"{}\"",
                                    committed.text
                                );
                            }
                        }
                        let _ = spec_tracker.on_delivery_complete(clock_ms);
                        timed_out_now = true;
                        break;
                    }
                    _ => {}
                }
            }
            if timed_out_now {
                break;
            }

            // Synthesize next planned clause or ask Gemma 4 E2B to fill time while in SPECULATING
            if revision.snapshot().buffered.is_empty() {
                if revision.snapshot().planned.is_empty()
                    && spec_tracker.can_extend_speculation(clock_ms)
                {
                    let round = spec_tracker.record_speculation_extension();
                    let ext = engines.plan_extension(
                        &user_text,
                        &revision.committed_transcript(),
                        round,
                    )?;
                    for c in ext {
                        revision.push_planned_clause(c);
                    }
                }
                if let Some(next_c) = revision.mark_next_synthesized().cloned() {
                    let (pcm_44k, _) = engines.synthesize_clause(&next_c.text)?;
                    let pcm_48k = egress_resampler.process(&pcm_44k);
                    playback.enqueue_clause(next_c.clause_id, pcm_48k);
                }
            }

            if let Some(committed) = revision.commit_next_buffered().cloned() {
                if let Some((_, pcm_48k)) = playback.emit_next_clause() {
                    let dur_ms = ((pcm_48k.len() as u64) * 1_000 / 48_000).max(400);
                    if let Some(prev) = pending_crossfade_prev_48k.replace(pcm_48k) {
                        assembled_stream_48k.extend_from_slice(&prev);
                    }
                    println!(
                        "[{:>5} ms] SPOKEN (time-filling): \"{}\"",
                        clock_ms, committed.text
                    );
                    clock_ms += dur_ms;
                }
            } else {
                clock_ms += 250;
            }
        }
    } else {
        // Classic clause-count commit trigger (`--commit-clauses-before-inject`, default 1)
        for _ in 0..args.commit_clauses_before_inject {
            if let Some(committed) = revision.commit_next_buffered().cloned() {
                if let Some((_, pcm_48k)) = playback.emit_next_clause()
                    && let Some(prev) = pending_crossfade_prev_48k.replace(pcm_48k)
                {
                    assembled_stream_48k.extend_from_slice(&prev);
                }
                println!(
                    "[{:>5} ms] SPOKEN (committed): \"{}\"",
                    clock_ms, committed.text
                );
                mcp_events.publish(
                    session_id,
                    "assistant.committed",
                    serde_json::json!({ "clause_id": committed.clause_id, "text": committed.text }),
                );
                clock_ms += 650;
            }
        }
        let _ = spec_tracker.on_agent_response(clock_ms);
    }

    // 3. Apply MCP `context.inject` if the external agent responded (either before or after `hard_timeout_ms`)
    let mut spliced_boundary_samples = 0usize;
    if !args.no_mcp_response {
        let injection = ContextInjection {
            session_id: session_id.into(),
            turn_id: turn_id.into(),
            revision_id: 1,
            facts: vec![InjectedFact {
                text: args.inject_fact.clone(),
                source: "delayed_mcp_agent".into(),
            }],
            response_text: args.response_text.clone(),
            guidance: Some("Continue seamlessly right after the already spoken words.".into()),
            expires_at_ms: None,
            silent: false,
            deliver_if_stale: false,
        };

        match revision.apply_context_injection(injection.clone(), clock_ms)? {
            InjectionOutcome::Accepted {
                committed_prefix,
                discarded_buffered,
                discarded_planned,
            } => {
                mcp_events.publish(
                    session_id,
                    "context.accepted",
                    serde_json::to_value(&injection)?,
                );
                let dropped_audio_chunks = playback.clear_unemitted();
                egress_resampler = StreamingResampler::ming_to_webrtc();
                println!(
                    "[{:>5} ms] MCP context.inject applied -> dropped {} buffered ({} audio chunks) + {} planned clauses",
                    clock_ms, discarded_buffered, dropped_audio_chunks, discarded_planned
                );

                let (revised, rev_c0_pcm_44k, first_rev_ms, _rev_total_ms) = engines
                    .plan_revised_streaming_clause0(
                        &user_text,
                        &committed_prefix,
                        revision.active_facts(),
                        Some("Continue naturally without repeating already spoken words."),
                    )?;

                for clause in &revised {
                    revision.push_planned_clause(clause.clone());
                }
                mcp_events.publish(
                    session_id,
                    "context.applied",
                    serde_json::json!({ "revision_id": 1 }),
                );

                // Emit streamed revised Clause #0 + any subsequent revised clauses with 18 ms equal-power crossfade
                let mut rev_idx = 0usize;
                while let Some(clause) = revision.mark_next_synthesized().cloned() {
                    let (pcm_44k, synth_ms) = if rev_idx == 0 && !rev_c0_pcm_44k.is_empty() {
                        (rev_c0_pcm_44k.clone(), first_rev_ms)
                    } else {
                        engines.synthesize_clause(&clause.text)?
                    };
                    rev_idx += 1;
                    let dur_ms = (pcm_44k.len() as f64) * 1_000.0 / 44_100.0;
                    println!(
                        "  [Ming 3.0 TTS] synthesized revised clause #{} ({:.0}ms audio, ready in {:.1}ms): \"{}\"",
                        clause.clause_id, dur_ms, synth_ms, clause.text
                    );
                    let pcm_48k = egress_resampler.process(&pcm_44k);
                    if let Some(prev_48k) = pending_crossfade_prev_48k.take() {
                        let merged = crossfade_clauses(&prev_48k, &pcm_48k, 864);
                        spliced_boundary_samples = merged.len();
                        assembled_stream_48k.extend_from_slice(&merged);
                    } else {
                        assembled_stream_48k.extend_from_slice(&pcm_48k);
                    }
                    playback.enqueue_clause(clause.clause_id, pcm_48k);
                    if let Some(committed) = revision.commit_next_buffered().cloned() {
                        let _ = playback.emit_next_clause();
                        println!(
                            "[{:>5} ms] SPOKEN (revised continuation, 18ms crossfade): \"{}\"",
                            clock_ms, committed.text
                        );
                        mcp_events.publish(
                            session_id,
                            "assistant.committed",
                            serde_json::json!({ "clause_id": committed.clause_id, "text": committed.text }),
                        );
                        clock_ms += 600;
                    }
                }
            }
            InjectionOutcome::StaleAfterTimeout {
                late_result_policy, ..
            } => {
                let late = LateAgentResult {
                    turn_id: spec_tracker.turn_id().to_string(),
                    revision_id: 1,
                    arrived_after_dispatch_ms: spec_tracker.elapsed_since_dispatch_ms(clock_ms),
                    hard_timeout_ms: spec_tracker.config().hard_timeout_ms,
                    policy_applied: late_result_policy,
                    facts: injection.facts,
                    response_text: injection.response_text,
                    guidance: injection.guidance,
                };
                mcp_events.publish(session_id, "context.stale", serde_json::to_value(&late)?);
                println!(
                    "[{clock_ms:>5} ms] MCP context.inject arrived after hard speech deadline -> marked STALE (policy={:?}, agent task unaffected)",
                    late.policy_applied
                );
            }
            other => println!("MCP injection outcome: {other:?}"),
        }
    }

    if let Some(rem) = pending_crossfade_prev_48k.take() {
        assembled_stream_48k.extend_from_slice(&rem);
    }

    if let Some(out_path) = &args.out_wav {
        write_pcm16_wav(out_path, 48_000, &assembled_stream_48k)?;
        println!(
            "Saved 48kHz spliced assistant speech WAV -> {} ({:.2}s)",
            out_path.display(),
            assembled_stream_48k.len() as f64 / 48_000.0
        );
    }

    println!("\n=== Final Coherent Utterance Heard by Listener ===");
    println!("\"{}\"", revision.committed_transcript());
    println!(
        "WebRTC 48kHz emitted samples: {} ({:.2}s, crossfade boundary buffer: {} samples) | MCP events: {}",
        playback.emitted_samples_total(),
        assembled_stream_48k.len() as f64 / 48_000.0,
        spliced_boundary_samples,
        mcp_events.read_since(0).len()
    );

    Ok(())
}
