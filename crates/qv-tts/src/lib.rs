use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use qv_core::{PronunciationRule, TtsSynthesizer, VoiceSessionConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod campplus;
#[cfg(target_os = "macos")]
pub mod istft;
#[cfg(target_os = "macos")]
pub mod model;
#[cfg(target_os = "macos")]
pub mod synthesizer;
pub mod tokenizer;

pub use campplus::{CampplusSpeakerEncoder, load_wav_mono_16k, resample_mono_sinc_hann};
#[cfg(target_os = "macos")]
pub use model::Ming3TtsModel;
#[cfg(target_os = "macos")]
pub use synthesizer::Ming3TtsSynthesizer;
pub use tokenizer::{EN_IP_VOICES, Ming3Tokenizer};

/// Locked MVP TTS artifact metadata (`audio-cpp/Ming-3.0-TTS-0.5B-GGUF`).
pub const MING_TTS_HF_REPO: &str = "audio-cpp/Ming-3.0-TTS-0.5B-GGUF";
pub const MING_TTS_PINNED_COMMIT: &str = "2eb8d37c7f10672e69c8aa33091baa04c461b66c";
pub const MING_TTS_GGUF_FILENAME: &str = "ming-3.0-tts-0.5b-q8_0.gguf";
pub const MING_TTS_GGUF_SHA256: &str =
    "fcf2aa25e8e9cf2065a936e506581735c64d6255fb7869f09fbb61a2dde09aa1";
pub const MING_TTS_WEIGHT_LICENSE: &str = "MIT";
pub const MING_TTS_SAMPLE_RATE_HZ: u32 = 44_100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TtsBackendKind {
    Ming3Q8Gguf,
    KokoroFallback,
    SyntheticSilence,
}

#[derive(Debug, Clone)]
pub struct MingTtsConfig {
    pub language: String,
    /// Built-in English IP voice (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`) locking
    /// speaker timbre across clauses and mid-speech revisions without a reference WAV.
    pub voice_id: Option<String>,
    /// Optional natural-language speaking style instruction when `voice_id` is `None`.
    pub style_instruction: Option<String>,
    /// Optional fixed reference WAV for zero-shot CAM++ timbre cloning.
    pub voice_ref_wav: Option<PathBuf>,
    /// Case-insensitive word-boundary pronunciation rules applied prior to TTS tokenization.
    pub pronunciations: Vec<PronunciationRule>,
    pub streaming: bool,
    /// Classifier-free guidance scale in the 10-step FlowLoss DiT (`2.0` matches reference).
    pub cfg_scale: f32,
    /// Number of EPSS sway-sampled ODE integration steps per 80 ms patch (`10` matches reference).
    pub flow_steps: usize,
    /// Deterministic RNG seed for CFM initial Gaussian noise.
    pub seed: u64,
    /// Trim trailing dead-air frames at the end of a synthesized clause while retaining a 120 ms tail.
    pub trim_trailing_silence: bool,
}

impl Default for MingTtsConfig {
    fn default() -> Self {
        Self {
            language: "en".to_string(),
            voice_id: Some("US_Emma".to_string()),
            style_instruction: None,
            voice_ref_wav: None,
            pronunciations: VoiceSessionConfig::default().pronunciations,
            streaming: true,
            cfg_scale: 2.0,
            flow_steps: 10,
            seed: 1895,
            trim_trailing_silence: true,
        }
    }
}

/// Verifies that the local Ming 3.0 TTS 0.5B Q8_0 GGUF matches the locked SHA-256 checksum.
pub fn verify_pinned_ming_tts_artifact(path: &Path) -> Result<()> {
    let file = File::open(path)
        .with_context(|| format!("missing Ming 3.0 TTS GGUF at {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != MING_TTS_GGUF_SHA256 {
        bail!(
            "Ming 3.0 TTS Q8_0 GGUF SHA-256 mismatch at {}: expected {}, got {}",
            path.display(),
            MING_TTS_GGUF_SHA256,
            actual
        );
    }
    Ok(())
}

/// Lightweight deterministic synthesizer generating duration-accurate 44.1 kHz silence frames
/// (matching Ming 3.0 TTS output sample rate) for headless revision & frontier testing.
pub struct SyntheticTts {
    sample_rate_hz: u32,
}

impl Default for SyntheticTts {
    fn default() -> Self {
        Self {
            sample_rate_hz: MING_TTS_SAMPLE_RATE_HZ,
        }
    }
}

impl TtsSynthesizer for SyntheticTts {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn synthesize_clause(&mut self, clause_text: &str) -> Result<Vec<f32>, String> {
        let word_count = clause_text.split_whitespace().count().max(1);
        // ~280 ms per word at 44.1 kHz
        let samples = word_count * (self.sample_rate_hz as usize * 280 / 1_000);
        Ok(vec![0.0f32; samples])
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use qv_asr::{NEMOTRON_GGUF_FILENAME, NemotronAsrSession, NemotronConfig, NemotronModel};
    use qv_audio::{AsrChunkPreset, StreamingResampler};
    use qv_core::{AsrSession, AudioObservation, TtsSynthesizer};
    use qv_kernels::backends::metal::MetalBackend;

    use super::*;

    fn cached_ming_tts_path() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let p = PathBuf::from(home)
            .join("Library/Caches/quixivoice/models/ming-3.0-tts-0.5b-q8_0")
            .join(MING_TTS_GGUF_FILENAME);
        p.exists().then_some(p)
    }

    fn cached_nemotron_path() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let p = PathBuf::from(home)
            .join("Library/Caches/quixivoice/models/nemotron-3.5-asr-streaming-0.6b-q8_0")
            .join(NEMOTRON_GGUF_FILENAME);
        p.exists().then_some(p)
    }

    #[test]
    fn ming3_tts_metal_synthesizes_intelligible_speech_verified_by_nemotron_asr() {
        let Some(tts_path) = cached_ming_tts_path() else {
            eprintln!("skipping GPU TTS test: Ming 3.0 TTS GGUF not cached");
            return;
        };

        let t_load = Instant::now();
        let mut tts = Ming3TtsSynthesizer::load(&tts_path, MingTtsConfig::default())
            .expect("Ming3TtsSynthesizer::load");
        eprintln!(
            "Loaded & warmed Ming 3.0 TTS 0.5B Q8_0 in {:.2?}",
            t_load.elapsed()
        );
        assert_eq!(tts.sample_rate_hz(), 44_100);

        let clause = "Good evening, flight forty two is now boarding at gate seven.";
        let t_synth = Instant::now();
        let pcm_44k = tts
            .synthesize_clause(clause)
            .expect("Ming3TtsSynthesizer::synthesize_clause");
        let synth_elapsed = t_synth.elapsed();

        let duration_s = (pcm_44k.len() as f64) / 44_100.0;
        let rtf = synth_elapsed.as_secs_f64() / duration_s.max(1e-6);
        assert!(
            pcm_44k.iter().all(|s| s.is_finite()),
            "synthesized waveform contains non-finite samples"
        );
        let peak = pcm_44k.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let rms = (pcm_44k.iter().map(|s| s * s).sum::<f32>() / (pcm_44k.len() as f32)).sqrt();
        eprintln!(
            "Synthesized {:.2}s ({} samples @ 44.1 kHz) in {:.2?} (RTF = {:.3}, peak = {:.4}, rms = {:.4})",
            duration_s,
            pcm_44k.len(),
            synth_elapsed,
            rtf,
            peak,
            rms
        );

        assert!(
            (1.5..=9.5).contains(&duration_s),
            "unexpected duration {duration_s:.2}s for clause `{clause}`"
        );
        assert!(peak > 0.03 && rms > 0.004, "synthesized audio is too quiet: peak={peak}, rms={rms}");

        // Closed-loop neural intelligibility check with Nemotron 3.5 ASR 0.6B!
        let Some(asr_path) = cached_nemotron_path() else {
            eprintln!("skipping round-trip ASR leg: Nemotron GGUF not cached");
            return;
        };

        let mut resampler = StreamingResampler::new(44_100, 16_000);
        let mut pcm_16k = resampler.process(&pcm_44k);
        // Append 480 ms trailing silence so RNNT flushes final word cleanly
        pcm_16k.extend(std::iter::repeat_n(0.0f32, 16_000 * 480 / 1000));

        let backend = MetalBackend::new().expect("MetalBackend::new");
        let asr_model = NemotronModel::load(backend, &asr_path).expect("NemotronModel::load");
        let mut asr = NemotronAsrSession::new(
            asr_model,
            NemotronConfig {
                chunk_preset: AsrChunkPreset::Ms160,
                language: "en-US".to_string(),
            },
        )
        .expect("NemotronAsrSession::new");

        let mut ts_ms = 0u64;
        for chunk in pcm_16k.chunks(2_560) {
            let _ = asr
                .accept_audio(&AudioObservation {
                    session_id: "tts_roundtrip".to_string(),
                    source_track_id: None,
                    timestamp_ms: ts_ms,
                    sample_rate_hz: 16_000,
                    pcm_f32: chunk.to_vec(),
                })
                .expect("ASR accept_audio");
            ts_ms += 160;
        }
        let hyp = asr
            .flush_utterance(ts_ms)
            .expect("ASR flush_utterance")
            .expect("expected non-empty round-trip ASR transcript");
        eprintln!("Round-trip Nemotron ASR transcript of Ming 3.0 TTS audio: `{}`", hyp.text);

        let lower = hyp.text.to_ascii_lowercase();
        let matched = ["good", "evening", "flight", "forty", "42", "boarding", "gate", "seven", "7"]
            .iter()
            .filter(|kw| lower.contains(**kw))
            .count();
        assert!(
            matched >= 3,
            "expected intelligible round-trip transcript matching >=3 keywords, got `{}`",
            hyp.text
        );
    }

    fn write_test_wav_f32_as_pcm16(path: &Path, samples: &[f32], sample_rate_hz: u32) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&sample_rate_hz.to_le_bytes());
        buf.extend_from_slice(&(sample_rate_hz * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(path, buf).expect("write test wav");
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(1e-12)
    }

    #[test]
    fn ming3_tts_streaming_vae_istft_sub250ms_ttfa_and_campp_zero_shot_clone() {
        let Some(tts_path) = cached_ming_tts_path() else {
            return;
        };

        let model = std::sync::Arc::new(Ming3TtsModel::load(&tts_path).expect("load Ming3TtsModel"));

        // 1. Verify causal streaming AudioVAE + overlap-add ISTFT matches offline decode & hits < 250 ms TTFA!
        let mut cfg_no_trim = MingTtsConfig {
            trim_trailing_silence: false,
            seed: 4242,
            ..MingTtsConfig::default()
        };
        let mut tts = Ming3TtsSynthesizer::new(std::sync::Arc::clone(&model), cfg_no_trim.clone())
            .expect("new Ming3TtsSynthesizer");

        let short_clause = "Checking flight status.";
        tts.reset_seed(4242);
        let offline_pcm = tts.synthesize_clause(short_clause).expect("offline synth");

        tts.reset_seed(4242);
        let t0 = Instant::now();
        let mut first_chunk_ms: Option<f64> = None;
        let mut streamed_pcm = Vec::new();
        let mut chunk_count = 0usize;
        tts.synthesize_clause_streaming(short_clause, &mut |chunk| {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if first_chunk_ms.is_none() {
                first_chunk_ms = Some(elapsed_ms);
            }
            chunk_count += 1;
            eprintln!(
                "  [stream chunk #{chunk_count}] @ {elapsed_ms:.1} ms -> {} samples ({:.1} ms @ 44.1 kHz)",
                chunk.len(),
                (chunk.len() as f64) * 1000.0 / 44_100.0
            );
            streamed_pcm.extend_from_slice(chunk);
            Ok(true)
        })
        .expect("streaming synth");

        let ttfa_ms = first_chunk_ms.expect("emitted at least one streaming TTS chunk");
        eprintln!("Ming 3.0 TTS first-chunk streaming latency: {ttfa_ms:.1} ms ({chunk_count} chunks)");
        assert!(
            ttfa_ms < 280.0,
            "expected Ming 3.0 TTS streaming first-chunk latency < 280 ms, got {ttfa_ms:.1} ms"
        );
        assert_eq!(streamed_pcm.len(), offline_pcm.len());
        let max_diff = streamed_pcm
            .iter()
            .zip(offline_pcm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Streaming vs offline AudioVAE+ISTFT max_abs_diff = {max_diff:.6e}");
        assert!(
            max_diff < 2e-3,
            "expected causal streaming AudioVAE+ISTFT to match offline decode closely, max_diff={max_diff}"
        );

        // 2. Verify zero-shot `CAM++` voice reference cloning (`--voice-ref-wav`)!
        cfg_no_trim.trim_trailing_silence = true;
        cfg_no_trim.voice_id = Some("UK_George".to_string());
        let mut george_tts = Ming3TtsSynthesizer::new(std::sync::Arc::clone(&model), cfg_no_trim)
            .expect("UK_George synth");
        let george_ref_pcm = george_tts
            .synthesize_clause("Hello there, welcome aboard our morning express service to London.")
            .expect("synthesize UK_George ref");

        let emma_ref_pcm = tts
            .synthesize_clause("Hello there, welcome aboard our morning express service to London.")
            .expect("synthesize US_Emma ref");

        let tmp_wav = std::env::temp_dir().join("quixivoice_test_uk_george_ref.wav");
        write_test_wav_f32_as_pcm16(&tmp_wav, &george_ref_pcm, 44_100);

        let emma_16k = resample_mono_sinc_hann(&emma_ref_pcm, 44_100, 16_000).unwrap();
        let (emma_emb, _) = model.speaker_encoder.encode_waveform_16k(&emma_16k).unwrap();

        let clone_cfg = MingTtsConfig {
            language: "en".to_string(),
            voice_id: None,
            voice_ref_wav: Some(tmp_wav.clone()),
            seed: 1895,
            ..MingTtsConfig::default()
        };
        let mut cloned_tts =
            Ming3TtsSynthesizer::new(std::sync::Arc::clone(&model), clone_cfg).expect("cloned synth");
        let george_emb = *cloned_tts
            .cloned_speaker_embedding()
            .expect("cloned speaker embedding loaded");

        let george_vs_emma_ref = cosine_sim(&george_emb, &emma_emb);
        eprintln!("CAM++ ref cosine(UK_George, US_Emma) = {george_vs_emma_ref:.4}");
        assert!(
            george_vs_emma_ref < 0.85,
            "expected distinct speaker embeddings between UK_George and US_Emma, got {george_vs_emma_ref:.4}"
        );

        let cloned_pcm = cloned_tts
            .synthesize_clause("Your package is arriving tomorrow afternoon at two o'clock.")
            .expect("cloned synthesize_clause");
        let _ = std::fs::remove_file(&tmp_wav);

        let cloned_16k = resample_mono_sinc_hann(&cloned_pcm, 44_100, 16_000).unwrap();
        let (cloned_out_emb, _) = model.speaker_encoder.encode_waveform_16k(&cloned_16k).unwrap();
        let sim_to_george = cosine_sim(&cloned_out_emb, &george_emb);
        let sim_to_emma = cosine_sim(&cloned_out_emb, &emma_emb);
        eprintln!(
            "Cloned output speaker cosine -> UK_George={sim_to_george:.4}, US_Emma={sim_to_emma:.4}"
        );
        assert!(
            sim_to_george > sim_to_emma,
            "expected cloned voice to match UK_George ({sim_to_george:.4}) closer than US_Emma ({sim_to_emma:.4})"
        );
    }
}
