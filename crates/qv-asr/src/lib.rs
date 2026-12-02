pub mod frontend;
#[cfg(target_os = "macos")]
pub mod model;
#[cfg(target_os = "macos")]
pub mod session;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};
use qv_audio::AsrChunkPreset;
use qv_core::{AsrSession, AudioObservation, HypothesisStability, SpeechHypothesis};
use sha2::{Digest, Sha256};

#[cfg(target_os = "macos")]
pub use model::NemotronModel;
#[cfg(target_os = "macos")]
pub use session::{NemotronAsrSession, detokenize_spm};

/// Locked MVP artifact metadata from Design Doc §4.1.
pub const NEMOTRON_GGUF_FILENAME: &str = "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf";
pub const NEMOTRON_GGUF_SHA256: &str =
    "3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1";
pub const NEMOTRON_WEIGHT_LICENSE: &str = "OpenMDW-1.1";

#[derive(Debug, Clone)]
pub struct NemotronConfig {
    pub chunk_preset: AsrChunkPreset,
    /// MVP starts with explicit `en-US` to avoid language-ID overhead during baseline benchmarks.
    pub language: String,
}

impl Default for NemotronConfig {
    fn default() -> Self {
        Self {
            chunk_preset: AsrChunkPreset::Ms160,
            language: "en-US".to_string(),
        }
    }
}

/// Verifies that the local Nemotron Q8_0 GGUF matches the locked SHA-256 checksum.
pub fn verify_pinned_nemotron_artifact(path: &Path) -> Result<()> {
    let file = File::open(path)
        .with_context(|| format!("missing Nemotron GGUF at {}", path.display()))?;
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
    if actual != NEMOTRON_GGUF_SHA256 {
        bail!(
            "Nemotron Q8_0 GGUF SHA-256 mismatch at {}: expected {}, got {}",
            path.display(),
            NEMOTRON_GGUF_SHA256,
            actual
        );
    }
    Ok(())
}

/// Deterministic scripted ASR session used by pure-Rust unit tests when GPU weights are absent.
pub struct ScriptedAsrSession {
    utterance_id: String,
    scripted_tokens: Vec<String>,
    cursor: usize,
    revision: u64,
    started_ms: Option<u64>,
    config: NemotronConfig,
}

impl ScriptedAsrSession {
    pub fn new(utterance_text: &str, config: NemotronConfig) -> Self {
        let scripted_tokens = utterance_text
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect();
        Self {
            utterance_id: "utt_001".to_string(),
            scripted_tokens,
            cursor: 0,
            revision: 0,
            started_ms: None,
            config,
        }
    }

    pub fn config(&self) -> &NemotronConfig {
        &self.config
    }
}

impl AsrSession for ScriptedAsrSession {
    fn accept_audio(&mut self, obs: &AudioObservation) -> Result<Vec<SpeechHypothesis>, String> {
        let start = *self.started_ms.get_or_insert(obs.timestamp_ms);
        if self.cursor >= self.scripted_tokens.len() {
            return Ok(Vec::new());
        }
        self.cursor += 1;
        self.revision += 1;
        let text = self.scripted_tokens[..self.cursor].join(" ");
        let stability = if self.cursor >= self.scripted_tokens.len() {
            HypothesisStability::Stable
        } else {
            HypothesisStability::Partial
        };
        Ok(vec![SpeechHypothesis {
            session_id: obs.session_id.clone(),
            utterance_id: self.utterance_id.clone(),
            speaker_id: None,
            revision: self.revision,
            start_ms: start,
            end_ms: obs.timestamp_ms + self.config.chunk_preset.duration_ms(),
            text,
            stability,
            overlap: false,
        }])
    }

    fn flush_utterance(&mut self, timestamp_ms: u64) -> Result<Option<SpeechHypothesis>, String> {
        if self.scripted_tokens.is_empty() {
            return Ok(None);
        }
        self.revision += 1;
        Ok(Some(SpeechHypothesis {
            session_id: "session_001".to_string(),
            utterance_id: self.utterance_id.clone(),
            speaker_id: None,
            revision: self.revision,
            start_ms: self.started_ms.unwrap_or(0),
            end_ms: timestamp_ms,
            text: self.scripted_tokens.join(" "),
            stability: HypothesisStability::Final,
            overlap: false,
        }))
    }

    fn reset_cache(&mut self) {
        self.cursor = 0;
        self.started_ms = None;
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    use qv_kernels::backends::metal::MetalBackend;

    use super::*;

    fn cached_nemotron_path() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let p = PathBuf::from(home)
            .join("Library/Caches/quixivoice/models/nemotron-3.5-asr-streaming-0.6b-q8_0")
            .join(NEMOTRON_GGUF_FILENAME);
        p.exists().then_some(p)
    }

    #[test]
    fn nemotron_metal_streaming_transcribes_english_speech() {
        let Some(gguf_path) = cached_nemotron_path() else {
            eprintln!("skipping GPU ASR test: Nemotron GGUF not cached");
            return;
        };

        let t0 = Instant::now();
        let backend = MetalBackend::new().expect("MetalBackend::new");
        let model = NemotronModel::load(backend, &gguf_path).expect("NemotronModel::load");
        assert!(model.is_zero_copy(), "expected zero-copy GGUF binding");
        eprintln!("Loaded Nemotron 3.5 0.6B Q8_0 in {:.2?}", t0.elapsed());

        let mut session = NemotronAsrSession::new(
            model,
            NemotronConfig {
                chunk_preset: AsrChunkPreset::Ms160,
                language: "en-US".to_string(),
            },
        )
        .expect("NemotronAsrSession::new");

        // 1. Verify silence emits blank tokens cleanly with fast GPU chunk latency
        let silence_chunk = vec![0.0f32; 2_560]; // 160 ms @ 16 kHz
        for step in 0..4u64 {
            let t_chunk = Instant::now();
            let hyps = session
                .accept_audio(&AudioObservation {
                    session_id: "test_silence".to_string(),
                    source_track_id: None,
                    timestamp_ms: step * 160,
                    sample_rate_hz: 16_000,
                    pcm_f32: silence_chunk.clone(),
                })
                .expect("accept_audio on silence");
            eprintln!(
                "Silence chunk {step} processed in {:.2?} (hyps={})",
                t_chunk.elapsed(),
                hyps.len()
            );
            assert!(hyps.is_empty(), "expected no speech tokens on pure silence");
        }
        session.reset_cache();

        // 2. Synthesize a clean 16 kHz mono English WAV via macOS `/usr/bin/say` if available
        let tmp_wav = std::env::temp_dir().join(format!(
            "qv_asr_test_{}.wav",
            std::process::id()
        ));
        let say_ok = Command::new("/usr/bin/say")
            .args([
                "-o",
                tmp_wav.to_str().unwrap(),
                "--data-format=LEI16@16000",
                "Hello world, check the status of flight forty two please.",
            ])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        if !say_ok || !tmp_wav.exists() {
            eprintln!("skipping `/usr/bin/say` live speech check (say unavailable)");
            return;
        }

        let wav_bytes = std::fs::read(&tmp_wav).expect("read temp wav");
        let _ = std::fs::remove_file(&tmp_wav);
        let pcm_16k = parse_pcm16le_wav_data(&wav_bytes);
        assert!(pcm_16k.len() > 8_000, "unexpectedly short WAV");

        let chunk_samples = 2_560usize; // 160 ms streaming chunks
        let mut chunk_latencies_ms = Vec::new();
        let mut ts_ms = 0u64;
        for chunk in pcm_16k.chunks(chunk_samples) {
            let tc = Instant::now();
            let hyps = session
                .accept_audio(&AudioObservation {
                    session_id: "test_speech".to_string(),
                    source_track_id: None,
                    timestamp_ms: ts_ms,
                    sample_rate_hz: 16_000,
                    pcm_f32: chunk.to_vec(),
                })
                .expect("accept_audio on speech");
            chunk_latencies_ms.push(tc.elapsed().as_secs_f64() * 1_000.0);
            for h in &hyps {
                eprintln!("[partial r={}] {}", h.revision, h.text);
            }
            ts_ms += 160;
        }

        let final_hyp = session
            .flush_utterance(ts_ms)
            .expect("flush_utterance")
            .expect("expected non-empty final transcript");
        let avg_ms = chunk_latencies_ms.iter().sum::<f64>() / (chunk_latencies_ms.len() as f64);
        eprintln!(
            "Final Nemotron transcript: `{}` (avg 160ms-chunk GPU latency: {:.2} ms)",
            final_hyp.text, avg_ms
        );

        let lower = final_hyp.text.to_ascii_lowercase();
        assert!(
            lower.contains("hello") || lower.contains("flight") || lower.contains("status"),
            "unexpected transcript: `{}`",
            final_hyp.text
        );
    }

    fn parse_pcm16le_wav_data(wav: &[u8]) -> Vec<f32> {
        // Locate the RIFF `data` chunk cleanly even if `afinfo`/`FLLR` chunks precede `data`.
        let mut pos = 12usize;
        while pos + 8 <= wav.len() {
            let id = &wav[pos..pos + 4];
            let sz = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]])
                as usize;
            let body = pos + 8;
            if id == b"data" && body + sz <= wav.len() {
                return wav[body..body + sz]
                    .chunks_exact(2)
                    .map(|b| (i16::from_le_bytes([b[0], b[1]]) as f32) / 32_768.0)
                    .collect();
            }
            pos = body + ((sz + 1) & !1);
        }
        panic!("no `data` chunk found in WAV");
    }
}
