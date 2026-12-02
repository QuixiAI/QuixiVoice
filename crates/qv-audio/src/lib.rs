pub mod dsp;
pub mod preroll;
pub mod vad;

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

pub use dsp::{StreamingResampler, crossfade_clauses};
pub use preroll::PreRollBuffer;
pub use vad::{SileroVadModel, SileroVadSession, VadEvent, VadGate, VadGateConfig};

/// Locked Silero VAD v5 safetensors parameters (`idle-intelligence/silero-vad-v5-safetensors`).
pub const SILERO_VAD_SAFETENSORS_FILENAME: &str = "silero-vad-v5.safetensors";
pub const SILERO_VAD_SAFETENSORS_SHA256: &str =
    "6672fa92efad727b2124df0da8fe9021c589b66416f8d07d4eb07f086d92dcd0";
pub const SILERO_VAD_SAMPLE_RATE_HZ: u32 = 16_000;
/// 32 ms window at 16 kHz (5 windows = 160 ms baseline ASR chunk).
pub const SILERO_VAD_WINDOW_SAMPLES: usize = 512;
pub const SILERO_VAD_CONTEXT_SAMPLES: usize = 64;
pub const SILERO_VAD_START_THRESHOLD: f32 = 0.50;
pub const SILERO_VAD_END_THRESHOLD: f32 = 0.20;

/// Supported streaming ASR chunk sizes documented on the Nemotron 3.5 model card (§4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsrChunkPreset {
    /// `[56, 0]` lookahead configuration (80 ms).
    Ms80,
    /// `[56, 1]` lookahead configuration (160 ms, MVP baseline).
    Ms160,
    /// `[56, 3]` lookahead configuration (320 ms).
    Ms320,
}

impl AsrChunkPreset {
    pub fn from_ms(ms: u32) -> Option<Self> {
        match ms {
            80 => Some(Self::Ms80),
            160 => Some(Self::Ms160),
            320 => Some(Self::Ms320),
            _ => None,
        }
    }

    pub const fn duration_ms(self) -> u64 {
        match self {
            Self::Ms80 => 80,
            Self::Ms160 => 160,
            Self::Ms320 => 320,
        }
    }

    pub const fn attention_context(self) -> (u32, u32) {
        match self {
            Self::Ms80 => (56, 0),
            Self::Ms160 => (56, 1),
            Self::Ms320 => (56, 3),
        }
    }

    pub const fn samples_at_16khz(self) -> usize {
        match self {
            Self::Ms80 => 1_280,
            Self::Ms160 => 2_560,
            Self::Ms320 => 5_120,
        }
    }
}

/// Tracks queued vs emitted audio clauses at the local transport frontier (§5.4 / §5.5).
#[derive(Debug, Default)]
pub struct PlaybackQueue {
    queued_clauses: VecDeque<(u64, Vec<f32>)>,
    emitted_samples_total: u64,
}

impl PlaybackQueue {
    pub fn enqueue_clause(&mut self, clause_id: u64, pcm: Vec<f32>) {
        self.queued_clauses.push_back((clause_id, pcm));
    }

    pub fn emit_next_clause(&mut self) -> Option<(u64, Vec<f32>)> {
        let item = self.queued_clauses.pop_front()?;
        self.emitted_samples_total += item.1.len() as u64;
        Some(item)
    }

    pub fn clear_unemitted(&mut self) -> usize {
        let count = self.queued_clauses.len();
        self.queued_clauses.clear();
        count
    }

    pub fn emitted_samples_total(&self) -> u64 {
        self.emitted_samples_total
    }

    pub fn queued_clause_count(&self) -> usize {
        self.queued_clauses.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preroll_retains_latest_tail_and_drains_in_order() {
        let mut preroll = PreRollBuffer::new(6);
        preroll.push(&[1.0, 2.0, 3.0, 4.0]);
        preroll.push(&[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(preroll.len(), 6);
        assert_eq!(preroll.drain_all(), vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert!(preroll.is_empty());
    }

    #[test]
    fn resampler_44k1_to_48k_preserves_expected_ratio() {
        let mut rs = StreamingResampler::ming_to_webrtc();
        let one_sec_44k1 = vec![0.25f32; 44_100];
        let out = rs.process(&one_sec_44k1);
        // Within a few priming samples of 48,000
        assert!((47_990..=48_005).contains(&out.len()), "got {}", out.len());
    }

    #[test]
    fn vad_gate_confirms_barge_in_only_after_streak() {
        let mut gate = VadGate::new(VadGateConfig {
            barge_in_confirm_windows: 3,
            turn_end_silence_ms: 96,
            ..VadGateConfig::default()
        });
        // Single noisy spike while assistant speaks must NOT cancel playback
        assert!(gate.observe_window(0.85, true).iter().all(|e| !matches!(e, VadEvent::BargeInConfirmed { .. })));
        assert!(gate.observe_window(0.10, true).is_empty());

        // Three sustained speech windows while assistant speaks -> BargeInConfirmed
        let _ = gate.observe_window(0.80, true);
        let _ = gate.observe_window(0.82, true);
        let evs = gate.observe_window(0.90, true);
        assert!(evs.iter().any(|e| matches!(e, VadEvent::BargeInConfirmed { .. })));
    }

    #[test]
    fn crossfade_splices_smoothly_without_length_gain() {
        let a = vec![1.0f32; 100];
        let b = vec![1.0f32; 100];
        let merged = crossfade_clauses(&a, &b, 20);
        assert_eq!(merged.len(), 180);
    }
}
