use serde::{Deserialize, Serialize};

use crate::events::{
    AudioObservation, EndOfUtterance, FloorAction, FloorDecision, FloorState, SpeechHypothesis,
    UtteranceId,
};
use crate::traits::EndpointDetector;

/// Tunable turn-taking and barge-in parameters for [`FloorManager`] (Design Doc §3.2 & §13 Stage 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloorConfig {
    /// Minimum trailing silence once user speech was active before entering `EndCandidate`.
    pub silence_candidate_ms: u64,
    /// Trailing silence required to commit turn handoff (`Speak`) when no semantic `<EOU>` fired earlier.
    pub silence_commit_ms: u64,
    /// Faster turn handoff when ASR ends on terminal punctuation (`.`, `?`, `!`) or semantic `<EOU>`.
    pub semantic_eou_commit_ms: u64,
    /// Confirmed consecutive user voice duration while `AssistantResponding` required to yield (`< 250 ms`).
    pub barge_in_confirm_ms: u64,
    /// Cooldown duration in `Yielding` before transitioning cleanly to `UserActive` / `Listening`.
    pub yield_hold_ms: u64,
}

impl Default for FloorConfig {
    fn default() -> Self {
        Self {
            silence_candidate_ms: 160,
            silence_commit_ms: 420,
            semantic_eou_commit_ms: 180,
            barge_in_confirm_ms: 120,
            yield_hold_ms: 80,
        }
    }
}

/// Per-frame turn-taking evidence fed into [`FloorManager::step`].
#[derive(Debug, Clone)]
pub struct FloorObservation<'a> {
    pub timestamp_ms: u64,
    pub vad_speech_active: bool,
    pub vad_probability: f32,
    pub latest_hypothesis: Option<&'a SpeechHypothesis>,
    pub endpoint_signal: Option<&'a EndOfUtterance>,
    pub assistant_audio_playing: bool,
}

/// Stage 2 explicit conversational floor state machine (`LISTENING -> USER_ACTIVE -> END_CANDIDATE -> ASSISTANT_RESPONDING -> YIELDING`).
#[derive(Debug, Clone)]
pub struct FloorManager {
    config: FloorConfig,
    state: FloorState,
    speech_onset_ms: Option<u64>,
    silence_onset_ms: Option<u64>,
    overlap_speech_onset_ms: Option<u64>,
    yield_entered_ms: Option<u64>,
    has_nonempty_transcript: bool,
    has_terminal_punct_or_eou: bool,
}

impl FloorManager {
    pub fn new(config: FloorConfig) -> Self {
        Self {
            config,
            state: FloorState::Listening,
            speech_onset_ms: None,
            silence_onset_ms: None,
            overlap_speech_onset_ms: None,
            yield_entered_ms: None,
            has_nonempty_transcript: false,
            has_terminal_punct_or_eou: false,
        }
    }

    pub fn state(&self) -> FloorState {
        self.state
    }

    pub fn config(&self) -> &FloorConfig {
        &self.config
    }

    /// Explicitly marks that assistant response playback has started (`ASSISTANT_RESPONDING`).
    pub fn notify_assistant_speaking(&mut self, now_ms: u64) {
        self.state = FloorState::AssistantResponding;
        self.speech_onset_ms = None;
        self.silence_onset_ms = None;
        self.overlap_speech_onset_ms = None;
        self.yield_entered_ms = None;
        self.has_nonempty_transcript = false;
        self.has_terminal_punct_or_eou = false;
        let _ = now_ms;
    }

    /// Explicitly marks that assistant response playback finished naturally (`LISTENING`).
    pub fn notify_assistant_finished(&mut self) {
        if self.state == FloorState::AssistantResponding {
            self.state = FloorState::Listening;
            self.overlap_speech_onset_ms = None;
        }
    }

    /// Explicitly forces an immediate yield (e.g. via MCP `speech.interrupt`).
    pub fn force_yield(&mut self, now_ms: u64, reason: impl Into<String>) -> FloorDecision {
        self.state = FloorState::Yielding;
        self.yield_entered_ms = Some(now_ms);
        self.overlap_speech_onset_ms = None;
        FloorDecision {
            action: FloorAction::Interrupt,
            reason: reason.into(),
        }
    }

    /// Advances the conversational floor state machine and returns the resulting [`FloorDecision`].
    pub fn step(&mut self, obs: FloorObservation<'_>) -> FloorDecision {
        if let Some(hyp) = obs.latest_hypothesis {
            let trimmed = hyp.text.trim();
            if !trimmed.is_empty() {
                self.has_nonempty_transcript = true;
                if trimmed.ends_with('.') || trimmed.ends_with('?') || trimmed.ends_with('!') {
                    self.has_terminal_punct_or_eou = true;
                }
            }
        }
        if obs.endpoint_signal.is_some() {
            self.has_terminal_punct_or_eou = true;
        }

        match self.state {
            FloorState::Listening => {
                if obs.vad_speech_active {
                    self.state = FloorState::UserActive;
                    self.speech_onset_ms = Some(obs.timestamp_ms);
                    self.silence_onset_ms = None;
                    FloorDecision {
                        action: FloorAction::Wait,
                        reason: "user_speech_onset".to_string(),
                    }
                } else {
                    FloorDecision {
                        action: FloorAction::Listen,
                        reason: "idle_listening".to_string(),
                    }
                }
            }

            FloorState::UserActive => {
                if obs.vad_speech_active {
                    self.silence_onset_ms = None;
                    FloorDecision {
                        action: FloorAction::Wait,
                        reason: "user_continuing_speech".to_string(),
                    }
                } else {
                    let sil_start = *self.silence_onset_ms.get_or_insert(obs.timestamp_ms);
                    let sil_dur = obs.timestamp_ms.saturating_sub(sil_start);
                    if sil_dur >= self.config.silence_candidate_ms
                        || obs.endpoint_signal.is_some()
                    {
                        self.state = FloorState::EndCandidate;
                        // Re-evaluate immediately in EndCandidate so fast EOU can fire on the same tick
                        return self.evaluate_end_candidate(obs.timestamp_ms, sil_dur, obs.endpoint_signal);
                    }
                    FloorDecision {
                        action: FloorAction::Wait,
                        reason: format!("brief_pause_{sil_dur}ms"),
                    }
                }
            }

            FloorState::EndCandidate => {
                if obs.vad_speech_active {
                    // User resumed speaking before turn commit ("false endpoint" recovery)
                    self.state = FloorState::UserActive;
                    self.silence_onset_ms = None;
                    return FloorDecision {
                        action: FloorAction::Wait,
                        reason: "user_resumed_from_pause".to_string(),
                    };
                }
                let sil_start = *self.silence_onset_ms.get_or_insert(obs.timestamp_ms);
                let sil_dur = obs.timestamp_ms.saturating_sub(sil_start);
                self.evaluate_end_candidate(obs.timestamp_ms, sil_dur, obs.endpoint_signal)
            }

            FloorState::AssistantResponding => {
                if !obs.assistant_audio_playing {
                    self.state = FloorState::Listening;
                    self.overlap_speech_onset_ms = None;
                    if obs.vad_speech_active {
                        self.state = FloorState::UserActive;
                        self.speech_onset_ms = Some(obs.timestamp_ms);
                        return FloorDecision {
                            action: FloorAction::Wait,
                            reason: "assistant_done_user_speaking".to_string(),
                        };
                    }
                    return FloorDecision {
                        action: FloorAction::Listen,
                        reason: "assistant_playback_complete".to_string(),
                    };
                }

                if obs.vad_speech_active {
                    let onset = *self.overlap_speech_onset_ms.get_or_insert(obs.timestamp_ms);
                    let overlap_ms = obs.timestamp_ms.saturating_sub(onset);
                    let lexical_barge = obs
                        .latest_hypothesis
                        .is_some_and(|h| h.overlap && !h.text.trim().is_empty());
                    if overlap_ms >= self.config.barge_in_confirm_ms || lexical_barge {
                        self.state = FloorState::Yielding;
                        self.yield_entered_ms = Some(obs.timestamp_ms);
                        self.speech_onset_ms = Some(onset);
                        self.silence_onset_ms = None;
                        return FloorDecision {
                            action: FloorAction::Yield,
                            reason: format!(
                                "confirmed_barge_in_{overlap_ms}ms{}",
                                if lexical_barge { "_lexical" } else { "" }
                            ),
                        };
                    }
                    FloorDecision {
                        action: FloorAction::Speak,
                        reason: format!("unconfirmed_overlap_{overlap_ms}ms"),
                    }
                } else {
                    self.overlap_speech_onset_ms = None;
                    FloorDecision {
                        action: FloorAction::Speak,
                        reason: "assistant_holding_floor".to_string(),
                    }
                }
            }

            FloorState::Yielding => {
                let entered = self.yield_entered_ms.unwrap_or(obs.timestamp_ms);
                if obs.timestamp_ms.saturating_sub(entered) >= self.config.yield_hold_ms {
                    if obs.vad_speech_active {
                        self.state = FloorState::UserActive;
                        FloorDecision {
                            action: FloorAction::Wait,
                            reason: "yield_complete_user_active".to_string(),
                        }
                    } else {
                        self.state = FloorState::Listening;
                        FloorDecision {
                            action: FloorAction::Listen,
                            reason: "yield_complete_listening".to_string(),
                        }
                    }
                } else {
                    FloorDecision {
                        action: FloorAction::Yield,
                        reason: "yielding_audio_drain".to_string(),
                    }
                }
            }
        }
    }

    fn evaluate_end_candidate(
        &mut self,
        now_ms: u64,
        sil_dur: u64,
        endpoint_signal: Option<&EndOfUtterance>,
    ) -> FloorDecision {
        let high_conf_eou = endpoint_signal
            .and_then(|e| e.confidence)
            .is_some_and(|c| c >= 0.70);
        let commit_threshold = if self.has_terminal_punct_or_eou || high_conf_eou {
            self.config.semantic_eou_commit_ms
        } else {
            self.config.silence_commit_ms
        };

        if sil_dur >= commit_threshold {
            if self.has_nonempty_transcript || high_conf_eou {
                self.notify_assistant_speaking(now_ms);
                return FloorDecision {
                    action: FloorAction::Speak,
                    reason: if let Some(sig) = endpoint_signal {
                        format!("eou_committed_{}_{sil_dur}ms", sig.detector)
                    } else if self.has_terminal_punct_or_eou {
                        format!("punct_endpoint_{sil_dur}ms")
                    } else {
                        format!("vad_silence_endpoint_{sil_dur}ms")
                    },
                };
            }
            // Noise burst with empty ASR transcript -> return cleanly to Listening
            self.state = FloorState::Listening;
            self.speech_onset_ms = None;
            self.silence_onset_ms = None;
            return FloorDecision {
                action: FloorAction::Listen,
                reason: "empty_utterance_discarded".to_string(),
            };
        }

        FloorDecision {
            action: FloorAction::Acknowledge,
            reason: format!("end_candidate_waiting_{sil_dur}ms_of_{commit_threshold}ms"),
        }
    }
}

/// Fail-open acoustic + transcript-stability endpoint detector (active when no dedicated `<EOU>` model is loaded).
#[derive(Debug, Clone)]
pub struct VadStabilityEndpointDetector {
    rms_voice_floor: f32,
    required_quiet_ms: u64,
    was_voiced: bool,
    quiet_accum_ms: u64,
    utterance_seq: u64,
}

impl Default for VadStabilityEndpointDetector {
    fn default() -> Self {
        Self::new(0.012, 240)
    }
}

impl VadStabilityEndpointDetector {
    pub fn new(rms_voice_floor: f32, required_quiet_ms: u64) -> Self {
        Self {
            rms_voice_floor,
            required_quiet_ms,
            was_voiced: false,
            quiet_accum_ms: 0,
            utterance_seq: 0,
        }
    }
}

impl EndpointDetector for VadStabilityEndpointDetector {
    fn observe_audio(&mut self, obs: &AudioObservation) -> Option<EndOfUtterance> {
        if obs.pcm_f32.is_empty() || obs.sample_rate_hz == 0 {
            return None;
        }
        let rms = (obs.pcm_f32.iter().map(|s| s * s).sum::<f32>() / (obs.pcm_f32.len() as f32)).sqrt();
        let dur_ms = ((obs.pcm_f32.len() as u64) * 1_000 / (obs.sample_rate_hz as u64)).max(1);

        if rms >= self.rms_voice_floor {
            self.was_voiced = true;
            self.quiet_accum_ms = 0;
            return None;
        }

        if self.was_voiced {
            self.quiet_accum_ms += dur_ms;
            if self.quiet_accum_ms >= self.required_quiet_ms {
                self.was_voiced = false;
                self.quiet_accum_ms = 0;
                self.utterance_seq += 1;
                return Some(EndOfUtterance {
                    utterance_id: format!("utt_{:04}", self.utterance_seq),
                    timestamp_ms: obs.timestamp_ms,
                    detector: "vad_stability_v1".to_string(),
                    confidence: Some(0.75),
                });
            }
        }
        None
    }
}

/// Pluggable Stage 2 `Parakeet Realtime EOU` semantic endpointing adapter (`nvidia/parakeet_realtime_eou_120m-v1`).
///
/// Per Design Doc §3.2 & §13 Stage 2, this adapter is **fail-open**:
/// - When external/model `<EOU>` token probabilities or explicit `<EOU>` transcript markers arrive,
///   it emits high-confidence `EndOfUtterance` signals immediately (`~160–180 ms` turn handoff).
/// - If no Parakeet EOU weights are loaded or an observation yields no `<EOU>` token, it falls back
///   seamlessly to [`VadStabilityEndpointDetector`] without ever stalling turn-taking.
#[derive(Debug, Clone)]
pub struct ParakeetEouAdapter {
    eou_probability_threshold: f32,
    pending_semantic_eou: Option<(UtteranceId, f32)>,
    fallback: VadStabilityEndpointDetector,
}

impl Default for ParakeetEouAdapter {
    fn default() -> Self {
        Self::new(0.65)
    }
}

impl ParakeetEouAdapter {
    pub fn new(eou_probability_threshold: f32) -> Self {
        Self {
            eou_probability_threshold,
            pending_semantic_eou: None,
            fallback: VadStabilityEndpointDetector::default(),
        }
    }

    /// Feeds semantic `<EOU>` evidence from an EOU head or streaming ASR transcript.
    pub fn notify_semantic_eou_evidence(
        &mut self,
        utterance_id: impl Into<String>,
        transcript_or_token: &str,
        eou_probability: Option<f32>,
    ) {
        let explicit_tag = transcript_or_token.contains("<EOU>")
            || transcript_or_token.contains("<|eou|>");
        let trimmed = transcript_or_token
            .replace("<EOU>", "")
            .replace("<|eou|>", "");
        let strong_question_or_stop = {
            let t = trimmed.trim();
            t.split_whitespace().count() >= 3 && (t.ends_with('?') || t.ends_with('.'))
        };

        let prob = eou_probability.unwrap_or(if explicit_tag {
            0.96
        } else if strong_question_or_stop {
            0.82
        } else {
            0.0
        });

        if prob >= self.eou_probability_threshold {
            self.pending_semantic_eou = Some((utterance_id.into(), prob));
        }
    }
}

impl EndpointDetector for ParakeetEouAdapter {
    fn observe_audio(&mut self, obs: &AudioObservation) -> Option<EndOfUtterance> {
        let fallback_sig = self.fallback.observe_audio(obs);
        if let Some((utt_id, prob)) = self.pending_semantic_eou.take() {
            return Some(EndOfUtterance {
                utterance_id: utt_id,
                timestamp_ms: obs.timestamp_ms,
                detector: "parakeet_eou_fail_open".to_string(),
                confidence: Some(prob),
            });
        }
        fallback_sig
    }
}

#[cfg(test)]
mod tests {
    use crate::events::HypothesisStability;

    use super::*;

    #[test]
    fn floor_manager_transitions_through_full_turn_and_fast_semantic_eou() {
        let mut fm = FloorManager::new(FloorConfig::default());
        assert_eq!(fm.state(), FloorState::Listening);

        // 1. User starts speaking at t=100ms
        let d1 = fm.step(FloorObservation {
            timestamp_ms: 100,
            vad_speech_active: true,
            vad_probability: 0.92,
            latest_hypothesis: None,
            endpoint_signal: None,
            assistant_audio_playing: false,
        });
        assert_eq!(fm.state(), FloorState::UserActive);
        assert_eq!(d1.action, FloorAction::Wait);

        let hyp = SpeechHypothesis {
            session_id: "s1".into(),
            utterance_id: "u1".into(),
            speaker_id: None,
            revision: 1,
            start_ms: 100,
            end_ms: 900,
            text: "When is my package arriving?".into(),
            stability: HypothesisStability::Stable,
            overlap: false,
        };

        // 2. User stops speaking at t=900ms; at t=1080ms (180ms silence) with `?` + EOU, commits immediately!
        let _ = fm.step(FloorObservation {
            timestamp_ms: 900,
            vad_speech_active: false,
            vad_probability: 0.05,
            latest_hypothesis: Some(&hyp),
            endpoint_signal: None,
            assistant_audio_playing: false,
        });
        let eou = EndOfUtterance {
            utterance_id: "u1".into(),
            timestamp_ms: 1080,
            detector: "parakeet_eou_fail_open".into(),
            confidence: Some(0.90),
        };
        let d_commit = fm.step(FloorObservation {
            timestamp_ms: 1080,
            vad_speech_active: false,
            vad_probability: 0.02,
            latest_hypothesis: Some(&hyp),
            endpoint_signal: Some(&eou),
            assistant_audio_playing: false,
        });
        assert_eq!(d_commit.action, FloorAction::Speak);
        assert_eq!(fm.state(), FloorState::AssistantResponding);

        // 3. Confirmed user barge-in during assistant playback (>= 120ms overlap) -> Yield!
        let _ = fm.step(FloorObservation {
            timestamp_ms: 1500,
            vad_speech_active: true,
            vad_probability: 0.88,
            latest_hypothesis: None,
            endpoint_signal: None,
            assistant_audio_playing: true,
        });
        assert_eq!(fm.state(), FloorState::AssistantResponding); // 0ms overlap: not yet confirmed

        let d_barge = fm.step(FloorObservation {
            timestamp_ms: 1630,
            vad_speech_active: true,
            vad_probability: 0.94,
            latest_hypothesis: None,
            endpoint_signal: None,
            assistant_audio_playing: true,
        });
        assert_eq!(d_barge.action, FloorAction::Yield);
        assert_eq!(fm.state(), FloorState::Yielding);
    }

    #[test]
    fn parakeet_eou_adapter_fails_open_to_vad_stability() {
        let mut eou = ParakeetEouAdapter::default();
        // Voiced 160ms frame
        let voiced = AudioObservation {
            session_id: "s1".into(),
            source_track_id: None,
            timestamp_ms: 160,
            sample_rate_hz: 16_000,
            pcm_f32: vec![0.1f32; 2560],
        };
        assert!(eou.observe_audio(&voiced).is_none());

        // Two quiet 160ms frames (320ms >= 240ms) -> fail-open VAD EOU fires!
        let quiet1 = AudioObservation {
            timestamp_ms: 320,
            pcm_f32: vec![0.0f32; 2560],
            ..voiced.clone()
        };
        assert!(eou.observe_audio(&quiet1).is_none());
        let quiet2 = AudioObservation {
            timestamp_ms: 480,
            pcm_f32: vec![0.0f32; 2560],
            ..voiced
        };
        let sig = eou.observe_audio(&quiet2).expect("expected fail-open EOU");
        assert_eq!(sig.detector, "vad_stability_v1");
    }
}
