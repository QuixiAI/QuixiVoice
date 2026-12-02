use crate::events::{
    AudioObservation, EndOfUtterance, InitialTurnPlan, InjectedFact, ScenarioConfig,
    SpeechHypothesis, TurnRouteMode,
};

/// Per-session cache-aware streaming ASR interface (e.g. Nemotron 3.5 Q8_0 GGUF).
pub trait AsrSession: Send {
    fn accept_audio(&mut self, obs: &AudioObservation) -> Result<Vec<SpeechHypothesis>, String>;
    fn flush_utterance(&mut self, timestamp_ms: u64) -> Result<Option<SpeechHypothesis>, String>;
    fn reset_cache(&mut self);
}

/// Optional semantic endpointing interface (Stage 2: Parakeet Realtime EOU, fail-open).
pub trait EndpointDetector: Send {
    fn observe_audio(&mut self, obs: &AudioObservation) -> Option<EndOfUtterance>;
}

/// Fast conversational speech planner (Gemma 4 E2B).
pub trait DialoguePlanner: Send {
    fn set_scenario(&mut self, _scenario: ScenarioConfig) -> Result<(), String> {
        Ok(())
    }

    fn plan_initial_clauses(&mut self, user_utterance: &str) -> Result<Vec<String>, String>;

    fn plan_initial_turn(&mut self, user_utterance: &str) -> Result<InitialTurnPlan, String> {
        let clauses = self.plan_initial_clauses(user_utterance)?;
        Ok(InitialTurnPlan {
            route: TurnRouteMode::Hold,
            clauses,
        })
    }

    fn plan_initial_turn_streaming(
        &mut self,
        user_utterance: &str,
        on_clause: &mut dyn FnMut(TurnRouteMode, usize, &str) -> Result<bool, String>,
    ) -> Result<InitialTurnPlan, String> {
        let mut clauses = Vec::new();
        let _ = self.plan_initial_clauses_streaming(user_utterance, &mut |idx, c| {
            clauses.push(c.to_string());
            on_clause(TurnRouteMode::Hold, idx, c)
        })?;
        Ok(InitialTurnPlan {
            route: TurnRouteMode::Hold,
            clauses,
        })
    }

    fn plan_revised_continuation(
        &mut self,
        user_utterance: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
    ) -> Result<Vec<String>, String>;

    /// Streams each spoken clause to `on_clause(clause_idx, clause_text)` as soon as its clause
    /// boundary is reached during token generation (cutting Clause #1 latency to ~60–90 ms).
    /// Returning `Ok(false)` from `on_clause` stops further generation early (e.g. on barge-in).
    fn plan_initial_clauses_streaming(
        &mut self,
        user_utterance: &str,
        on_clause: &mut dyn FnMut(usize, &str) -> Result<bool, String>,
    ) -> Result<Vec<String>, String> {
        let clauses = self.plan_initial_clauses(user_utterance)?;
        for (idx, c) in clauses.iter().enumerate() {
            if !on_clause(idx, c)? {
                break;
            }
        }
        Ok(clauses)
    }

    /// Streams each revised continuation clause to `on_clause(clause_idx, clause_text)` immediately
    /// as tokens arrive while reusing the cached system + user KV prefix.
    fn plan_revised_continuation_streaming(
        &mut self,
        user_utterance: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
        on_clause: &mut dyn FnMut(usize, &str) -> Result<bool, String>,
    ) -> Result<Vec<String>, String> {
        let clauses =
            self.plan_revised_continuation(user_utterance, committed_prefix, facts, guidance)?;
        for (idx, c) in clauses.iter().enumerate() {
            if !on_clause(idx, c)? {
                break;
            }
        }
        Ok(clauses)
    }

    /// Generates 1–2 natural conversational time-filling clauses while in `SPECULATING`
    /// (`0 .. soft_timeout_ms`) when unspoken queued speech runs low and the external MCP client
    /// has not yet produced the authoritative dialogue. Must never invent facts or repeat `spoken_so_far`.
    fn plan_speculative_extension(
        &mut self,
        user_utterance: &str,
        spoken_so_far: &str,
        round: u32,
    ) -> Result<Vec<String>, String> {
        let _ = (user_utterance, spoken_so_far);
        let clause = match round % 3 {
            1 => "I'm still waiting on that lookup to come back, bear with me just a second.",
            2 => "It is taking a moment longer to pull the live details together.",
            _ => "Let me give that query one more moment to finish.",
        };
        Ok(vec![clause.to_string()])
    }

    /// Generates a single brief conversational wrap-up / holding clause upon entering `WINDING_DOWN`
    /// (`soft_timeout_ms .. hard_timeout_ms`), cleanly rounding off speculative improvisation while
    /// leaving a final window for the MCP client's authoritative response before `hard_timeout_ms`.
    fn plan_wind_down_clause(
        &mut self,
        user_utterance: &str,
        spoken_so_far: &str,
    ) -> Result<Option<String>, String> {
        let _ = (user_utterance, spoken_so_far);
        Ok(Some(
            "Let me give that just a few more seconds to see if the answer comes through."
                .to_string(),
        ))
    }
}

/// Clause-boundary & sub-clause patch-streaming TTS interface (`Ming-3.0-TTS-0.5B` Q8_0 GGUF).
pub trait TtsSynthesizer: Send {
    fn sample_rate_hz(&self) -> u32;
    fn synthesize_clause(&mut self, clause_text: &str) -> Result<Vec<f32>, String>;

    /// Streams incremental 44.1 kHz audio chunks inside a clause (e.g. every 4 latent patches = 320 ms)
    /// via causal SWA=64 AudioVAE + stateful overlap-add `StreamingIstft`, achieving sub-500 ms TTFA.
    /// Returning `Ok(false)` from `on_audio_chunk` aborts remaining patch synthesis immediately.
    fn synthesize_clause_streaming(
        &mut self,
        clause_text: &str,
        on_audio_chunk: &mut dyn FnMut(&[f32]) -> Result<bool, String>,
    ) -> Result<Vec<f32>, String> {
        let full = self.synthesize_clause(clause_text)?;
        if !full.is_empty() {
            let _ = on_audio_chunk(&full)?;
        }
        Ok(full)
    }
}
