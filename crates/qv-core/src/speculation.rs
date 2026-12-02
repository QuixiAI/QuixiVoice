use serde::{Deserialize, Serialize};

use crate::events::{InjectedFact, RevisionId, TurnId};

pub const DEFAULT_SOFT_TIMEOUT_MS: u64 = 8_000;
pub const DEFAULT_HARD_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_TIMEOUT_FALLBACK_CONCLUSION: &str = "I don't have enough information to give you a reliable answer just yet. We can come back to that, or move on to something else.";

/// Policy governing how QuixiVoice handles an external MCP agent response that arrives
/// *after* the turn's hard speech deadline has already closed the spoken turn.
///
/// Crucially, reaching the speech deadline ends QuixiVoice's speculative speech turn
/// **without** cancelling the external agent's background task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LateResultPolicy {
    /// MVP default: leave the external agent task untouched, reject splicing into the closed turn,
    /// and record the late payload as stale for that turn.
    #[default]
    MarkStale,
    /// Post-MVP / Stage 2 hook: retain the late agent answer in a deferred session inbox so
    /// QuixiVoice can surface it naturally at an appropriate future moment.
    DeferForFutureTurn,
}

/// Configurable per-conversation or per-request speculation timeout policy.
///
/// Separates the **speech deadline** (`soft_timeout_ms` / `hard_timeout_ms`, controlling how long
/// Gemma 4 E2B fills conversational time while waiting for the MCP client's real dialogue) from
/// any optional **agent task deadline** (`agent_task_timeout_ms`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationTimeoutConfig {
    /// Soft speech timeout from request dispatch (`0 .. soft_timeout_ms`): Gemma 4 E2B improvises
    /// relevant, non-hallucinating conversational dialogue to fill time while the MCP client works.
    /// At `soft_timeout_ms`, QuixiVoice enters `WINDING_DOWN` and stops extending speculation.
    pub soft_timeout_ms: u64,
    /// Hard speech timeout from request dispatch (`soft_timeout_ms .. hard_timeout_ms`): final
    /// window for the MCP client's authoritative response to land. At `hard_timeout_ms`, QuixiVoice
    /// enters `TIMED_OUT`, speaks `fallback_conclusion`, and closes the spoken turn.
    pub hard_timeout_ms: u64,
    /// Independent optional external agent task deadline (`None` = let Hermes/agent keep working
    /// indefinitely in the background even after the spoken turn closes).
    pub agent_task_timeout_ms: Option<u64>,
    /// Behavior when an MCP `context.inject` arrives for a turn after `hard_timeout_ms`.
    pub late_result_policy: LateResultPolicy,
    /// Spoken wrap-up delivered when `hard_timeout_ms` expires without an authoritative answer.
    pub fallback_conclusion: String,
}

impl Default for SpeculationTimeoutConfig {
    fn default() -> Self {
        Self {
            soft_timeout_ms: DEFAULT_SOFT_TIMEOUT_MS,
            hard_timeout_ms: DEFAULT_HARD_TIMEOUT_MS,
            agent_task_timeout_ms: None,
            late_result_policy: LateResultPolicy::MarkStale,
            fallback_conclusion: DEFAULT_TIMEOUT_FALLBACK_CONCLUSION.to_string(),
        }
    }
}

impl SpeculationTimeoutConfig {
    /// Applies partial per-conversation or per-request overrides cleanly while enforcing
    /// `0 < soft_timeout_ms <= hard_timeout_ms`.
    pub fn with_overrides(&self, patch: &SpeculationTimeoutPatch) -> Result<Self, String> {
        let mut next = self.clone();
        if let Some(soft) = patch.soft_timeout_ms {
            next.soft_timeout_ms = soft;
        }
        if let Some(hard) = patch.hard_timeout_ms {
            next.hard_timeout_ms = hard;
        }
        if let Some(agent_dl) = patch.agent_task_timeout_ms {
            next.agent_task_timeout_ms = agent_dl;
        }
        if let Some(policy) = patch.late_result_policy {
            next.late_result_policy = policy;
        }
        if let Some(fb) = &patch.fallback_conclusion
            && !fb.trim().is_empty()
        {
            next.fallback_conclusion = fb.trim().to_string();
        }
        next.validate()?;
        Ok(next)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hard_timeout_ms == 0 {
            return Err("hard_timeout_ms must be > 0".to_string());
        }
        if self.soft_timeout_ms > self.hard_timeout_ms {
            return Err(format!(
                "soft_timeout_ms ({}) must be <= hard_timeout_ms ({})",
                self.soft_timeout_ms, self.hard_timeout_ms
            ));
        }
        Ok(())
    }
}

/// Optional per-session or per-turn override payload (used by MCP `speculation.configure`,
/// session setup, and per-request turn overrides).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationTimeoutPatch {
    pub soft_timeout_ms: Option<u64>,
    pub hard_timeout_ms: Option<u64>,
    pub agent_task_timeout_ms: Option<Option<u64>>,
    pub late_result_policy: Option<LateResultPolicy>,
    pub fallback_conclusion: Option<String>,
}

/// Minimal 6-state machine governing bounded conversational speculation per turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SpeculationState {
    /// `0 .. soft_timeout_ms`: Request dispatched; Gemma 4 E2B fills time with relevant dialogue.
    Speculating,
    /// `soft_timeout_ms .. hard_timeout_ms`: Stop extending speculation; wrap up and allow a final
    /// chance for the external MCP client's authoritative response.
    WindingDown,
    /// Authoritative MCP response received before `hard_timeout_ms`; delivering real answer.
    Hydrated,
    /// `hard_timeout_ms` reached without MCP response; delivering graceful fallback conclusion.
    TimedOut,
    /// Turn speech concluded cleanly (either final hydrated answer delivered or timeout fallback spoken).
    Complete,
    /// User took the floor (barge-in) or turn was explicitly cancelled.
    Interrupted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "transition", rename_all = "snake_case")]
pub enum SpeculationTransition {
    EnteredWindingDown {
        turn_id: TurnId,
        elapsed_ms: u64,
        remaining_hard_ms: u64,
    },
    EnteredTimedOut {
        turn_id: TurnId,
        elapsed_ms: u64,
        fallback_conclusion: String,
        late_result_policy: LateResultPolicy,
    },
    Hydrated {
        turn_id: TurnId,
        elapsed_ms: u64,
        from_state: SpeculationState,
    },
    Completed {
        turn_id: TurnId,
        elapsed_ms: u64,
    },
    Interrupted {
        turn_id: TurnId,
        elapsed_ms: u64,
        reason: String,
    },
}

/// Record of an external MCP agent result that arrived after the turn's hard speech deadline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LateAgentResult {
    pub turn_id: TurnId,
    pub revision_id: RevisionId,
    pub arrived_after_dispatch_ms: u64,
    pub hard_timeout_ms: u64,
    pub policy_applied: LateResultPolicy,
    pub facts: Vec<InjectedFact>,
    pub response_text: Option<String>,
    pub guidance: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationSnapshot {
    pub turn_id: TurnId,
    pub state: SpeculationState,
    pub dispatched_at_ms: u64,
    pub soft_deadline_ms: u64,
    pub hard_deadline_ms: u64,
    pub agent_task_deadline_ms: Option<u64>,
    pub config: SpeculationTimeoutConfig,
    pub extension_rounds: u32,
    pub wind_down_emitted: bool,
}

/// Tracks the bounded speculation lifecycle of a single conversational turn.
///
/// The clock starts strictly at `dispatched_at_ms` (when QuixiVoice dispatches the user's request
/// to MCP subscribers), **never** when the first TTS audio frame begins playing.
#[derive(Debug, Clone)]
pub struct TurnSpeculationTracker {
    turn_id: TurnId,
    state: SpeculationState,
    dispatched_at_ms: u64,
    config: SpeculationTimeoutConfig,
    extension_rounds: u32,
    wind_down_emitted: bool,
}

impl TurnSpeculationTracker {
    pub fn new(
        turn_id: impl Into<String>,
        dispatched_at_ms: u64,
        config: SpeculationTimeoutConfig,
    ) -> Self {
        Self {
            turn_id: turn_id.into(),
            state: SpeculationState::Speculating,
            dispatched_at_ms,
            config,
            extension_rounds: 0,
            wind_down_emitted: false,
        }
    }

    pub fn turn_id(&self) -> &str {
        &self.turn_id
    }

    pub fn state(&self) -> SpeculationState {
        self.state
    }

    pub fn dispatched_at_ms(&self) -> u64 {
        self.dispatched_at_ms
    }

    pub fn config(&self) -> &SpeculationTimeoutConfig {
        &self.config
    }

    pub fn apply_turn_patch(&mut self, patch: &SpeculationTimeoutPatch) -> Result<(), String> {
        self.config = self.config.with_overrides(patch)?;
        Ok(())
    }

    pub fn elapsed_since_dispatch_ms(&self, now_ms: u64) -> u64 {
        now_ms.saturating_sub(self.dispatched_at_ms)
    }

    pub fn soft_deadline_ms(&self) -> u64 {
        self.dispatched_at_ms
            .saturating_add(self.config.soft_timeout_ms)
    }

    pub fn hard_deadline_ms(&self) -> u64 {
        self.dispatched_at_ms
            .saturating_add(self.config.hard_timeout_ms)
    }

    /// Returns `true` only while in `SPECULATING` prior to `soft_timeout_ms`, allowing Gemma 4 E2B
    /// to generate additional conversational time-filling clauses when queued speech runs low.
    pub fn can_extend_speculation(&self, now_ms: u64) -> bool {
        self.state == SpeculationState::Speculating
            && self.elapsed_since_dispatch_ms(now_ms) < self.config.soft_timeout_ms
    }

    pub fn record_speculation_extension(&mut self) -> u32 {
        self.extension_rounds += 1;
        self.extension_rounds
    }

    pub fn mark_wind_down_emitted(&mut self) -> bool {
        if self.wind_down_emitted {
            return false;
        }
        self.wind_down_emitted = true;
        true
    }

    /// Advances `SPECULATING -> WINDING_DOWN` at `soft_timeout_ms` and
    /// `SPECULATING | WINDING_DOWN -> TIMED_OUT` at `hard_timeout_ms`.
    pub fn poll_deadlines(&mut self, now_ms: u64) -> Vec<SpeculationTransition> {
        let elapsed = self.elapsed_since_dispatch_ms(now_ms);
        let mut transitions = Vec::new();

        if self.state == SpeculationState::Speculating && elapsed >= self.config.soft_timeout_ms {
            self.state = SpeculationState::WindingDown;
            transitions.push(SpeculationTransition::EnteredWindingDown {
                turn_id: self.turn_id.clone(),
                elapsed_ms: elapsed,
                remaining_hard_ms: self.config.hard_timeout_ms.saturating_sub(elapsed),
            });
        }

        if matches!(
            self.state,
            SpeculationState::Speculating | SpeculationState::WindingDown
        ) && elapsed >= self.config.hard_timeout_ms
        {
            self.state = SpeculationState::TimedOut;
            transitions.push(SpeculationTransition::EnteredTimedOut {
                turn_id: self.turn_id.clone(),
                elapsed_ms: elapsed,
                fallback_conclusion: self.config.fallback_conclusion.clone(),
                late_result_policy: self.config.late_result_policy,
            });
        }

        transitions
    }

    /// Attempts to hydrate the turn with an authoritative MCP agent response at `now_ms`.
    ///
    /// Succeeds in `SPECULATING` or `WINDING_DOWN` (when `elapsed < hard_timeout_ms`), or even
    /// subsequent multi-step updates in `HYDRATED`. Returns `Err(LateResultPolicy)` if the speech
    /// turn has already `TIMED_OUT`, `COMPLETE`d, or been `INTERRUPTED`.
    pub fn on_agent_response(
        &mut self,
        now_ms: u64,
    ) -> Result<Option<SpeculationTransition>, LateResultPolicy> {
        // Evaluate clock first so a response arriving at t >= hard_timeout_ms is treated consistently.
        let _ = self.poll_deadlines(now_ms);
        let elapsed = self.elapsed_since_dispatch_ms(now_ms);

        match self.state {
            SpeculationState::Speculating | SpeculationState::WindingDown => {
                let prev = self.state;
                self.state = SpeculationState::Hydrated;
                Ok(Some(SpeculationTransition::Hydrated {
                    turn_id: self.turn_id.clone(),
                    elapsed_ms: elapsed,
                    from_state: prev,
                }))
            }
            SpeculationState::Hydrated => Ok(None),
            SpeculationState::TimedOut
            | SpeculationState::Complete
            | SpeculationState::Interrupted => Err(self.config.late_result_policy),
        }
    }

    /// Marks final speech delivery complete (`HYDRATED -> COMPLETE` or `TIMED_OUT -> COMPLETE`).
    pub fn on_delivery_complete(&mut self, now_ms: u64) -> Option<SpeculationTransition> {
        if matches!(
            self.state,
            SpeculationState::Hydrated | SpeculationState::TimedOut
        ) {
            self.state = SpeculationState::Complete;
            return Some(SpeculationTransition::Completed {
                turn_id: self.turn_id.clone(),
                elapsed_ms: self.elapsed_since_dispatch_ms(now_ms),
            });
        }
        None
    }

    /// Transitions `SPECULATING | WINDING_DOWN | HYDRATED -> INTERRUPTED` when the user takes the floor
    /// or cancels the turn.
    pub fn on_interrupted(
        &mut self,
        now_ms: u64,
        reason: impl Into<String>,
    ) -> Option<SpeculationTransition> {
        if matches!(
            self.state,
            SpeculationState::Speculating
                | SpeculationState::WindingDown
                | SpeculationState::Hydrated
        ) {
            self.state = SpeculationState::Interrupted;
            return Some(SpeculationTransition::Interrupted {
                turn_id: self.turn_id.clone(),
                elapsed_ms: self.elapsed_since_dispatch_ms(now_ms),
                reason: reason.into(),
            });
        }
        None
    }

    pub fn snapshot(&self) -> SpeculationSnapshot {
        SpeculationSnapshot {
            turn_id: self.turn_id.clone(),
            state: self.state,
            dispatched_at_ms: self.dispatched_at_ms,
            soft_deadline_ms: self.soft_deadline_ms(),
            hard_deadline_ms: self.hard_deadline_ms(),
            agent_task_deadline_ms: self
                .config
                .agent_task_timeout_ms
                .map(|d| self.dispatched_at_ms.saturating_add(d)),
            config: self.config.clone(),
            extension_rounds: self.extension_rounds,
            wind_down_emitted: self.wind_down_emitted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculation_lifecycle_respects_dispatch_clock_soft_and_hard_timeouts() {
        // Dispatch at t = 1_000 ms; defaults: soft = 8_000 ms (t=9_000), hard = 15_000 ms (t=16_000)
        let mut tracker =
            TurnSpeculationTracker::new("turn_001", 1_000, SpeculationTimeoutConfig::default());
        assert_eq!(tracker.state(), SpeculationState::Speculating);
        assert!(tracker.can_extend_speculation(8_999));

        // At t = 9_000 ms (8.0s after dispatch), soft timeout transitions to WINDING_DOWN
        let t_soft = tracker.poll_deadlines(9_000);
        assert_eq!(t_soft.len(), 1);
        assert_eq!(tracker.state(), SpeculationState::WindingDown);
        assert!(!tracker.can_extend_speculation(9_000));

        // Agent can STILL hydrate during WINDING_DOWN (8s..15s)!
        let mut hydrated_branch = tracker.clone();
        let tr = hydrated_branch
            .on_agent_response(12_500)
            .expect("hydrate in winding_down")
            .expect("transition");
        assert!(matches!(
            tr,
            SpeculationTransition::Hydrated {
                from_state: SpeculationState::WindingDown,
                ..
            }
        ));
        assert_eq!(hydrated_branch.state(), SpeculationState::Hydrated);
        hydrated_branch.on_delivery_complete(13_200);
        assert_eq!(hydrated_branch.state(), SpeculationState::Complete);

        // If agent does NOT respond by t = 16_000 ms (15.0s after dispatch) -> TIMED_OUT!
        let t_hard = tracker.poll_deadlines(16_000);
        assert_eq!(t_hard.len(), 1);
        assert_eq!(tracker.state(), SpeculationState::TimedOut);
        if let SpeculationTransition::EnteredTimedOut {
            fallback_conclusion,
            late_result_policy,
            ..
        } = &t_hard[0]
        {
            assert!(fallback_conclusion.contains("reliable answer just yet"));
            assert_eq!(*late_result_policy, LateResultPolicy::MarkStale);
        } else {
            panic!("expected EnteredTimedOut");
        }

        // Fallback finishes speaking -> COMPLETE; late agent response is marked stale (not crashed!)
        tracker.on_delivery_complete(18_100);
        assert_eq!(tracker.state(), SpeculationState::Complete);
        assert_eq!(
            tracker.on_agent_response(19_500),
            Err(LateResultPolicy::MarkStale)
        );
    }

    #[test]
    fn per_request_timeout_override_validates_bounds() {
        let base = SpeculationTimeoutConfig::default();
        let research = base
            .with_overrides(&SpeculationTimeoutPatch {
                soft_timeout_ms: Some(12_000),
                hard_timeout_ms: Some(25_000),
                late_result_policy: Some(LateResultPolicy::DeferForFutureTurn),
                ..Default::default()
            })
            .expect("valid override");
        assert_eq!(research.soft_timeout_ms, 12_000);
        assert_eq!(research.hard_timeout_ms, 25_000);
        assert_eq!(
            research.late_result_policy,
            LateResultPolicy::DeferForFutureTurn
        );

        let invalid = base.with_overrides(&SpeculationTimeoutPatch {
            soft_timeout_ms: Some(20_000),
            hard_timeout_ms: Some(10_000),
            ..Default::default()
        });
        assert!(invalid.is_err());
    }
}
