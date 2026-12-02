use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::events::{ContextInjection, InjectedFact, RevisionId, SessionId, TurnId};
use crate::speculation::LateResultPolicy;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechClause {
    pub clause_id: u64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechPlanSnapshot {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub applied_revision_id: RevisionId,
    /// Audio already submitted past the transport playback frontier; immutable.
    pub committed: Vec<SpeechClause>,
    /// Synthesized audio queued locally; replaceable at safe clause boundaries.
    pub buffered: Vec<SpeechClause>,
    /// Text planned for synthesis; freely revisable.
    pub planned: Vec<SpeechClause>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionOutcome {
    Accepted {
        committed_prefix: String,
        discarded_buffered: usize,
        discarded_planned: usize,
    },
    DuplicateIgnored,
    Superseded {
        current_revision_id: RevisionId,
    },
    /// Turn's hard speech deadline already expired; external agent work was NOT killed,
    /// and this late response was marked stale (or deferred) per `late_result_policy`.
    StaleAfterTimeout {
        turn_id: TurnId,
        elapsed_ms: u64,
        hard_timeout_ms: u64,
        late_result_policy: LateResultPolicy,
    },
    /// Turn was interrupted before hydration; response was not spliced into that turn.
    InterruptedTurn {
        turn_id: TurnId,
        elapsed_ms: u64,
    },
    /// Turn had already closed, and `deliver_if_stale: true` queued `response_text` proactively.
    DeliveredProactively {
        turn_id: TurnId,
        elapsed_ms: u64,
    },
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RevisionError {
    #[error("session mismatch: expected {expected}, got {actual}")]
    SessionMismatch { expected: SessionId, actual: SessionId },
    #[error("stale turn: active turn is {active_turn}, got {incoming_turn}")]
    StaleTurn {
        active_turn: TurnId,
        incoming_turn: TurnId,
    },
    #[error("context injection expired at {expires_at_ms}ms (now {now_ms}ms)")]
    Expired { expires_at_ms: u64, now_ms: u64 },
}

/// Manages the three-zone speech output horizon (Committed / Buffered / Planned)
/// for a single active conversational turn.
#[derive(Debug, Clone)]
pub struct RevisionController {
    session_id: SessionId,
    turn_id: TurnId,
    applied_revision_id: RevisionId,
    next_clause_id: u64,
    committed: Vec<SpeechClause>,
    buffered: Vec<SpeechClause>,
    planned: Vec<SpeechClause>,
    active_facts: Vec<InjectedFact>,
    speech_timeout_closed: Option<(u64, u64, LateResultPolicy)>,
}

impl RevisionController {
    pub fn new(session_id: impl Into<String>, turn_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            turn_id: turn_id.into(),
            applied_revision_id: 0,
            next_clause_id: 1,
            committed: Vec::new(),
            buffered: Vec::new(),
            planned: Vec::new(),
            active_facts: Vec::new(),
            speech_timeout_closed: None,
        }
    }

    /// Marks the spoken turn closed at `hard_timeout_ms` (`dispatched_at_ms` origin): drops
    /// unspoken speculative clauses so the graceful fallback can be queued cleanly, and causes
    /// any subsequent `apply_context_injection` on this turn to return `StaleAfterTimeout`
    /// without terminating the external agent's task.
    pub fn close_for_speech_timeout(
        &mut self,
        dispatched_at_ms: u64,
        hard_timeout_ms: u64,
        late_result_policy: LateResultPolicy,
    ) {
        self.buffered.clear();
        self.planned.clear();
        self.speech_timeout_closed = Some((dispatched_at_ms, hard_timeout_ms, late_result_policy));
    }

    pub fn push_planned_clause(&mut self, text: impl Into<String>) -> u64 {
        let id = self.next_clause_id;
        self.next_clause_id += 1;
        self.planned.push(SpeechClause {
            clause_id: id,
            text: text.into(),
        });
        id
    }

    /// Moves the next planned clause into the synthesized buffer.
    pub fn mark_next_synthesized(&mut self) -> Option<&SpeechClause> {
        if self.planned.is_empty() {
            return None;
        }
        let clause = self.planned.remove(0);
        self.buffered.push(clause);
        self.buffered.last()
    }

    /// Marks the oldest buffered clause as emitted past the transport frontier (immutable).
    pub fn commit_next_buffered(&mut self) -> Option<&SpeechClause> {
        if self.buffered.is_empty() {
            return None;
        }
        let clause = self.buffered.remove(0);
        self.committed.push(clause);
        self.committed.last()
    }

    pub fn committed_transcript(&self) -> String {
        self.committed
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn active_facts(&self) -> &[InjectedFact] {
        &self.active_facts
    }

    /// Validates session/turn/revision freshness, drops cancellable buffered & planned clauses,
    /// and returns the immutable committed prefix for continuation generation.
    pub fn apply_context_injection(
        &mut self,
        injection: ContextInjection,
        now_ms: u64,
    ) -> Result<InjectionOutcome, RevisionError> {
        if injection.session_id != self.session_id {
            return Err(RevisionError::SessionMismatch {
                expected: self.session_id.clone(),
                actual: injection.session_id,
            });
        }
        if injection.turn_id != self.turn_id {
            return Err(RevisionError::StaleTurn {
                active_turn: self.turn_id.clone(),
                incoming_turn: injection.turn_id,
            });
        }
        if let Some((dispatched_at_ms, hard_timeout_ms, late_result_policy)) =
            self.speech_timeout_closed
        {
            return Ok(InjectionOutcome::StaleAfterTimeout {
                turn_id: self.turn_id.clone(),
                elapsed_ms: now_ms.saturating_sub(dispatched_at_ms),
                hard_timeout_ms,
                late_result_policy,
            });
        }
        if let Some(exp) = injection.expires_at_ms
            && now_ms > exp
        {
            return Err(RevisionError::Expired {
                expires_at_ms: exp,
                now_ms,
            });
        }
        if injection.revision_id == self.applied_revision_id && self.applied_revision_id > 0 {
            return Ok(InjectionOutcome::DuplicateIgnored);
        }
        if injection.revision_id < self.applied_revision_id {
            return Ok(InjectionOutcome::Superseded {
                current_revision_id: self.applied_revision_id,
            });
        }

        let discarded_buffered = self.buffered.len();
        let discarded_planned = self.planned.len();
        self.buffered.clear();
        self.planned.clear();
        self.applied_revision_id = injection.revision_id;
        self.active_facts.extend(injection.facts);
        if let Some(resp) = injection.response_text.filter(|s| !s.trim().is_empty()) {
            self.active_facts.push(InjectedFact {
                text: resp,
                source: "mcp_authoritative_dialogue".to_string(),
            });
        }

        Ok(InjectionOutcome::Accepted {
            committed_prefix: self.committed_transcript(),
            discarded_buffered,
            discarded_planned,
        })
    }

    /// Cancels all uncommitted speech on confirmed user barge-in while preserving spoken history.
    pub fn cancel_uncommitted_on_barge_in(&mut self) -> (usize, usize) {
        let dropped_buf = self.buffered.len();
        let dropped_plan = self.planned.len();
        self.buffered.clear();
        self.planned.clear();
        (dropped_buf, dropped_plan)
    }

    pub fn snapshot(&self) -> SpeechPlanSnapshot {
        SpeechPlanSnapshot {
            session_id: self.session_id.clone(),
            turn_id: self.turn_id.clone(),
            applied_revision_id: self.applied_revision_id,
            committed: self.committed.clone(),
            buffered: self.buffered.clone(),
            planned: self.planned.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_committed_prefix_and_replaces_unspoken_zones() {
        let mut ctrl = RevisionController::new("session_001", "turn_042");
        ctrl.push_planned_clause("Let me check the latest delivery update...");
        ctrl.push_planned_clause("I am still waiting on the carrier.");
        ctrl.push_planned_clause("Would you like me to check your order number?");

        ctrl.mark_next_synthesized();
        ctrl.commit_next_buffered(); // Clause 1 is now audible/committed
        ctrl.mark_next_synthesized(); // Clause 2 is buffered; Clause 3 is planned

        let outcome = ctrl
            .apply_context_injection(
                ContextInjection {
                    session_id: "session_001".into(),
                    turn_id: "turn_042".into(),
                    revision_id: 3,
                    facts: vec![InjectedFact {
                        text: "The package arrives tomorrow".into(),
                        source: "order_lookup".into(),
                    }],
                    response_text: None,
                    guidance: Some("Incorporate delivery date naturally.".into()),
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: false,
                },
                1_200,
            )
            .expect("valid injection");

        assert_eq!(
            outcome,
            InjectionOutcome::Accepted {
                committed_prefix: "Let me check the latest delivery update...".into(),
                discarded_buffered: 1,
                discarded_planned: 1,
            }
        );

        ctrl.push_planned_clause("Okay, I have it—it's scheduled to arrive tomorrow.");
        let snap = ctrl.snapshot();
        assert_eq!(snap.committed.len(), 1);
        assert_eq!(snap.buffered.len(), 0);
        assert_eq!(snap.planned.len(), 1);
        assert_eq!(
            snap.planned[0].text,
            "Okay, I have it—it's scheduled to arrive tomorrow."
        );
    }

    #[test]
    fn rejects_stale_turn_and_ignores_superseded_revisions() {
        let mut ctrl = RevisionController::new("session_001", "turn_002");
        let stale_turn = ctrl.apply_context_injection(
            ContextInjection {
                session_id: "session_001".into(),
                turn_id: "turn_001".into(),
                revision_id: 5,
                facts: vec![],
                response_text: None,
                guidance: None,
                expires_at_ms: None,
                silent: false,
                deliver_if_stale: false,
            },
            500,
        );
        assert!(matches!(stale_turn, Err(RevisionError::StaleTurn { .. })));

        ctrl.apply_context_injection(
            ContextInjection {
                session_id: "session_001".into(),
                turn_id: "turn_002".into(),
                revision_id: 4,
                facts: vec![],
                response_text: None,
                guidance: None,
                expires_at_ms: None,
                silent: false,
                deliver_if_stale: false,
            },
            500,
        )
        .unwrap();

        let duplicate = ctrl
            .apply_context_injection(
                ContextInjection {
                    session_id: "session_001".into(),
                    turn_id: "turn_002".into(),
                    revision_id: 4,
                    facts: vec![],
                    response_text: None,
                    guidance: None,
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: false,
                },
                510,
            )
            .unwrap();
        assert_eq!(duplicate, InjectionOutcome::DuplicateIgnored);

        let older = ctrl
            .apply_context_injection(
                ContextInjection {
                    session_id: "session_001".into(),
                    turn_id: "turn_002".into(),
                    revision_id: 2,
                    facts: vec![],
                    response_text: None,
                    guidance: None,
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: false,
                },
                520,
            )
            .unwrap();
        assert_eq!(
            older,
            InjectionOutcome::Superseded {
                current_revision_id: 4
            }
        );
    }
}
