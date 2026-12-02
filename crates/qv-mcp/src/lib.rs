use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use qv_core::{
    BargeInMode, ContextInjection, FloorState, InjectedFact, InjectionOutcome, LateAgentResult,
    LateResultPolicy, PinnedFact, ProactiveSpeechRequest, PronunciationRule, RevisionController,
    RevisionError, RoutingMode, ScenarioConfig, ScenarioPatch, SessionId, SpeculationSnapshot,
    SpeculationState, SpeculationTimeoutConfig, SpeculationTimeoutPatch, SpeculationTransition,
    SpeechHypothesis, SpeechPlanSnapshot, TurnId, TurnSpeculationTracker, TurnTakingPatch,
    TurnTakingSessionConfig, VoiceConfigPatch, VoiceSessionConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{broadcast, mpsc};

pub mod voice_catalog;

/// Canonical MCP tool names matching `^[a-zA-Z0-9_-]{1,64}$` (legacy dot-separated aliases are
/// also transparently accepted in `tools/call`).
pub mod tools {
    pub const SESSIONS_LIST: &str = "sessions_list";
    pub const SESSIONS_GET: &str = "sessions_get";
    pub const CONTEXT_INJECT: &str = "context_inject";
    pub const SPECULATION_CONFIGURE: &str = "speculation_configure";
    pub const DIALOGUE_STEER: &str = "dialogue_steer";
    pub const SPEECH_STATE: &str = "speech_state";
    pub const SPEECH_INTERRUPT: &str = "speech_interrupt";
    pub const SCENARIO_CONFIGURE: &str = "scenario_configure";
    pub const CONTEXT_PIN: &str = "context_pin";
    pub const SPEECH_SAY: &str = "speech_say";
    pub const VOICE_LIST: &str = "voice_list";
    pub const VOICE_SEARCH: &str = "voice_search";
    pub const VOICE_CONFIGURE: &str = "voice_configure";
    pub const TURN_TAKING_CONFIGURE: &str = "turn_taking_configure";
    pub const TURN_WAIT_NEXT: &str = "turn_wait_next";
    pub const EVENTS_WAIT: &str = "events_wait";
}

pub const SUPPORTED_VOICE_IDS: &[&str] = &["US_Emma", "US_James", "UK_George", "UK_Charlotte"];

pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
pub const MAX_FACTS_PER_INJECTION: usize = 16;
pub const MAX_FACT_TEXT_CHARS: usize = 2_048;

#[derive(Debug, Clone)]
pub struct McpServerConfig {
    /// Bound to loopback (`127.0.0.1`) by default per §6 security policy.
    pub bind_addr: SocketAddr,
    pub max_event_backlog: usize,
    /// Optional Bearer token required on non-loopback or authenticated deployments.
    pub bearer_token: Option<String>,
    /// Maximum JSON-RPC request body size in bytes (default 64 KiB).
    pub max_request_bytes: usize,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 17887),
            max_event_backlog: 512,
            bearer_token: None,
            max_request_bytes: 64 * 1024,
        }
    }
}

pub fn session_resource_uri(session_id: &str, leaf: &str) -> String {
    format!("quixivoice://sessions/{session_id}/{leaf}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequencedEvent {
    pub cursor: u64,
    pub session_id: SessionId,
    pub event_type: String,
    pub payload: Value,
}

/// Bounded ring buffer supporting cursor-based MCP event polling fallback (§6).
#[derive(Debug)]
pub struct EventRingBuffer {
    capacity: usize,
    next_cursor: u64,
    events: VecDeque<SequencedEvent>,
}

impl EventRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_cursor: 1,
            events: VecDeque::new(),
        }
    }

    pub fn latest_cursor(&self) -> u64 {
        self.next_cursor.saturating_sub(1)
    }

    pub fn publish(
        &mut self,
        session_id: impl Into<String>,
        event_type: impl Into<String>,
        payload: Value,
    ) -> u64 {
        let cursor = self.next_cursor;
        self.next_cursor += 1;
        if self.events.len() == self.capacity {
            self.events.pop_front();
        }
        self.events.push_back(SequencedEvent {
            cursor,
            session_id: session_id.into(),
            event_type: event_type.into(),
            payload,
        });
        cursor
    }

    pub fn read_since(&self, after_cursor: u64) -> Vec<SequencedEvent> {
        self.events
            .iter()
            .filter(|e| e.cursor > after_cursor)
            .cloned()
            .collect()
    }

    pub fn read_session_since(&self, session_id: &str, after_cursor: u64) -> Vec<SequencedEvent> {
        self.events
            .iter()
            .filter(|e| e.cursor > after_cursor && e.session_id == session_id)
            .cloned()
            .collect()
    }
}

/// Asynchronous command forwarded from the embedded MCP server into the live voice engine.
#[derive(Debug, Clone)]
pub enum McpEngineCommand {
    ContextInjected {
        injection: ContextInjection,
        outcome: InjectionOutcome,
    },
    SpeculationConfigured {
        session_id: SessionId,
        turn_id: Option<TurnId>,
        patch: SpeculationTimeoutPatch,
    },
    DialogueSteered {
        session_id: SessionId,
        guidance: String,
    },
    SpeechInterrupted {
        session_id: SessionId,
        reason: Option<String>,
    },
    ScenarioConfigured {
        session_id: Option<SessionId>,
        scenario: ScenarioConfig,
    },
    VoiceConfigured {
        session_id: Option<SessionId>,
        voice_config: VoiceSessionConfig,
    },
    TurnTakingConfigured {
        session_id: Option<SessionId>,
        turn_taking: TurnTakingSessionConfig,
    },
    ProactiveSay {
        request: ProactiveSpeechRequest,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptTurnEntry {
    pub role: String,
    pub turn_id: TurnId,
    pub speaker_id: Option<String>,
    pub text: String,
    pub final_segment: bool,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone)]
struct SessionRecord {
    session_id: SessionId,
    connected: bool,
    floor_state: FloorState,
    steering_guidance: Option<String>,
    scenario: ScenarioConfig,
    voice_config: VoiceSessionConfig,
    turn_taking: TurnTakingSessionConfig,
    revision: RevisionController,
    default_speculation_config: SpeculationTimeoutConfig,
    speculation: TurnSpeculationTracker,
    late_results: Vec<LateAgentResult>,
    transcript: Vec<TranscriptTurnEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSessionSnapshot {
    scenario: ScenarioConfig,
    voice_config: VoiceSessionConfig,
    turn_taking: TurnTakingSessionConfig,
    default_speculation_config: SpeculationTimeoutConfig,
    #[serde(default)]
    transcript: Vec<TranscriptTurnEntry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedMcpState {
    default_scenario: ScenarioConfig,
    default_voice_config: VoiceSessionConfig,
    default_turn_taking: TurnTakingSessionConfig,
    #[serde(default)]
    sessions: HashMap<SessionId, PersistedSessionSnapshot>,
}

fn sanitize_loaded_voice_config(vc: &mut VoiceSessionConfig) {
    if let Some(wav) = vc.voice_ref_wav.as_deref()
        && !wav.trim().is_empty()
        && !std::path::Path::new(wav).exists()
    {
        *vc = VoiceSessionConfig::default();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: SessionId,
    pub active_turn_id: TurnId,
    pub floor_state: FloorState,
    pub speculation_state: SpeculationState,
    pub applied_revision_id: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionDetail {
    pub session_id: SessionId,
    pub active_turn_id: TurnId,
    pub floor_state: FloorState,
    pub steering_guidance: Option<String>,
    pub scenario: ScenarioConfig,
    pub voice_config: VoiceSessionConfig,
    pub turn_taking: TurnTakingSessionConfig,
    pub active_facts: Vec<InjectedFact>,
    pub speech_plan: SpeechPlanSnapshot,
    pub speculation: SpeculationSnapshot,
    pub default_speculation_config: SpeculationTimeoutConfig,
    pub late_results_count: usize,
    pub latest_event_cursor: u64,
}

struct StoreInner {
    sessions: HashMap<SessionId, SessionRecord>,
    default_scenario: ScenarioConfig,
    default_voice_config: VoiceSessionConfig,
    default_turn_taking: TurnTakingSessionConfig,
    events: EventRingBuffer,
    command_txs: Vec<mpsc::UnboundedSender<McpEngineCommand>>,
}

impl StoreInner {
    fn broadcast_cmd(&mut self, cmd: McpEngineCommand) {
        self.command_txs.retain(|tx| tx.send(cmd.clone()).is_ok());
    }

    fn to_persisted_state(&self) -> PersistedMcpState {
        let sessions = self
            .sessions
            .iter()
            .map(|(sid, rec)| {
                let finalized: Vec<TranscriptTurnEntry> = rec
                    .transcript
                    .iter()
                    .filter(|e| !e.text.trim().is_empty() && (e.role != "user" || e.final_segment))
                    .cloned()
                    .collect();
                let skip_n = finalized.len().saturating_sub(120);
                (
                    sid.clone(),
                    PersistedSessionSnapshot {
                        scenario: rec.scenario.clone(),
                        voice_config: rec.voice_config.clone(),
                        turn_taking: rec.turn_taking.clone(),
                        default_speculation_config: rec.default_speculation_config.clone(),
                        transcript: finalized.into_iter().skip(skip_n).collect(),
                    },
                )
            })
            .collect();
        PersistedMcpState {
            default_scenario: self.default_scenario.clone(),
            default_voice_config: self.default_voice_config.clone(),
            default_turn_taking: self.default_turn_taking.clone(),
            sessions,
        }
    }
}

/// Shared authoritative session & event store hosted inside the QuixiVoice process.
pub struct McpSessionStore {
    inner: RwLock<StoreInner>,
    sse_tx: broadcast::Sender<SequencedEvent>,
    persistence_path: Option<std::path::PathBuf>,
}

impl McpSessionStore {
    pub fn new(max_event_backlog: usize) -> Arc<Self> {
        let (sse_tx, _) = broadcast::channel(max_event_backlog.max(64));
        Arc::new(Self {
            inner: RwLock::new(StoreInner {
                sessions: HashMap::new(),
                default_scenario: ScenarioConfig::default(),
                default_voice_config: VoiceSessionConfig::default(),
                default_turn_taking: TurnTakingSessionConfig::default(),
                events: EventRingBuffer::new(max_event_backlog),
                command_txs: Vec::new(),
            }),
            sse_tx,
            persistence_path: None,
        })
    }

    /// Creates a session store backed by atomic JSON persistence on disk so hot-restarts and
    /// browser auto-reconnects preserve active LAION/built-in voices, scenario routing, VAD
    /// settings, and recent conversation history with zero race window.
    pub fn new_persistent(
        max_event_backlog: usize,
        persistence_path: impl Into<std::path::PathBuf>,
    ) -> Arc<Self> {
        let path = persistence_path.into();
        let loaded = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<PersistedMcpState>(&raw).ok());

        let (mut def_sc, mut def_vc, def_tt, persisted_sessions) = match loaded {
            Some(st) => (
                st.default_scenario,
                st.default_voice_config,
                st.default_turn_taking,
                st.sessions,
            ),
            None => (
                ScenarioConfig::default(),
                VoiceSessionConfig::default(),
                TurnTakingSessionConfig::default(),
                HashMap::new(),
            ),
        };
        if def_sc.agent_name.trim().is_empty() {
            def_sc.agent_name = "QuixiVoice".to_string();
        }
        sanitize_loaded_voice_config(&mut def_vc);

        let now_ms = unix_now_ms();
        let mut sessions = HashMap::new();
        for (sid, snap) in persisted_sessions {
            let mut vc = snap.voice_config;
            sanitize_loaded_voice_config(&mut vc);
            let tid = "turn_000".to_string();
            sessions.insert(
                sid.clone(),
                SessionRecord {
                    session_id: sid.clone(),
                    connected: false,
                    floor_state: FloorState::Listening,
                    steering_guidance: None,
                    scenario: snap.scenario,
                    voice_config: vc,
                    turn_taking: snap.turn_taking,
                    revision: RevisionController::new(sid, tid.clone()),
                    default_speculation_config: snap.default_speculation_config.clone(),
                    speculation: TurnSpeculationTracker::new(
                        tid,
                        now_ms,
                        snap.default_speculation_config,
                    ),
                    late_results: Vec::new(),
                    transcript: snap.transcript,
                },
            );
        }

        let (sse_tx, _) = broadcast::channel(max_event_backlog.max(64));
        Arc::new(Self {
            inner: RwLock::new(StoreInner {
                sessions,
                default_scenario: def_sc,
                default_voice_config: def_vc,
                default_turn_taking: def_tt,
                events: EventRingBuffer::new(max_event_backlog),
                command_txs: Vec::new(),
            }),
            sse_tx,
            persistence_path: Some(path),
        })
    }

    fn persist_snapshot(&self, state: &PersistedMcpState) {
        let Some(path) = &self.persistence_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(state) {
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, bytes).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }

    pub fn attach_engine_channel(&self) -> mpsc::UnboundedReceiver<McpEngineCommand> {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut guard = self.inner.write().unwrap();
        guard.command_txs.push(tx);
        rx
    }

    /// Returns the effective `(ScenarioConfig, VoiceSessionConfig, TurnTakingSessionConfig)` for a session
    /// (falling back to global defaults configured before the session connected).
    pub fn initial_session_configs(
        &self,
        session_id: &str,
    ) -> (ScenarioConfig, VoiceSessionConfig, TurnTakingSessionConfig) {
        let guard = self.inner.read().unwrap();
        if let Some(rec) = guard.sessions.get(session_id) {
            (
                rec.scenario.clone(),
                rec.voice_config.clone(),
                rec.turn_taking.clone(),
            )
        } else {
            (
                guard.default_scenario.clone(),
                guard.default_voice_config.clone(),
                guard.default_turn_taking.clone(),
            )
        }
    }

    pub fn scenario(&self, session_id: Option<&str>) -> Option<ScenarioConfig> {
        let guard = self.inner.read().unwrap();
        match session_id.filter(|s| !s.is_empty() && *s != "*") {
            Some(sid) => guard.sessions.get(sid).map(|r| r.scenario.clone()),
            None => Some(guard.default_scenario.clone()),
        }
    }

    pub fn default_voice_config(&self) -> VoiceSessionConfig {
        self.inner.read().unwrap().default_voice_config.clone()
    }

    pub fn upsert_session(&self, session_id: impl Into<String>, turn_id: impl Into<String>) {
        self.upsert_session_with_dispatch(session_id, turn_id, unix_now_ms(), None);
    }

    pub fn remove_session(&self, session_id: &str) {
        let snap = {
            let mut guard = self.inner.write().unwrap();
            guard.sessions.remove(session_id);
            guard.to_persisted_state()
        };
        self.persist_snapshot(&snap);
    }

    /// Marks a transport connection closed while preserving the session's configured voice,
    /// scenario, turn-taking thresholds, and conversation transcript across browser reconnects.
    pub fn mark_session_disconnected(&self, session_id: &str) {
        let snap = {
            let mut guard = self.inner.write().unwrap();
            if let Some(rec) = guard.sessions.get_mut(session_id) {
                rec.connected = false;
                rec.floor_state = FloorState::Listening;
                rec.revision.cancel_uncommitted_on_barge_in();
            }
            guard.to_persisted_state()
        };
        self.persist_snapshot(&snap);
    }

    /// Returns the next monotonic user `turn_NNN` counter strictly greater than any existing
    /// `turn_NNN` in this session's transcript so reconnects never collide `turn_001` IDs.
    pub fn next_turn_counter(&self, session_id: &str) -> u64 {
        let guard = self.inner.read().unwrap();
        let max_seen = guard
            .sessions
            .get(session_id)
            .map(|rec| {
                rec.transcript
                    .iter()
                    .filter_map(|e| e.turn_id.strip_prefix("turn_")?.parse::<u64>().ok())
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        max_seen + 1
    }

    /// Creates or advances a session turn, anchoring the turn's speculation timeout clock
    /// strictly to `dispatched_at_ms` (when the user request is dispatched).
    pub fn upsert_session_with_dispatch(
        &self,
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        dispatched_at_ms: u64,
        turn_patch: Option<&SpeculationTimeoutPatch>,
    ) {
        let sid = session_id.into();
        let tid = turn_id.into();
        let mut guard = self.inner.write().unwrap();
        let def_scenario = guard.default_scenario.clone();
        let def_voice = guard.default_voice_config.clone();
        let def_tt = guard.default_turn_taking.clone();
        guard
            .sessions
            .entry(sid.clone())
            .and_modify(|rec| {
                rec.connected = true;
                if rec.revision.snapshot().turn_id != tid {
                    rec.revision = RevisionController::new(&sid, &tid);
                    let cfg = turn_patch
                        .and_then(|p| rec.default_speculation_config.with_overrides(p).ok())
                        .unwrap_or_else(|| rec.default_speculation_config.clone());
                    rec.speculation =
                        TurnSpeculationTracker::new(tid.clone(), dispatched_at_ms, cfg);
                } else if let Some(p) = turn_patch {
                    let _ = rec.speculation.apply_turn_patch(p);
                }
            })
            .or_insert_with(|| {
                let default_cfg = SpeculationTimeoutConfig::default();
                let turn_cfg = turn_patch
                    .and_then(|p| default_cfg.with_overrides(p).ok())
                    .unwrap_or_else(|| default_cfg.clone());
                SessionRecord {
                    session_id: sid.clone(),
                    connected: true,
                    floor_state: FloorState::Listening,
                    steering_guidance: None,
                    scenario: def_scenario,
                    voice_config: def_voice,
                    turn_taking: def_tt,
                    revision: RevisionController::new(sid, tid.clone()),
                    default_speculation_config: default_cfg,
                    speculation: TurnSpeculationTracker::new(tid, dispatched_at_ms, turn_cfg),
                    late_results: Vec::new(),
                    transcript: Vec::new(),
                }
            });
    }

    pub fn configure_speculation(
        &self,
        session_id: &str,
        turn_id: Option<&str>,
        patch: SpeculationTimeoutPatch,
    ) -> Result<SpeculationSnapshot, String> {
        let snap = {
            let mut guard = self.inner.write().unwrap();
            let Some(rec) = guard.sessions.get_mut(session_id) else {
                return Err(format!("unknown session_id `{session_id}`"));
            };
            match turn_id {
                Some(tid) => {
                    if rec.speculation.turn_id() != tid {
                        return Err(format!(
                            "active turn is `{}`, cannot override turn `{tid}`",
                            rec.speculation.turn_id()
                        ));
                    }
                    rec.speculation.apply_turn_patch(&patch)?;
                }
                None => {
                    rec.default_speculation_config =
                        rec.default_speculation_config.with_overrides(&patch)?;
                    rec.speculation.apply_turn_patch(&patch)?;
                }
            }
            let snap = rec.speculation.snapshot();
            guard.broadcast_cmd(McpEngineCommand::SpeculationConfigured {
                session_id: session_id.to_string(),
                turn_id: turn_id.map(ToOwned::to_owned),
                patch,
            });
            snap
        };

        self.publish_event(
            session_id,
            "speculation.configured",
            json!({
                "turn_id": turn_id,
                "speculation": snap,
            }),
        );
        Ok(snap)
    }

    pub fn sync_speculation_tracker(&self, session_id: &str, tracker: TurnSpeculationTracker) {
        let mut guard = self.inner.write().unwrap();
        if let Some(rec) = guard.sessions.get_mut(session_id) {
            rec.speculation = tracker;
        }
    }

    pub fn poll_speculation_deadlines(
        &self,
        session_id: &str,
        now_ms: u64,
    ) -> Vec<SpeculationTransition> {
        let transitions = {
            let mut guard = self.inner.write().unwrap();
            let Some(rec) = guard.sessions.get_mut(session_id) else {
                return Vec::new();
            };
            rec.speculation.poll_deadlines(now_ms)
        };
        for tr in &transitions {
            match tr {
                SpeculationTransition::EnteredWindingDown { .. } => {
                    if let Ok(v) = serde_json::to_value(tr) {
                        self.publish_event(session_id, "speculation.winding_down", v);
                    }
                }
                SpeculationTransition::EnteredTimedOut { .. } => {
                    if let Ok(v) = serde_json::to_value(tr) {
                        self.publish_event(session_id, "speculation.timed_out", v);
                    }
                }
                _ => {}
            }
        }
        transitions
    }

    pub fn late_results(&self, session_id: &str) -> Option<Vec<LateAgentResult>> {
        let guard = self.inner.read().unwrap();
        guard.sessions.get(session_id).map(|r| r.late_results.clone())
    }

    pub fn set_floor_state(&self, session_id: &str, floor_state: FloorState) {
        let mut guard = self.inner.write().unwrap();
        if let Some(rec) = guard.sessions.get_mut(session_id) {
            rec.floor_state = floor_state;
        }
    }

    pub fn sync_revision_controller(&self, session_id: &str, revision: RevisionController) {
        let mut guard = self.inner.write().unwrap();
        if let Some(rec) = guard.sessions.get_mut(session_id) {
            rec.revision = revision;
        }
    }

    pub fn record_user_hypothesis(&self, hyp: &SpeechHypothesis) {
        let event_type = match hyp.stability {
            qv_core::HypothesisStability::Partial => "speech.partial",
            qv_core::HypothesisStability::Stable | qv_core::HypothesisStability::Final => {
                "speech.final"
            }
        };
        let is_final = event_type == "speech.final";
        let maybe_persist = {
            let mut guard = self.inner.write().unwrap();
            if let Some(rec) = guard.sessions.get_mut(&hyp.session_id) {
                if let Some(idx) = rec
                    .transcript
                    .iter()
                    .rposition(|e| {
                        e.role == "user" && e.turn_id == hyp.utterance_id && !e.final_segment
                    })
                {
                    if is_final && hyp.text.trim().is_empty() {
                        rec.transcript.remove(idx);
                    } else {
                        rec.transcript[idx].text.clone_from(&hyp.text);
                        rec.transcript[idx].final_segment = is_final;
                        rec.transcript[idx].timestamp_ms = hyp.end_ms;
                    }
                } else if !hyp.text.trim().is_empty() {
                    rec.transcript.push(TranscriptTurnEntry {
                        role: "user".to_string(),
                        turn_id: hyp.utterance_id.clone(),
                        speaker_id: hyp.speaker_id.clone(),
                        text: hyp.text.clone(),
                        final_segment: is_final,
                        timestamp_ms: hyp.end_ms,
                    });
                }
            }
            is_final.then(|| guard.to_persisted_state())
        };
        if let Some(snap) = maybe_persist {
            self.persist_snapshot(&snap);
        }
        if let Ok(val) = serde_json::to_value(hyp) {
            self.publish_event(&hyp.session_id, event_type, val);
        }
    }

    /// Finalizes (or cleans up if empty) the most recent open `final_segment == false` user
    /// transcript entry when `EndpointReached` falls back to `latest_partial` or flushes empty.
    pub fn finalize_open_user_utterance(
        &self,
        session_id: &str,
        final_text: &str,
        timestamp_ms: u64,
    ) {
        let trimmed = final_text.trim();
        let maybe_persist = {
            let mut guard = self.inner.write().unwrap();
            let mut changed = false;
            if let Some(rec) = guard.sessions.get_mut(session_id)
                && let Some(idx) = rec
                    .transcript
                    .iter()
                    .rposition(|e| e.role == "user" && !e.final_segment)
            {
                if trimmed.is_empty() {
                    rec.transcript.remove(idx);
                } else {
                    rec.transcript[idx].text = trimmed.to_string();
                    rec.transcript[idx].final_segment = true;
                    rec.transcript[idx].timestamp_ms = timestamp_ms;
                }
                changed = true;
            }
            changed.then(|| guard.to_persisted_state())
        };
        if let Some(snap) = maybe_persist {
            self.persist_snapshot(&snap);
        }
    }

    pub fn record_assistant_committed(
        &self,
        session_id: &str,
        turn_id: &str,
        clause_id: u64,
        text: &str,
        timestamp_ms: u64,
    ) {
        let snap = {
            let mut guard = self.inner.write().unwrap();
            if let Some(rec) = guard.sessions.get_mut(session_id) {
                if let Some(existing) = rec
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|e| e.role == "assistant" && e.turn_id == turn_id)
                {
                    if !existing.text.is_empty() {
                        existing.text.push(' ');
                    }
                    existing.text.push_str(text.trim());
                    existing.final_segment = true;
                    existing.timestamp_ms = timestamp_ms;
                } else if !text.trim().is_empty() {
                    rec.transcript.push(TranscriptTurnEntry {
                        role: "assistant".to_string(),
                        turn_id: turn_id.to_string(),
                        speaker_id: Some("quixivoice".to_string()),
                        text: text.trim().to_string(),
                        final_segment: true,
                        timestamp_ms,
                    });
                }
            }
            guard.to_persisted_state()
        };
        self.persist_snapshot(&snap);
        self.publish_event(
            session_id,
            "assistant.committed",
            json!({
                "turn_id": turn_id,
                "clause_id": clause_id,
                "text": text,
            }),
        );
    }

    pub fn publish_event(
        &self,
        session_id: impl Into<String>,
        event_type: impl Into<String>,
        payload: Value,
    ) -> u64 {
        let sid = session_id.into();
        let etype = event_type.into();
        let seq = {
            let mut guard = self.inner.write().unwrap();
            let cursor = guard.events.publish(sid.clone(), etype.clone(), payload.clone());
            SequencedEvent {
                cursor,
                session_id: sid,
                event_type: etype,
                payload,
            }
        };
        let cursor = seq.cursor;
        let _ = self.sse_tx.send(seq);
        cursor
    }

    pub fn subscribe_sse(&self) -> broadcast::Receiver<SequencedEvent> {
        self.sse_tx.subscribe()
    }

    pub fn list_sessions(&self) -> Vec<SessionSummary> {
        let guard = self.inner.read().unwrap();
        let mut out: Vec<SessionSummary> = guard
            .sessions
            .values()
            .map(|rec| {
                let snap = rec.revision.snapshot();
                SessionSummary {
                    session_id: rec.session_id.clone(),
                    active_turn_id: snap.turn_id,
                    floor_state: rec.floor_state,
                    speculation_state: rec.speculation.state(),
                    applied_revision_id: snap.applied_revision_id,
                }
            })
            .collect();
        out.sort_by(|a, b| a.session_id.cmp(&b.session_id));
        out
    }

    pub fn get_session(&self, session_id: &str) -> Option<SessionDetail> {
        let guard = self.inner.read().unwrap();
        let rec = guard.sessions.get(session_id)?;
        Some(SessionDetail {
            session_id: rec.session_id.clone(),
            active_turn_id: rec.revision.snapshot().turn_id,
            floor_state: rec.floor_state,
            steering_guidance: rec.steering_guidance.clone(),
            scenario: rec.scenario.clone(),
            voice_config: rec.voice_config.clone(),
            turn_taking: rec.turn_taking.clone(),
            active_facts: rec.revision.active_facts().to_vec(),
            speech_plan: rec.revision.snapshot(),
            speculation: rec.speculation.snapshot(),
            default_speculation_config: rec.default_speculation_config.clone(),
            late_results_count: rec.late_results.len(),
            latest_event_cursor: guard.events.latest_cursor(),
        })
    }

    pub fn speech_state(&self, session_id: &str) -> Option<SpeechPlanSnapshot> {
        let guard = self.inner.read().unwrap();
        guard.sessions.get(session_id).map(|r| r.revision.snapshot())
    }

    pub fn transcript(&self, session_id: &str) -> Option<Vec<TranscriptTurnEntry>> {
        let guard = self.inner.read().unwrap();
        guard.sessions.get(session_id).map(|r| r.transcript.clone())
    }

    pub fn latest_event_cursor(&self) -> u64 {
        self.inner.read().unwrap().events.latest_cursor()
    }

    pub fn read_events_since(
        &self,
        session_id: Option<&str>,
        after_cursor: u64,
    ) -> Vec<SequencedEvent> {
        let guard = self.inner.read().unwrap();
        match session_id {
            Some(sid) => guard.events.read_session_since(sid, after_cursor),
            None => guard.events.read_since(after_cursor),
        }
    }

    /// Awaits one or more matching `SequencedEvent`s strictly after `after_cursor` (replaying from
    /// the in-memory `EventRingBuffer` first with zero race window before awaiting `sse_tx`).
    pub async fn wait_for_events(
        &self,
        session_id: Option<&str>,
        after_cursor: Option<u64>,
        event_types: &[String],
        max_events: usize,
        timeout_ms: Option<u64>,
    ) -> Value {
        let max_events = max_events.clamp(1, 128);
        let mut rx = self.subscribe_sse();
        let baseline = after_cursor.unwrap_or_else(|| self.latest_event_cursor());

        let matches_filter = |ev: &SequencedEvent| -> bool {
            if ev.cursor <= baseline {
                return false;
            }
            if let Some(sid) = session_id.filter(|s| !s.is_empty() && *s != "*")
                && ev.session_id != sid
            {
                return false;
            }
            if !event_types.is_empty() && !event_types.iter().any(|t| t == &ev.event_type) {
                return false;
            }
            true
        };

        let mut buffered: Vec<SequencedEvent> = self
            .read_events_since(session_id.filter(|s| !s.is_empty() && *s != "*"), baseline)
            .into_iter()
            .filter(matches_filter)
            .take(max_events)
            .collect();

        if !buffered.is_empty() {
            let next_cursor = buffered.last().map(|e| e.cursor).unwrap_or(baseline);
            return json!({
                "status": "events_ready",
                "after_cursor": baseline,
                "next_cursor": next_cursor,
                "latest_cursor": self.latest_event_cursor(),
                "events": buffered,
            });
        }

        let wait_fut = async {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if matches_filter(&ev) {
                            buffered.push(ev);
                            break true;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let caught_up: Vec<SequencedEvent> = self
                            .read_events_since(
                                session_id.filter(|s| !s.is_empty() && *s != "*"),
                                baseline,
                            )
                            .into_iter()
                            .filter(matches_filter)
                            .take(max_events)
                            .collect();
                        if !caught_up.is_empty() {
                            buffered = caught_up;
                            break true;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break false,
                }
            }
        };

        let got_event = match timeout_ms {
            Some(ms) => tokio::time::timeout(std::time::Duration::from_millis(ms), wait_fut)
                .await
                .unwrap_or(false),
            None => wait_fut.await,
        };

        let latest = self.latest_event_cursor();
        if got_event && !buffered.is_empty() {
            let next_cursor = buffered.last().map(|e| e.cursor).unwrap_or(latest);
            json!({
                "status": "events_ready",
                "after_cursor": baseline,
                "next_cursor": next_cursor,
                "latest_cursor": latest,
                "events": buffered,
            })
        } else {
            json!({
                "status": "timeout",
                "after_cursor": baseline,
                "next_cursor": baseline,
                "latest_cursor": latest,
                "events": [],
            })
        }
    }

    /// Awaits the next spoken user turn (`turn.awaiting_mcp` or optionally `turn.completed_locally`)
    /// strictly after `after_cursor`, checking the ring buffer first so turns between tool calls are never missed.
    pub async fn wait_for_next_turn(
        &self,
        session_id: Option<&str>,
        after_cursor: Option<u64>,
        include_direct: bool,
        timeout_ms: Option<u64>,
    ) -> Value {
        let mut rx = self.subscribe_sse();
        let baseline = after_cursor.unwrap_or_else(|| self.latest_event_cursor());
        let sid_filter = session_id.filter(|s| !s.is_empty() && *s != "*");

        let is_target_turn_event = |ev: &SequencedEvent| -> bool {
            if ev.cursor <= baseline {
                return false;
            }
            if let Some(sid) = sid_filter
                && ev.session_id != sid
            {
                return false;
            }
            ev.event_type == "turn.awaiting_mcp"
                || (include_direct && ev.event_type == "turn.completed_locally")
        };

        let build_turn_payload = |ev: SequencedEvent, burst: &[SequencedEvent]| -> Value {
            let turn_id = ev
                .payload
                .get("turn_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let raw_user_text = ev
                .payload
                .get("user_text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let hold_or_response = ev
                .payload
                .get("hold_text")
                .or_else(|| ev.payload.get("response_text"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let silent_passthrough = ev
                .payload
                .get("silent_passthrough")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let needs_inject = ev.event_type == "turn.awaiting_mcp";
            let route = if silent_passthrough {
                "silent_hold"
            } else if needs_inject {
                "hold"
            } else {
                "direct"
            };
            // Exclude verbose `speech.partial` spam and cap at the last 12 key events so
            // `turn_wait_next` always returns a compact (< 2 KB) inline MCP payload!
            let non_partial: Vec<SequencedEvent> = self
                .read_events_since(Some(&ev.session_id), baseline)
                .into_iter()
                .filter(|e| e.cursor <= ev.cursor && e.event_type != "speech.partial")
                .collect();

            // Coalesce any unanswered `turn.awaiting_mcp` utterances in this burst that were
            // immediately superseded by the user continuing to speak (`turn_N` -> `turn_N+1`).
            let mut coalesced_turn_ids: Vec<String> = Vec::new();
            let user_text = if needs_inject && burst.len() > 1 {
                let mut parts: Vec<String> = Vec::new();
                for b_ev in burst {
                    if b_ev.session_id != ev.session_id || b_ev.event_type != "turn.awaiting_mcp" {
                        continue;
                    }
                    let b_tid = b_ev
                        .payload
                        .get("turn_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let was_answered = non_partial.iter().any(|x| {
                        x.event_type == "context.accepted"
                            && x.payload.get("turn_id").and_then(Value::as_str) == Some(b_tid)
                    });
                    if b_ev.cursor == ev.cursor || !was_answered {
                        let txt = b_ev
                            .payload
                            .get("user_text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .trim();
                        if !txt.is_empty() {
                            parts.push(txt.to_string());
                        }
                        if !b_tid.is_empty() {
                            coalesced_turn_ids.push(b_tid.to_string());
                        }
                    }
                }
                if parts.is_empty() {
                    raw_user_text
                } else {
                    parts.join(" ")
                }
            } else {
                if !turn_id.is_empty() {
                    coalesced_turn_ids.push(turn_id.clone());
                }
                raw_user_text
            };

            let skip_ev = non_partial.len().saturating_sub(12);
            let recent_events: Vec<SequencedEvent> =
                non_partial.into_iter().skip(skip_ev).collect();

            let recent_transcript = self
                .transcript(&ev.session_id)
                .map(|t| {
                    let clean: Vec<TranscriptTurnEntry> = t
                        .into_iter()
                        .filter(|e| {
                            !e.text.trim().is_empty() && (e.role != "user" || e.final_segment)
                        })
                        .collect();
                    let skip_t = clean.len().saturating_sub(8);
                    clean.into_iter().skip(skip_t).collect::<Vec<_>>()
                })
                .unwrap_or_default();

            let session_summary = self.get_session(&ev.session_id).map(|s| {
                json!({
                    "active_turn_id": s.active_turn_id,
                    "floor_state": s.floor_state,
                    "speculation_state": s.speculation.state,
                    "soft_timeout_ms": s.speculation.config.soft_timeout_ms,
                    "hard_timeout_ms": s.speculation.config.hard_timeout_ms,
                    "voice_label": s.voice_config.voice_label.or(s.voice_config.voice_id),
                })
            });

            json!({
                "status": "utterance_ready",
                "cursor": ev.cursor,
                "next_after_cursor": ev.cursor,
                "latest_cursor": self.latest_event_cursor(),
                "session_id": ev.session_id,
                "turn_id": turn_id,
                "coalesced_turn_ids": coalesced_turn_ids,
                "event_type": ev.event_type,
                "route": route,
                "silent_passthrough": silent_passthrough,
                "needs_context_inject": needs_inject,
                "user_text": user_text,
                "spoken_text": hold_or_response,
                "recent_transcript": recent_transcript,
                "recent_events": recent_events,
                "session": session_summary,
            })
        };

        let buffered_turns: Vec<SequencedEvent> = self
            .read_events_since(sid_filter, baseline)
            .into_iter()
            .filter(is_target_turn_event)
            .collect();
        if let Some(latest_turn) = buffered_turns.last().cloned() {
            return build_turn_payload(latest_turn, &buffered_turns);
        }

        let wait_fut = async {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if is_target_turn_event(&ev) {
                            break Some(ev);
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if let Some(caught_up) = self
                            .read_events_since(sid_filter, baseline)
                            .into_iter()
                            .rfind(is_target_turn_event)
                        {
                            break Some(caught_up);
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break None,
                }
            }
        };

        let matched = match timeout_ms {
            Some(ms) => tokio::time::timeout(std::time::Duration::from_millis(ms), wait_fut)
                .await
                .unwrap_or(None),
            None => wait_fut.await,
        };

        match matched {
            Some(ev) => {
                let burst: Vec<SequencedEvent> = self
                    .read_events_since(Some(&ev.session_id), baseline)
                    .into_iter()
                    .filter(is_target_turn_event)
                    .collect();
                let target = burst.last().cloned().unwrap_or(ev);
                build_turn_payload(target, &burst)
            }
            None => json!({
                "status": "timeout",
                "after_cursor": baseline,
                "next_after_cursor": baseline,
                "latest_cursor": self.latest_event_cursor(),
            }),
        }
    }

    pub fn inject_context(
        &self,
        injection: ContextInjection,
        now_ms: u64,
    ) -> Result<InjectionOutcome, String> {
        if injection.facts.len() > MAX_FACTS_PER_INJECTION {
            return Err(format!(
                "context.inject exceeds maximum facts ({} > {})",
                injection.facts.len(),
                MAX_FACTS_PER_INJECTION
            ));
        }
        for fact in &injection.facts {
            if fact.text.chars().count() > MAX_FACT_TEXT_CHARS {
                return Err(format!(
                    "injected fact exceeds {} characters",
                    MAX_FACT_TEXT_CHARS
                ));
            }
        }
        if let Some(resp) = &injection.response_text
            && resp.chars().count() > MAX_FACT_TEXT_CHARS
        {
            return Err(format!(
                "response_text exceeds {} characters",
                MAX_FACT_TEXT_CHARS
            ));
        }

        let (outcome, spec_transitions, hydrated_tr, stale_record, proactive_fallback) = {
            let mut guard = self.inner.write().unwrap();
            let Some(rec) = guard.sessions.get_mut(&injection.session_id) else {
                return Err(format!("unknown session_id `{}`", injection.session_id));
            };

            let non_empty_resp = injection
                .response_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);

            // If this injection targets the active turn, check the turn's speech deadline first!
            if injection.turn_id == rec.speculation.turn_id() {
                let deadline_transitions = rec.speculation.poll_deadlines(now_ms);
                let post_poll_state = rec.speculation.state();
                match rec.speculation.on_agent_response(now_ms) {
                    Ok(hydrated) => {
                        let outcome = rec
                            .revision
                            .apply_context_injection(injection.clone(), now_ms)
                            .map_err(|e: RevisionError| e.to_string())?;
                        if let Some(g) = &injection.guidance {
                            rec.steering_guidance = Some(g.clone());
                        }
                        if matches!(outcome, InjectionOutcome::Accepted { .. }) {
                            guard.broadcast_cmd(McpEngineCommand::ContextInjected {
                                injection: injection.clone(),
                                outcome: outcome.clone(),
                            });
                        }
                        (outcome, deadline_transitions, hydrated, None, None)
                    }
                    Err(late_policy) => {
                        let elapsed = rec.speculation.elapsed_since_dispatch_ms(now_ms);
                        let hard_timeout_ms = rec.speculation.config().hard_timeout_ms;
                        if injection.deliver_if_stale
                            && !injection.is_silent_dismissal()
                            && let Some(text) = non_empty_resp
                        {
                            let req = ProactiveSpeechRequest {
                                session_id: injection.session_id.clone(),
                                text,
                                interrupt_if_speaking: false,
                                turn_id: None,
                                extend_hard_timeout_ms: None,
                            };
                            guard.broadcast_cmd(McpEngineCommand::ProactiveSay {
                                request: req.clone(),
                            });
                            (
                                InjectionOutcome::DeliveredProactively {
                                    turn_id: injection.turn_id.clone(),
                                    elapsed_ms: elapsed,
                                },
                                deadline_transitions,
                                None,
                                None,
                                Some(req),
                            )
                        } else if post_poll_state == SpeculationState::Interrupted {
                            (
                                InjectionOutcome::InterruptedTurn {
                                    turn_id: injection.turn_id.clone(),
                                    elapsed_ms: elapsed,
                                },
                                deadline_transitions,
                                None,
                                None,
                                None,
                            )
                        } else {
                            let late_rec = LateAgentResult {
                                turn_id: injection.turn_id.clone(),
                                revision_id: injection.revision_id,
                                arrived_after_dispatch_ms: elapsed,
                                hard_timeout_ms,
                                policy_applied: late_policy,
                                facts: injection.facts.clone(),
                                response_text: injection.response_text.clone(),
                                guidance: injection.guidance.clone(),
                            };
                            rec.late_results.push(late_rec.clone());
                            (
                                InjectionOutcome::StaleAfterTimeout {
                                    turn_id: injection.turn_id.clone(),
                                    elapsed_ms: elapsed,
                                    hard_timeout_ms,
                                    late_result_policy: late_policy,
                                },
                                deadline_transitions,
                                None,
                                Some(late_rec),
                                None,
                            )
                        }
                    }
                }
            } else if injection.deliver_if_stale
                && !injection.is_silent_dismissal()
                && !matches!(
                    rec.speculation.state(),
                    SpeculationState::Speculating | SpeculationState::WindingDown
                )
                && let Some(text) = non_empty_resp
            {
                let req = ProactiveSpeechRequest {
                    session_id: injection.session_id.clone(),
                    text,
                    interrupt_if_speaking: false,
                    turn_id: None,
                    extend_hard_timeout_ms: None,
                };
                guard.broadcast_cmd(McpEngineCommand::ProactiveSay {
                    request: req.clone(),
                });
                (
                    InjectionOutcome::DeliveredProactively {
                        turn_id: injection.turn_id.clone(),
                        elapsed_ms: 0,
                    },
                    Vec::new(),
                    None,
                    None,
                    Some(req),
                )
            } else {
                let outcome = rec
                    .revision
                    .apply_context_injection(injection.clone(), now_ms)
                    .map_err(|e: RevisionError| e.to_string())?;
                if matches!(outcome, InjectionOutcome::Accepted { .. }) {
                    guard.broadcast_cmd(McpEngineCommand::ContextInjected {
                        injection: injection.clone(),
                        outcome: outcome.clone(),
                    });
                }
                (outcome, Vec::new(), None, None, None)
            }
        };

        for tr in &spec_transitions {
            match tr {
                SpeculationTransition::EnteredWindingDown { .. } => {
                    if let Ok(v) = serde_json::to_value(tr) {
                        self.publish_event(&injection.session_id, "speculation.winding_down", v);
                    }
                }
                SpeculationTransition::EnteredTimedOut { .. } => {
                    if let Ok(v) = serde_json::to_value(tr) {
                        self.publish_event(&injection.session_id, "speculation.timed_out", v);
                    }
                }
                _ => {}
            }
        }

        if let Some(req) = proactive_fallback {
            self.publish_event(
                &req.session_id,
                "speech.say_queued",
                serde_json::to_value(&req).unwrap_or_default(),
            );
            return Ok(outcome);
        }

        if let Some(late) = stale_record {
            if let Ok(v) = serde_json::to_value(&late) {
                self.publish_event(&injection.session_id, "context.stale", v);
            }
            return Ok(outcome);
        }

        if let Some(htr) = hydrated_tr
            && let Ok(v) = serde_json::to_value(&htr)
        {
            self.publish_event(&injection.session_id, "speculation.hydrated", v);
        }

        if matches!(outcome, InjectionOutcome::Accepted { .. })
            && let Ok(payload) = serde_json::to_value(&injection)
        {
            self.publish_event(&injection.session_id, "context.accepted", payload);
        }
        Ok(outcome)
    }

    pub fn steer_dialogue(&self, session_id: &str, guidance: String) -> Result<(), String> {
        if guidance.chars().count() > MAX_FACT_TEXT_CHARS {
            return Err(format!(
                "dialogue.steer guidance exceeds {} characters",
                MAX_FACT_TEXT_CHARS
            ));
        }
        {
            let mut guard = self.inner.write().unwrap();
            let Some(rec) = guard.sessions.get_mut(session_id) else {
                return Err(format!("unknown session_id `{session_id}`"));
            };
            rec.steering_guidance = Some(guidance.clone());
            guard.broadcast_cmd(McpEngineCommand::DialogueSteered {
                session_id: session_id.to_string(),
                guidance: guidance.clone(),
            });
        }
        self.publish_event(
            session_id,
            "dialogue.steered",
            json!({ "guidance": guidance }),
        );
        Ok(())
    }

    pub fn interrupt_speech(
        &self,
        session_id: &str,
        reason: Option<String>,
    ) -> Result<(usize, usize), String> {
        let dropped = {
            let mut guard = self.inner.write().unwrap();
            let Some(rec) = guard.sessions.get_mut(session_id) else {
                return Err(format!("unknown session_id `{session_id}`"));
            };
            let dropped = rec.revision.cancel_uncommitted_on_barge_in();
            rec.floor_state = FloorState::Yielding;
            let _ = rec.speculation.on_interrupted(
                unix_now_ms(),
                reason.as_deref().unwrap_or("mcp_speech_interrupt"),
            );
            guard.broadcast_cmd(McpEngineCommand::SpeechInterrupted {
                session_id: session_id.to_string(),
                reason: reason.clone(),
            });
            dropped
        };
        self.publish_event(
            session_id,
            "assistant.interrupted",
            json!({
                "reason": reason,
                "discarded_buffered": dropped.0,
                "discarded_planned": dropped.1,
            }),
        );
        Ok(dropped)
    }

    /// Configures the scenario (persona, capabilities, routing mode, greeting, pinned facts) for a
    /// specific session or globally across all active & future sessions (`session_id = None` or `"*"`).
    pub fn configure_scenario(
        &self,
        session_id: Option<&str>,
        patch: ScenarioPatch,
        speak_greeting_now: bool,
    ) -> Result<(Option<String>, ScenarioConfig), String> {
        let target_sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*")
            .map(ToOwned::to_owned);

        let (effective_scenario, proactive_req, event_sid, persist_snap) = {
            let mut guard = self.inner.write().unwrap();
            let single_session = guard.sessions.len() <= 1;
            let scenario_out = match &target_sid {
                Some(sid) => {
                    if let Some(rec) = guard.sessions.get_mut(sid) {
                        rec.scenario.apply_patch(&patch);
                        let cloned = rec.scenario.clone();
                        if single_session {
                            guard.default_scenario = cloned.clone();
                        }
                        cloned
                    } else {
                        // Session has not connected yet: update global default so it inherits on connect!
                        guard.default_scenario.apply_patch(&patch);
                        guard.default_scenario.clone()
                    }
                }
                None => {
                    guard.default_scenario.apply_patch(&patch);
                    let updated = guard.default_scenario.clone();
                    for rec in guard.sessions.values_mut() {
                        rec.scenario.apply_patch(&patch);
                    }
                    updated
                }
            };

            guard.broadcast_cmd(McpEngineCommand::ScenarioConfigured {
                session_id: target_sid.clone(),
                scenario: scenario_out.clone(),
            });

            let greet_req = if speak_greeting_now {
                if let Some(greet) = scenario_out.greeting.as_deref().filter(|g| !g.is_empty()) {
                    let resolved_sid = target_sid
                        .clone()
                        .or_else(|| guard.sessions.keys().next().cloned());
                    resolved_sid.map(|sid| ProactiveSpeechRequest {
                        session_id: sid,
                        text: greet.to_string(),
                        interrupt_if_speaking: false,
                        turn_id: None,
                        extend_hard_timeout_ms: None,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(req) = &greet_req {
                guard.broadcast_cmd(McpEngineCommand::ProactiveSay {
                    request: req.clone(),
                });
            }

            let ev_sid = target_sid
                .clone()
                .unwrap_or_else(|| "*".to_string());
            let snap = guard.to_persisted_state();
            (scenario_out, greet_req, ev_sid, snap)
        };
        self.persist_snapshot(&persist_snap);

        self.publish_event(
            event_sid,
            "scenario.configured",
            json!({
                "scenario": effective_scenario,
                "greeting_queued": proactive_req.is_some(),
            }),
        );
        Ok((target_sid, effective_scenario))
    }

    /// Pins, updates, removes, or clears persistent session facts so Gemma 4 E2B can answer short
    /// questions about them locally in `[DIRECT]` mode without round-tripping to MCP.
    pub fn pin_context(
        &self,
        session_id: Option<&str>,
        facts: &[PinnedFact],
        remove_keys: &[String],
        clear: bool,
    ) -> Result<Vec<PinnedFact>, String> {
        let target_sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*")
            .map(ToOwned::to_owned);

        let (updated_scenario, ev_sid, persist_snap) = {
            let mut guard = self.inner.write().unwrap();
            let single_session = guard.sessions.len() <= 1;
            let apply_pin = |sc: &mut ScenarioConfig| {
                if clear {
                    sc.pinned_facts.clear();
                }
                if !remove_keys.is_empty() {
                    sc.remove_pinned_keys(remove_keys);
                }
                if !facts.is_empty() {
                    sc.upsert_pinned_facts(facts);
                }
            };

            let sc_out = match &target_sid {
                Some(sid) => {
                    if let Some(rec) = guard.sessions.get_mut(sid) {
                        apply_pin(&mut rec.scenario);
                        let cloned = rec.scenario.clone();
                        if single_session {
                            guard.default_scenario = cloned.clone();
                        }
                        cloned
                    } else {
                        apply_pin(&mut guard.default_scenario);
                        guard.default_scenario.clone()
                    }
                }
                None => {
                    apply_pin(&mut guard.default_scenario);
                    for rec in guard.sessions.values_mut() {
                        apply_pin(&mut rec.scenario);
                    }
                    guard.default_scenario.clone()
                }
            };

            guard.broadcast_cmd(McpEngineCommand::ScenarioConfigured {
                session_id: target_sid.clone(),
                scenario: sc_out.clone(),
            });
            let ev_sid = target_sid.unwrap_or_else(|| "*".to_string());
            let snap = guard.to_persisted_state();
            (sc_out, ev_sid, snap)
        };
        self.persist_snapshot(&persist_snap);

        let pinned = updated_scenario.pinned_facts.clone();
        self.publish_event(
            ev_sid,
            "context.pinned",
            json!({ "pinned_facts": pinned }),
        );
        Ok(pinned)
    }

    /// Live-configures Ming 3.0 TTS voice preset (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`),
    /// zero-shot reference WAV, style instruction, and word-boundary pronunciation rules.
    pub fn configure_voice(
        &self,
        session_id: Option<&str>,
        patch: VoiceConfigPatch,
    ) -> Result<VoiceSessionConfig, String> {
        if let Some(Some(vid)) = &patch.voice_id {
            let trimmed = vid.trim();
            if !trimmed.is_empty() && !SUPPORTED_VOICE_IDS.contains(&trimmed) {
                return Err(format!(
                    "unsupported voice_id `{trimmed}`; supported presets: {}",
                    SUPPORTED_VOICE_IDS.join(", ")
                ));
            }
        }
        if let Some(Some(wav)) = &patch.voice_ref_wav {
            let trimmed = wav.trim();
            if !trimmed.is_empty() && !std::path::Path::new(trimmed).exists() {
                return Err(format!("voice_ref_wav file does not exist: `{trimmed}`"));
            }
        }

        let target_sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*")
            .map(ToOwned::to_owned);

        let (vc_out, ev_sid, persist_snap) = {
            let mut guard = self.inner.write().unwrap();
            let single_session = guard.sessions.len() <= 1;
            let vc = match &target_sid {
                Some(sid) => {
                    if let Some(rec) = guard.sessions.get_mut(sid) {
                        rec.voice_config.apply_patch(&patch);
                        let cloned = rec.voice_config.clone();
                        if single_session {
                            guard.default_voice_config = cloned.clone();
                        }
                        cloned
                    } else {
                        guard.default_voice_config.apply_patch(&patch);
                        guard.default_voice_config.clone()
                    }
                }
                None => {
                    guard.default_voice_config.apply_patch(&patch);
                    for rec in guard.sessions.values_mut() {
                        rec.voice_config.apply_patch(&patch);
                    }
                    guard.default_voice_config.clone()
                }
            };
            guard.broadcast_cmd(McpEngineCommand::VoiceConfigured {
                session_id: target_sid.clone(),
                voice_config: vc.clone(),
            });
            let snap = guard.to_persisted_state();
            (vc, target_sid.unwrap_or_else(|| "*".to_string()), snap)
        };
        self.persist_snapshot(&persist_snap);

        self.publish_event(
            ev_sid,
            "voice.configured",
            json!({ "voice_config": vc_out }),
        );
        Ok(vc_out)
    }

    /// Live-configures Silero VAD turn-end silence duration, speech start/end thresholds, and barge-in mode.
    pub fn configure_turn_taking(
        &self,
        session_id: Option<&str>,
        patch: TurnTakingPatch,
    ) -> Result<TurnTakingSessionConfig, String> {
        let target_sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*")
            .map(ToOwned::to_owned);

        let (tt_out, ev_sid, persist_snap) = {
            let mut guard = self.inner.write().unwrap();
            let single_session = guard.sessions.len() <= 1;
            let tt = match &target_sid {
                Some(sid) => {
                    if let Some(rec) = guard.sessions.get_mut(sid) {
                        rec.turn_taking.apply_patch(&patch)?;
                        let cloned = rec.turn_taking.clone();
                        if single_session {
                            guard.default_turn_taking = cloned.clone();
                        }
                        cloned
                    } else {
                        guard.default_turn_taking.apply_patch(&patch)?;
                        guard.default_turn_taking.clone()
                    }
                }
                None => {
                    guard.default_turn_taking.apply_patch(&patch)?;
                    for rec in guard.sessions.values_mut() {
                        rec.turn_taking.apply_patch(&patch)?;
                    }
                    guard.default_turn_taking.clone()
                }
            };
            guard.broadcast_cmd(McpEngineCommand::TurnTakingConfigured {
                session_id: target_sid.clone(),
                turn_taking: tt.clone(),
            });
            let snap = guard.to_persisted_state();
            (tt, target_sid.unwrap_or_else(|| "*".to_string()), snap)
        };
        self.persist_snapshot(&persist_snap);

        self.publish_event(
            ev_sid,
            "turn_taking.configured",
            json!({ "turn_taking": tt_out }),
        );
        Ok(tt_out)
    }

    /// Speaks proactively on an active voice session without requiring an open user `turn_id`
    /// (or delivers a mid-turn progress check-in + optional hard-deadline extension).
    pub fn say_proactive(
        &self,
        session_id: Option<&str>,
        text: String,
        interrupt_if_speaking: bool,
        turn_id: Option<String>,
        extend_hard_timeout_ms: Option<u64>,
    ) -> Result<ProactiveSpeechRequest, String> {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return Err("speech.say `text` must not be empty".to_string());
        }
        if trimmed.chars().count() > MAX_FACT_TEXT_CHARS {
            return Err(format!(
                "speech.say `text` exceeds {} characters",
                MAX_FACT_TEXT_CHARS
            ));
        }

        let req = {
            let mut guard = self.inner.write().unwrap();
            let resolved_sid = match session_id.map(str::trim).filter(|s| !s.is_empty()) {
                Some(sid) => {
                    if !guard.sessions.contains_key(sid) {
                        return Err(format!("unknown session_id `{sid}`"));
                    }
                    sid.to_string()
                }
                None => {
                    let connected_ids: Vec<String> = guard
                        .sessions
                        .values()
                        .filter(|r| r.connected)
                        .map(|r| r.session_id.clone())
                        .collect();
                    if connected_ids.len() == 1 {
                        connected_ids.into_iter().next().unwrap()
                    } else if connected_ids.is_empty() && guard.sessions.len() == 1 {
                        guard.sessions.keys().next().unwrap().clone()
                    } else if guard.sessions.is_empty() || connected_ids.is_empty() {
                        return Err("no active voice sessions connected".to_string());
                    } else {
                        return Err(
                            "multiple sessions active; specify `session_id` explicitly".to_string(),
                        );
                    }
                }
            };

            if let Some(extra_ms) = extend_hard_timeout_ms
                && extra_ms > 0
                && let Some(rec) = guard.sessions.get_mut(&resolved_sid)
            {
                let cur_hard = rec.speculation.config().hard_timeout_ms;
                let _ = rec.speculation.apply_turn_patch(&SpeculationTimeoutPatch {
                    hard_timeout_ms: Some(cur_hard.saturating_add(extra_ms)),
                    ..Default::default()
                });
            }

            let req = ProactiveSpeechRequest {
                session_id: resolved_sid,
                text: trimmed,
                interrupt_if_speaking,
                turn_id,
                extend_hard_timeout_ms,
            };
            guard.broadcast_cmd(McpEngineCommand::ProactiveSay {
                request: req.clone(),
            });
            req
        };

        self.publish_event(
            &req.session_id,
            "speech.say_queued",
            serde_json::to_value(&req).unwrap_or_default(),
        );
        Ok(req)
    }
}

#[derive(Clone)]
struct McpHttpState {
    store: Arc<McpSessionStore>,
    config: McpServerConfig,
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

impl JsonRpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Builds the embedded Streamable HTTP MCP Axum router (`POST /mcp`, `GET /mcp` SSE, `DELETE /mcp`, `GET /healthz`).
pub fn build_mcp_router(store: Arc<McpSessionStore>, config: McpServerConfig) -> Router {
    let state = McpHttpState { store, config };
    Router::new()
        .route(
            "/mcp",
            post(handle_mcp_post)
                .get(handle_mcp_sse)
                .delete(|| async { StatusCode::NO_CONTENT }),
        )
        .route("/healthz", get(handle_mcp_healthz))
        .with_state(state)
}

fn check_bearer_auth(headers: &HeaderMap, expected: Option<&str>) -> bool {
    let Some(token) = expected else {
        return true;
    };
    let Some(val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    val.strip_prefix("Bearer ")
        .is_some_and(|provided| provided == token)
}

async fn handle_mcp_healthz(State(state): State<McpHttpState>) -> impl IntoResponse {
    let sessions = state.store.list_sessions().len();
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "protocol": MCP_PROTOCOL_VERSION,
            "active_sessions": sessions,
        })),
    )
}

async fn handle_mcp_sse(headers: HeaderMap, State(state): State<McpHttpState>) -> Response {
    if !check_bearer_auth(&headers, state.config.bearer_token.as_deref()) {
        return (StatusCode::UNAUTHORIZED, "Unauthorized").into_response();
    }

    let rx = state.store.subscribe_sse();
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        match rx.recv().await {
            Ok(ev) => {
                let notif = json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/quixivoice.event",
                    "params": ev,
                });
                let frame = format!("event: message\ndata: {notif}\n\n");
                Some((Ok::<Bytes, Infallible>(Bytes::from(frame)), rx))
            }
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                let warn = json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/quixivoice.lagged",
                    "params": { "skipped": skipped },
                });
                let frame = format!("event: message\ndata: {warn}\n\n");
                Some((Ok::<Bytes, Infallible>(Bytes::from(frame)), rx))
            }
            Err(broadcast::error::RecvError::Closed) => None,
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn handle_mcp_post(
    headers: HeaderMap,
    State(state): State<McpHttpState>,
    body: Bytes,
) -> Response {
    if !check_bearer_auth(&headers, state.config.bearer_token.as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(JsonRpcResponse::err(Value::Null, -32001, "Unauthorized")),
        )
            .into_response();
    }

    if body.len() > state.config.max_request_bytes {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(JsonRpcResponse::err(
                Value::Null,
                -32600,
                "Request payload exceeds max_request_bytes",
            )),
        )
            .into_response();
    }

    let req: JsonRpcRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(JsonRpcResponse::err(
                    Value::Null,
                    -32700,
                    format!("Parse error: {e}"),
                )),
            )
                .into_response();
        }
    };

    if req.jsonrpc != "2.0" {
        return (
            StatusCode::BAD_REQUEST,
            Json(JsonRpcResponse::err(
                req.id.unwrap_or(Value::Null),
                -32600,
                "Expected jsonrpc == \"2.0\"",
            )),
        )
            .into_response();
    }

    // JSON-RPC notifications (no `id`) return HTTP 202 Accepted per MCP Streamable HTTP spec
    let Some(req_id) = req.id else {
        return StatusCode::ACCEPTED.into_response();
    };

    let resp = dispatch_rpc(&state.store, req_id, &req.method, req.params).await;
    (
        StatusCode::OK,
        [("Mcp-Session-Id", "quixivoice-local")],
        Json(resp),
    )
        .into_response()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

async fn dispatch_rpc(
    store: &McpSessionStore,
    id: Value,
    method: &str,
    params: Value,
) -> JsonRpcResponse {
    match method {
        "initialize" => JsonRpcResponse::ok(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": true, "listChanged": false }
                },
                "serverInfo": {
                    "name": "quixivoice-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": concat!(
                    "QuixiVoice real-time full-duplex voice engine MCP workflow:\n",
                    "1. Setup persona & voice: call `scenario_configure` (agent_name, purpose, capabilities, limitations, pinned_facts) ",
                    "and `voice_list` / `voice_search` / `voice_configure` (built-in voice_id, HTTP URL, local path, or laion/6k-diverse-reference-voices __key__). ",
                    "Optionally tune VAD & barge-in via `turn_taking_configure`.\n",
                    "2. Subscribe natively to live turns: call `turn_wait_next` (configured with `background: \"always\"` in mcp_config.json so your turn wakes reactively). ",
                    "Always pass `after_cursor` from the previous `next_after_cursor` response so turns spoken while you are busy are never missed.\n",
                    "3. Respond to `[HOLD]` turns: when `turn_wait_next` returns `needs_context_inject: true`, QuixiVoice has already spoken a brief hold acknowledgment ",
                    "(or stayed silent on `silent_hold`) and is waiting silently. Call `context_inject` with `session_id`, `turn_id`, `revision_id` (e.g. 1), and `response_text` ",
                    "(pass `deliver_if_stale: true` to auto-deliver if the turn just closed, or pass `silent: true` / `response_text: \"\"` to dismiss ambient side-speech silently), ",
                    "then immediately re-arm `turn_wait_next`."
                )
            }),
        ),
        "ping" => JsonRpcResponse::ok(id, json!({})),
        "tools/list" => JsonRpcResponse::ok(id, json!({ "tools": mcp_tool_schemas() })),
        "tools/call" => dispatch_tool_call(store, id, params).await,
        "resources/list" => dispatch_resources_list(store, id),
        "resources/templates/list" => JsonRpcResponse::ok(
            id,
            json!({
                "resourceTemplates": [
                    {
                        "uriTemplate": "quixivoice://sessions/{session_id}/state",
                        "name": "Session State",
                        "mimeType": "application/json"
                    },
                    {
                        "uriTemplate": "quixivoice://sessions/{session_id}/scenario",
                        "name": "Session Scenario & Pinned Facts",
                        "mimeType": "application/json"
                    },
                    {
                        "uriTemplate": "quixivoice://sessions/{session_id}/transcript",
                        "name": "Session Transcript",
                        "mimeType": "application/json"
                    },
                    {
                        "uriTemplate": "quixivoice://sessions/{session_id}/speech",
                        "name": "Committed/Buffered/Planned Speech Horizon",
                        "mimeType": "application/json"
                    },
                    {
                        "uriTemplate": "quixivoice://sessions/{session_id}/events",
                        "name": "Cursor-Sequenced Session Events",
                        "mimeType": "application/json"
                    }
                ]
            }),
        ),
        "resources/read" => dispatch_resource_read(store, id, params),
        _ => JsonRpcResponse::err(id, -32601, format!("Method not found: {method}")),
    }
}

fn parse_pinned_facts_value(v: &Value) -> Result<Vec<PinnedFact>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => serde_json::from_value(Value::Array(items.clone()))
            .map_err(|e| format!("invalid pinned_facts array: {e}")),
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (k, val) in map {
                let text = match val {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                out.push(PinnedFact {
                    key: k.clone(),
                    value: text,
                });
            }
            Ok(out)
        }
        _ => Err("expected `pinned_facts` / `facts` to be an array or object".to_string()),
    }
}

fn parse_pronunciations_value(v: &Value) -> Result<Vec<PronunciationRule>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => serde_json::from_value(Value::Array(items.clone()))
            .map_err(|e| format!("invalid pronunciations array: {e}")),
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (term, val) in map {
                let Some(spoken) = val.as_str() else {
                    return Err(format!(
                        "pronunciation value for `{term}` must be a string"
                    ));
                };
                out.push(PronunciationRule {
                    term: term.clone(),
                    spoken: spoken.to_string(),
                });
            }
            Ok(out)
        }
        _ => Err("expected `pronunciations` to be an object or array".to_string()),
    }
}

fn parse_optional_nullable_string(args: &Value, key: &str) -> Result<Option<Option<String>>, String> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    match v {
        Value::Null => Ok(Some(None)),
        Value::String(s) => Ok(Some(Some(s.clone()))),
        _ => Err(format!("expected `{key}` to be string or null")),
    }
}

async fn dispatch_tool_call(store: &McpSessionStore, id: Value, params: Value) -> JsonRpcResponse {
    let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
        return JsonRpcResponse::err(id, -32602, "Missing tool `name` in tools/call");
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    let wrap_tool_result = |payload: Value, is_error: bool| -> Value {
        json!({
            "content": [{
                "type": "text",
                "text": serde_json::to_string(&payload).unwrap_or_default()
            }],
            "structuredContent": payload,
            "isError": is_error
        })
    };

    let canonical_tool_name = tool_name.replace('.', "_");
    match canonical_tool_name.as_str() {
        tools::SESSIONS_LIST => {
            let sessions = store.list_sessions();
            JsonRpcResponse::ok(id, wrap_tool_result(json!({ "sessions": sessions }), false))
        }
        tools::SESSIONS_GET => {
            let Some(sid) = args.get("session_id").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `session_id`");
            };
            match store.get_session(sid) {
                Some(detail) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(serde_json::to_value(detail).unwrap(), false),
                ),
                None => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(json!({ "error": format!("unknown session `{sid}`") }), true),
                ),
            }
        }
        tools::CONTEXT_INJECT => {
            #[derive(Deserialize)]
            struct InjectArgs {
                session_id: String,
                turn_id: String,
                revision_id: u64,
                #[serde(default)]
                facts: Vec<InjectedFact>,
                #[serde(default)]
                response_text: Option<String>,
                #[serde(default)]
                guidance: Option<String>,
                #[serde(default, alias = "expires_at")]
                expires_at_ms: Option<u64>,
                #[serde(default)]
                silent: bool,
                #[serde(default)]
                deliver_if_stale: bool,
            }
            let parsed: InjectArgs = match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid context.inject arguments: {e}"),
                    );
                }
            };
            let injection = ContextInjection {
                session_id: parsed.session_id,
                turn_id: parsed.turn_id,
                revision_id: parsed.revision_id,
                facts: parsed.facts,
                response_text: parsed.response_text,
                guidance: parsed.guidance,
                expires_at_ms: parsed.expires_at_ms,
                silent: parsed.silent,
                deliver_if_stale: parsed.deliver_if_stale,
            };
            match store.inject_context(injection, unix_now_ms()) {
                Ok(outcome) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(json!({ "outcome": outcome }), false),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::SPECULATION_CONFIGURE => {
            #[derive(Deserialize)]
            struct SpecConfigArgs {
                session_id: String,
                #[serde(default)]
                turn_id: Option<String>,
                #[serde(default)]
                soft_timeout_ms: Option<u64>,
                #[serde(default)]
                hard_timeout_ms: Option<u64>,
                #[serde(default)]
                agent_task_timeout_ms: Option<Option<u64>>,
                #[serde(default)]
                late_result_policy: Option<LateResultPolicy>,
                #[serde(default)]
                fallback_conclusion: Option<String>,
            }
            let parsed: SpecConfigArgs = match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid speculation.configure arguments: {e}"),
                    );
                }
            };
            let patch = SpeculationTimeoutPatch {
                soft_timeout_ms: parsed.soft_timeout_ms,
                hard_timeout_ms: parsed.hard_timeout_ms,
                agent_task_timeout_ms: parsed.agent_task_timeout_ms,
                late_result_policy: parsed.late_result_policy,
                fallback_conclusion: parsed.fallback_conclusion,
            };
            match store.configure_speculation(
                &parsed.session_id,
                parsed.turn_id.as_deref(),
                patch,
            ) {
                Ok(snap) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "configured",
                            "speculation": snap
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::DIALOGUE_STEER => {
            let Some(sid) = args.get("session_id").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `session_id`");
            };
            let Some(guidance) = args.get("guidance").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `guidance`");
            };
            match store.steer_dialogue(sid, guidance.to_string()) {
                Ok(()) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(json!({ "status": "accepted", "session_id": sid }), false),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::SPEECH_STATE => {
            let Some(sid) = args.get("session_id").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `session_id`");
            };
            match store.speech_state(sid) {
                Some(snap) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(serde_json::to_value(snap).unwrap(), false),
                ),
                None => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(json!({ "error": format!("unknown session `{sid}`") }), true),
                ),
            }
        }
        tools::SPEECH_INTERRUPT => {
            let Some(sid) = args.get("session_id").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `session_id`");
            };
            let reason = args
                .get("reason")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            match store.interrupt_speech(sid, reason) {
                Ok((dropped_buf, dropped_plan)) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "interrupted",
                            "discarded_buffered": dropped_buf,
                            "discarded_planned": dropped_plan
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::SCENARIO_CONFIGURE => {
            let session_id = args.get("session_id").and_then(Value::as_str);
            let replace = args.get("replace").and_then(Value::as_bool).unwrap_or(false);
            let speak_greeting_now = args
                .get("speak_greeting_now")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let agent_name = args
                .get("agent_name")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let purpose = match parse_optional_nullable_string(&args, "purpose") {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let tone = match parse_optional_nullable_string(&args, "tone") {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let greeting = match parse_optional_nullable_string(&args, "greeting") {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let capabilities = match args.get("capabilities") {
                Some(Value::Null) | None => None,
                Some(v) => match serde_json::from_value::<Vec<String>>(v.clone()) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("Invalid `capabilities`: {e}"),
                        );
                    }
                },
            };
            let limitations = match args.get("limitations") {
                Some(Value::Null) | None => None,
                Some(v) => match serde_json::from_value::<Vec<String>>(v.clone()) {
                    Ok(l) => Some(l),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("Invalid `limitations`: {e}"),
                        );
                    }
                },
            };
            let routing_mode = match args.get("routing_mode") {
                Some(Value::Null) | None => None,
                Some(v) => match serde_json::from_value::<RoutingMode>(v.clone()) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("Invalid `routing_mode`: {e}"),
                        );
                    }
                },
            };
            let pinned_facts = match args.get("pinned_facts") {
                None | Some(Value::Null) => None,
                Some(v) => match parse_pinned_facts_value(v) {
                    Ok(f) => Some(f),
                    Err(e) => return JsonRpcResponse::err(id, -32602, e),
                },
            };
            let wake_phrases = match args.get("wake_phrases") {
                None | Some(Value::Null) => None,
                Some(v) => match serde_json::from_value::<Vec<String>>(v.clone()) {
                    Ok(w) => Some(w),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("Invalid `wake_phrases`: {e}"),
                        );
                    }
                },
            };

            let patch = ScenarioPatch {
                replace,
                agent_name,
                purpose,
                capabilities,
                limitations,
                tone,
                routing_mode,
                greeting,
                pinned_facts,
                wake_phrases,
            };

            match store.configure_scenario(session_id, patch, speak_greeting_now) {
                Ok((target_sid, scenario)) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "configured",
                            "session_id": target_sid,
                            "scenario": scenario
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::CONTEXT_PIN => {
            let session_id = args.get("session_id").and_then(Value::as_str);
            let clear = args.get("clear").and_then(Value::as_bool).unwrap_or(false);
            let remove_keys = match args.get("remove_keys") {
                None | Some(Value::Null) => Vec::new(),
                Some(v) => match serde_json::from_value::<Vec<String>>(v.clone()) {
                    Ok(k) => k,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("Invalid `remove_keys`: {e}"),
                        );
                    }
                },
            };
            let facts = match args.get("facts") {
                None | Some(Value::Null) => Vec::new(),
                Some(v) => match parse_pinned_facts_value(v) {
                    Ok(f) => f,
                    Err(e) => return JsonRpcResponse::err(id, -32602, e),
                },
            };
            match store.pin_context(session_id, &facts, &remove_keys, clear) {
                Ok(pinned_facts) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "pinned",
                            "pinned_facts": pinned_facts
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::SPEECH_SAY => {
            let session_id = args.get("session_id").and_then(Value::as_str);
            let Some(text) = args.get("text").and_then(Value::as_str) else {
                return JsonRpcResponse::err(id, -32602, "Missing `text` in speech.say");
            };
            let interrupt_if_speaking = args
                .get("interrupt_if_speaking")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let turn_id = args
                .get("turn_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let extend_hard_timeout_ms = args
                .get("extend_hard_timeout_ms")
                .and_then(Value::as_u64);
            match store.say_proactive(
                session_id,
                text.to_string(),
                interrupt_if_speaking,
                turn_id,
                extend_hard_timeout_ms,
            ) {
                Ok(req) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "queued",
                            "request": req
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::VOICE_LIST => {
            let include_dims = args
                .get("include_dim_catalog")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut payload =
                voice_catalog::build_voices_catalog_payload(&store.default_voice_config());
            if include_dims {
                match voice_catalog::get_laion_dim_catalog().await {
                    Ok(cat) => {
                        if let Value::Object(ref mut m) = payload {
                            m.insert("laion_dim_catalog".to_string(), json!(cat));
                        }
                    }
                    Err(e) => {
                        return JsonRpcResponse::ok(
                            id,
                            wrap_tool_result(json!({ "error": e }), true),
                        );
                    }
                }
            }
            JsonRpcResponse::ok(id, wrap_tool_result(payload, false))
        }
        tools::VOICE_SEARCH => {
            let query: voice_catalog::LaionVoiceSearchQuery = match serde_json::from_value(args) {
                Ok(q) => q,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid voice.search arguments: {e}"),
                    );
                }
            };
            match voice_catalog::search_laion_voices(query).await {
                Ok(payload) => JsonRpcResponse::ok(id, wrap_tool_result(payload, false)),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::VOICE_CONFIGURE => {
            let session_id = args.get("session_id").and_then(Value::as_str);
            let voice_id = match parse_optional_nullable_string(&args, "voice_id") {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let voice_ref_arg = match parse_optional_nullable_string(&args, "voice_ref") {
                Ok(Some(v)) => Some(v),
                Ok(None) => match parse_optional_nullable_string(&args, "voice_ref_wav") {
                    Ok(v) => v,
                    Err(e) => return JsonRpcResponse::err(id, -32602, e),
                },
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let laion_key_arg = match parse_optional_nullable_string(&args, "laion_key") {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let style_instruction = match parse_optional_nullable_string(&args, "style_instruction")
            {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::err(id, -32602, e),
            };
            let clear_pronunciations = args
                .get("clear_pronunciations")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let pronunciations = match args.get("pronunciations") {
                None | Some(Value::Null) => None,
                Some(v) => match parse_pronunciations_value(v) {
                    Ok(p) => Some(p),
                    Err(e) => return JsonRpcResponse::err(id, -32602, e),
                },
            };

            // Resolve `laion_key` or `voice_ref` (URL, local path, or LAION `__key__` -> `.cbx.wav`)
            let mut resolved_ref_meta: Option<voice_catalog::ResolvedVoiceRef> = None;
            let mut resolved_wav_patch: Option<Option<String>> = None;
            let mut resolved_source_patch: Option<Option<String>> = None;
            let mut resolved_label_patch: Option<Option<String>> = None;

            if let Some(Some(ref lk)) = laion_key_arg
                && !lk.trim().is_empty()
            {
                match voice_catalog::resolve_voice_ref_input(None, Some(lk)).await {
                    Ok(res) => {
                        resolved_wav_patch =
                            Some(Some(res.resolved_wav_path.to_string_lossy().into_owned()));
                        resolved_source_patch = Some(Some(res.source_spec.clone()));
                        resolved_label_patch = Some(Some(res.label.clone()));
                        resolved_ref_meta = Some(res);
                    }
                    Err(msg) => {
                        return JsonRpcResponse::ok(
                            id,
                            wrap_tool_result(json!({ "error": msg }), true),
                        );
                    }
                }
            } else if let Some(vref_opt) = voice_ref_arg {
                match vref_opt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(vref_str) => {
                        match voice_catalog::resolve_voice_ref_input(Some(vref_str), None).await {
                            Ok(res) => {
                                resolved_wav_patch = Some(Some(
                                    res.resolved_wav_path.to_string_lossy().into_owned(),
                                ));
                                resolved_source_patch = Some(Some(res.source_spec.clone()));
                                resolved_label_patch = Some(Some(res.label.clone()));
                                resolved_ref_meta = Some(res);
                            }
                            Err(msg) => {
                                return JsonRpcResponse::ok(
                                    id,
                                    wrap_tool_result(json!({ "error": msg }), true),
                                );
                            }
                        }
                    }
                    None => {
                        // Explicit `voice_ref: null` clears reference cloning
                        resolved_wav_patch = Some(None);
                        resolved_source_patch = Some(None);
                    }
                }
            }

            let patch = VoiceConfigPatch {
                voice_id,
                voice_ref_wav: resolved_wav_patch,
                voice_ref_source: resolved_source_patch,
                voice_label: resolved_label_patch,
                style_instruction,
                pronunciations,
                clear_pronunciations,
            };
            match store.configure_voice(session_id, patch) {
                Ok(voice_config) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "configured",
                            "voice_config": voice_config,
                            "resolved_reference": resolved_ref_meta
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::TURN_TAKING_CONFIGURE => {
            #[derive(Deserialize)]
            struct TurnTakingArgs {
                #[serde(default)]
                session_id: Option<String>,
                #[serde(default)]
                turn_end_silence_ms: Option<u64>,
                #[serde(default)]
                vad_start_threshold: Option<f32>,
                #[serde(default)]
                vad_end_threshold: Option<f32>,
                #[serde(default)]
                barge_in_mode: Option<BargeInMode>,
            }
            let parsed: TurnTakingArgs = match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid turn_taking.configure arguments: {e}"),
                    );
                }
            };
            let patch = TurnTakingPatch {
                turn_end_silence_ms: parsed.turn_end_silence_ms,
                vad_start_threshold: parsed.vad_start_threshold,
                vad_end_threshold: parsed.vad_end_threshold,
                barge_in_mode: parsed.barge_in_mode,
            };
            match store.configure_turn_taking(parsed.session_id.as_deref(), patch) {
                Ok(turn_taking) => JsonRpcResponse::ok(
                    id,
                    wrap_tool_result(
                        json!({
                            "status": "configured",
                            "turn_taking": turn_taking
                        }),
                        false,
                    ),
                ),
                Err(msg) => {
                    JsonRpcResponse::ok(id, wrap_tool_result(json!({ "error": msg }), true))
                }
            }
        }
        tools::TURN_WAIT_NEXT => {
            #[derive(Deserialize)]
            struct WaitTurnArgs {
                #[serde(default)]
                session_id: Option<String>,
                #[serde(default)]
                after_cursor: Option<u64>,
                #[serde(default = "default_true")]
                include_direct: bool,
                #[serde(default)]
                timeout_ms: Option<u64>,
            }
            fn default_true() -> bool {
                true
            }
            let parsed: WaitTurnArgs = match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid turn.wait_next arguments: {e}"),
                    );
                }
            };
            let payload = store
                .wait_for_next_turn(
                    parsed.session_id.as_deref(),
                    parsed.after_cursor,
                    parsed.include_direct,
                    parsed.timeout_ms,
                )
                .await;
            JsonRpcResponse::ok(id, wrap_tool_result(payload, false))
        }
        tools::EVENTS_WAIT => {
            #[derive(Deserialize)]
            struct WaitEventsArgs {
                #[serde(default)]
                session_id: Option<String>,
                #[serde(default)]
                after_cursor: Option<u64>,
                #[serde(default)]
                event_types: Vec<String>,
                #[serde(default = "default_max_events")]
                max_events: usize,
                #[serde(default)]
                timeout_ms: Option<u64>,
            }
            fn default_max_events() -> usize {
                16
            }
            let parsed: WaitEventsArgs = match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return JsonRpcResponse::err(
                        id,
                        -32602,
                        format!("Invalid events.wait arguments: {e}"),
                    );
                }
            };
            let payload = store
                .wait_for_events(
                    parsed.session_id.as_deref(),
                    parsed.after_cursor,
                    &parsed.event_types,
                    parsed.max_events,
                    parsed.timeout_ms,
                )
                .await;
            JsonRpcResponse::ok(id, wrap_tool_result(payload, false))
        }
        other => JsonRpcResponse::err(id, -32602, format!("Unknown tool `{other}`")),
    }
}

fn dispatch_resources_list(store: &McpSessionStore, id: Value) -> JsonRpcResponse {
    let mut resources = vec![json!({
        "uri": "quixivoice://voices/catalog",
        "name": "Ming 3.0 TTS Built-in Voices & Zero-Shot Reference Sources",
        "description": "Lists all built-in TTS voices (with descriptions) plus zero-shot cloning options (local file, HTTP URL, and laion/6k-diverse-reference-voices cbx keys).",
        "mimeType": "application/json"
    })];
    for s in store.list_sessions() {
        for leaf in ["state", "scenario", "transcript", "speech", "events"] {
            resources.push(json!({
                "uri": session_resource_uri(&s.session_id, leaf),
                "name": format!("{} ({})", leaf, s.session_id),
                "mimeType": "application/json"
            }));
        }
    }
    JsonRpcResponse::ok(id, json!({ "resources": resources }))
}

fn dispatch_resource_read(store: &McpSessionStore, id: Value, params: Value) -> JsonRpcResponse {
    let Some(uri) = params.get("uri").and_then(Value::as_str) else {
        return JsonRpcResponse::err(id, -32602, "Missing `uri` in resources/read");
    };

    let (base_uri, query) = match uri.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (uri, None),
    };

    if base_uri == "quixivoice://voices/catalog" {
        let payload = voice_catalog::build_voices_catalog_payload(&store.default_voice_config());
        return JsonRpcResponse::ok(
            id,
            json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string(&payload).unwrap()
                }]
            }),
        );
    }

    let Some(rest) = base_uri.strip_prefix("quixivoice://sessions/") else {
        return JsonRpcResponse::err(id, -32602, format!("Unsupported resource URI: {uri}"));
    };
    let Some((session_id, leaf)) = rest.split_once('/') else {
        return JsonRpcResponse::err(id, -32602, format!("Malformed session URI: {uri}"));
    };

    let after_cursor = query
        .and_then(|q| {
            q.split('&')
                .find_map(|kv| kv.strip_prefix("after_cursor="))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .or_else(|| params.get("after_cursor").and_then(Value::as_u64))
        .unwrap_or(0);

    let payload = match leaf {
        "state" => match store.get_session(session_id) {
            Some(s) => serde_json::to_value(s).unwrap(),
            None => return JsonRpcResponse::err(id, -32002, format!("Unknown session `{session_id}`")),
        },
        "scenario" => match store.scenario(Some(session_id)) {
            Some(sc) => serde_json::to_value(sc).unwrap(),
            None => return JsonRpcResponse::err(id, -32002, format!("Unknown session `{session_id}`")),
        },
        "transcript" => match store.transcript(session_id) {
            Some(t) => json!({ "session_id": session_id, "turns": t }),
            None => return JsonRpcResponse::err(id, -32002, format!("Unknown session `{session_id}`")),
        },
        "speech" => match store.speech_state(session_id) {
            Some(sp) => serde_json::to_value(sp).unwrap(),
            None => return JsonRpcResponse::err(id, -32002, format!("Unknown session `{session_id}`")),
        },
        "events" => {
            if store.get_session(session_id).is_none() {
                return JsonRpcResponse::err(id, -32002, format!("Unknown session `{session_id}`"));
            }
            let events = store.read_events_since(Some(session_id), after_cursor);
            let next_cursor = events
                .last()
                .map(|e| e.cursor)
                .unwrap_or(after_cursor);
            json!({
                "session_id": session_id,
                "after_cursor": after_cursor,
                "next_cursor": next_cursor,
                "events": events,
            })
        }
        other => {
            return JsonRpcResponse::err(
                id,
                -32602,
                format!("Unknown session resource leaf `{other}`"),
            );
        }
    };

    JsonRpcResponse::ok(
        id,
        json!({
            "contents": [{
                "uri": uri,
                "mimeType": "application/json",
                "text": serde_json::to_string(&payload).unwrap()
            }]
        }),
    )
}

fn mcp_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "name": tools::SESSIONS_LIST,
            "description": "Enumerate active QuixiVoice conversational sessions.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": tools::SESSIONS_GET,
            "description": "Read active turn state, floor state, scenario, voice/turn-taking config, and speech horizon.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": { "session_id": { "type": "string" } }
            }
        }),
        json!({
            "name": tools::SCENARIO_CONFIGURE,
            "description": "Configure the agent's persona, purpose, capabilities, limitations, tone, routing_mode (auto = answer greetings/identity/capabilities/pinned_facts locally in <250ms, hold + silence on external lookups), greeting, and pinned_facts. Omit session_id to configure globally for active & upcoming sessions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": ["string", "null"] },
                    "replace": { "type": "boolean" },
                    "agent_name": { "type": "string" },
                    "purpose": { "type": ["string", "null"] },
                    "capabilities": { "type": "array", "items": { "type": "string" } },
                    "limitations": { "type": "array", "items": { "type": "string" } },
                    "tone": { "type": ["string", "null"] },
                    "routing_mode": {
                        "type": "string",
                        "enum": ["auto", "always_hold", "local_only"]
                    },
                    "greeting": { "type": ["string", "null"] },
                    "speak_greeting_now": { "type": "boolean" },
                    "pinned_facts": {
                        "description": "Either an object map {\"Key\": \"Value\"} or an array of {\"key\", \"value\"} pairs.",
                        "oneOf": [
                            { "type": "object", "additionalProperties": { "type": "string" } },
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["key", "value"],
                                    "properties": {
                                        "key": { "type": "string" },
                                        "value": { "type": "string" }
                                    }
                                }
                            }
                        ]
                    }
                }
            }
        }),
        json!({
            "name": tools::CONTEXT_PIN,
            "description": "Upsert, remove, or clear persistent session facts so Gemma 4 E2B can answer short questions about them immediately without MCP round-trips.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": ["string", "null"] },
                    "facts": {
                        "description": "Either {\"Key\": \"Value\"} or [{\"key\", \"value\"}].",
                        "oneOf": [
                            { "type": "object", "additionalProperties": { "type": "string" } },
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["key", "value"],
                                    "properties": {
                                        "key": { "type": "string" },
                                        "value": { "type": "string" }
                                    }
                                }
                            }
                        ]
                    },
                    "remove_keys": { "type": "array", "items": { "type": "string" } },
                    "clear": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": tools::SPEECH_SAY,
            "description": "Speak proactively at any time without needing an open user turn_id, or deliver a mid-turn progress check-in with optional hard-deadline extension.",
            "inputSchema": {
                "type": "object",
                "required": ["text"],
                "properties": {
                    "session_id": { "type": ["string", "null"] },
                    "text": { "type": "string" },
                    "interrupt_if_speaking": { "type": "boolean" },
                    "turn_id": { "type": ["string", "null"] },
                    "extend_hard_timeout_ms": { "type": ["integer", "null"], "minimum": 1 }
                }
            }
        }),
        json!({
            "name": tools::VOICE_LIST,
            "description": "List all built-in Ming 3.0 TTS voices (with gender, accent, and short description) plus zero-shot voice_ref capabilities (filesystem path, HTTP/HTTPS URL, and laion/6k-diverse-reference-voices `cbx` keys). Pass `include_dim_catalog: true` to also fetch all 99 VoiceNet/EmoNet filter dimension codes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_dim_catalog": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": tools::VOICE_SEARCH,
            "description": "Search and filter the 6,064 reference voices in `laion/6k-diverse-reference-voices` by free-text query, gender, language, accent, age, source, tags, minimum `cbx` DNSMOS quality, and optional AND conditions over the 99 VoiceNet/EmoNet dimensions. Pass any returned `cid` (`__key__`) to `voice.configure`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": ["string", "null"], "description": "Free-text keywords across name, tagline, tags, accent, and age." },
                    "gender": { "type": ["string", "null"], "description": "Male | Female | Androgynous | Non-human" },
                    "language": { "type": ["string", "null"], "description": "e.g. English, German" },
                    "accent": { "type": ["string", "null"], "description": "Substring match on accent (e.g. British, Southern)" },
                    "age": { "type": ["string", "null"], "description": "Substring match on age (e.g. 20s, 40s, elderly)" },
                    "source": { "type": ["string", "null"], "enum": ["emolia", "char", "refvoice", "mediathek", "anime", null] },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "min_dnsmos_cbx": { "type": ["number", "null"], "description": "Minimum DNSMOS quality on the `cbx` audio variant (recommended >= 3.1)." },
                    "dim_filters": {
                        "type": "array",
                        "description": "AND conditions over any of the 99 VoiceNet/EmoNet/Quality codes (e.g. [{\"dim\": \"SMTH\", \"op\": \"ge\", \"value\": 2.5}]).",
                        "items": {
                            "type": "object",
                            "required": ["dim", "op", "value"],
                            "properties": {
                                "dim": { "type": "string" },
                                "op": { "type": "string", "enum": ["ge", "le"] },
                                "value": { "type": "number" }
                            }
                        }
                    },
                    "dims_version": { "type": ["string", "null"], "enum": ["enhanced", "raw", null] },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50 }
                }
            }
        }),
        json!({
            "name": tools::VOICE_CONFIGURE,
            "description": "Live-configure Ming 3.0 TTS voice. Choose a built-in preset (`US_Emma`: warm conversational US female [default]; `US_James`: calm grounded US male baritone; `UK_George`: polished composed British male; `UK_Charlotte`: bright expressive British female) OR pass `voice_ref` as a local audio path, an HTTP/HTTPS audio URL, or a `laion/6k-diverse-reference-voices` `__key__` (`cid`, e.g. `\"k34_age2_bg1\"` or `\"laion:k34_age2_bg1\"`, which downloads & caches the `cbx` clip as WAV for zero-shot CAM++ cloning).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": ["string", "null"] },
                    "voice_id": {
                        "type": ["string", "null"],
                        "description": "Built-in Ming 3.0 TTS speaker preset: US_Emma (warm US female, default), US_James (calm US male baritone), UK_George (composed British male), UK_Charlotte (expressive British female).",
                        "enum": ["US_Emma", "US_James", "UK_George", "UK_Charlotte", null]
                    },
                    "voice_ref": {
                        "type": ["string", "null"],
                        "description": "Reference voice for zero-shot CAM++ cloning: accepts a local filesystem path (.wav/.mp3/.flac/.ogg/.m4a), an http(s):// audio URL, or a `__key__` (`cid`) from `laion/6k-diverse-reference-voices` (uses the `cbx` audio converted to 16 kHz WAV)."
                    },
                    "laion_key": {
                        "type": ["string", "null"],
                        "description": "Explicit `__key__` (`cid`, e.g. `\"k34_age2_bg1\"`) from `laion/6k-diverse-reference-voices` (fetches & caches the `cbx` variant as WAV)."
                    },
                    "voice_ref_wav": {
                        "type": ["string", "null"],
                        "description": "Alias for `voice_ref`."
                    },
                    "style_instruction": { "type": ["string", "null"] },
                    "pronunciations": {
                        "description": "Either {\"Term\": \"Spoken Phonetic\"} or [{\"term\", \"spoken\"}].",
                        "oneOf": [
                            { "type": "object", "additionalProperties": { "type": "string" } },
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["term", "spoken"],
                                    "properties": {
                                        "term": { "type": "string" },
                                        "spoken": { "type": "string" }
                                    }
                                }
                            }
                        ]
                    },
                    "clear_pronunciations": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": tools::TURN_TAKING_CONFIGURE,
            "description": "Live-adjust Silero VAD turn_end_silence_ms, vad_start_threshold, vad_end_threshold, and barge_in_mode (enabled | strict | disabled).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": ["string", "null"] },
                    "turn_end_silence_ms": { "type": "integer", "minimum": 128, "maximum": 10000 },
                    "vad_start_threshold": { "type": "number", "minimum": 0.05, "maximum": 0.98 },
                    "vad_end_threshold": { "type": "number", "minimum": 0.02, "maximum": 0.95 },
                    "barge_in_mode": {
                        "type": "string",
                        "enum": ["enabled", "strict", "disabled"]
                    }
                }
            }
        }),
        json!({
            "name": tools::CONTEXT_INJECT,
            "description": "Submit verified facts and/or authoritative response_text for mid-utterance speech hydration (idempotent on session_id, turn_id, revision_id). Pass `silent: true` (or `response_text: \"\"` with empty `facts`) to dismiss room side-speech silently without speaking aloud. Pass `deliver_if_stale: true` to auto-deliver non-empty `response_text` proactively if the turn just closed while no newer user turn is awaiting MCP.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "turn_id", "revision_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "turn_id": { "type": "string" },
                    "revision_id": { "type": "integer", "minimum": 1 },
                    "facts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["text", "source"],
                            "properties": {
                                "text": { "type": "string" },
                                "source": { "type": "string" }
                            }
                        }
                    },
                    "response_text": { "type": ["string", "null"] },
                    "guidance": { "type": ["string", "null"] },
                    "expires_at_ms": { "type": ["integer", "null"] },
                    "silent": {
                        "type": "boolean",
                        "description": "When true (or when response_text is \"\" and facts is empty), silently completes the turn without speaking anything aloud."
                    },
                    "deliver_if_stale": {
                        "type": "boolean",
                        "description": "When true and this turn already timed out or closed with no newer user turn awaiting MCP, automatically speaks response_text via proactive speech."
                    }
                }
            }
        }),
        json!({
            "name": tools::SPECULATION_CONFIGURE,
            "description": "Configure soft/hard conversational speculation timeouts (defaults: 8000ms soft, 15000ms hard) and late-result policy per conversation or per turn.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "turn_id": { "type": ["string", "null"] },
                    "soft_timeout_ms": { "type": "integer", "minimum": 1 },
                    "hard_timeout_ms": { "type": "integer", "minimum": 1 },
                    "agent_task_timeout_ms": { "type": ["integer", "null"] },
                    "late_result_policy": {
                        "type": "string",
                        "enum": ["mark_stale", "defer_for_future_turn"]
                    },
                    "fallback_conclusion": { "type": "string" }
                }
            }
        }),
        json!({
            "name": tools::DIALOGUE_STEER,
            "description": "Submit high-level speaking guidance for future utterances.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "guidance"],
                "properties": {
                    "session_id": { "type": "string" },
                    "guidance": { "type": "string" }
                }
            }
        }),
        json!({
            "name": tools::SPEECH_STATE,
            "description": "Read Committed, Buffered, and Planned speech clauses for a session.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": { "session_id": { "type": "string" } }
            }
        }),
        json!({
            "name": tools::SPEECH_INTERRUPT,
            "description": "Cancel uncommitted buffered and planned speech and yield the floor.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "reason": { "type": "string" }
                }
            }
        }),
        json!({
            "name": tools::TURN_WAIT_NEXT,
            "description": "Await the next spoken user turn (`turn.awaiting_mcp` or `turn.completed_locally`) natively over MCP without polling or external scripts. Configure with `background: \"always\"` and `timeoutSeconds: -1` in `mcp_config.json` so the MCP client runs it asynchronously and wakes your turn reactively the instant the user speaks. Pass `after_cursor` from the previous `next_after_cursor` response so turns spoken while you are busy are replayed from the ring buffer without loss.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Optional session_id filter. Omit to receive the next turn from any active or newly connected session."
                    },
                    "after_cursor": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Event cursor from the previous `next_after_cursor` response. Replays any queued turn strictly after this cursor before awaiting live events."
                    },
                    "include_direct": {
                        "type": "boolean",
                        "default": true,
                        "description": "When true (default), resolves on both `[HOLD]` turns (`needs_context_inject: true`) and locally answered `[DIRECT]` turns (`needs_context_inject: false`). Set false to only wake on `[HOLD]` turns requiring `context.inject`."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional timeout in milliseconds. Omit to wait until the next spoken turn arrives."
                    }
                }
            }
        }),
        json!({
            "name": tools::EVENTS_WAIT,
            "description": "Await one or more live QuixiVoice session events (`speech.partial`, `speech.final`, `turn.routed`, `turn.awaiting_mcp`, `assistant.committed`, etc.) strictly after `after_cursor`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": "string" },
                    "after_cursor": { "type": "integer", "minimum": 0 },
                    "event_types": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional allowlist of event types to match. Empty matches any event."
                    },
                    "max_events": { "type": "integer", "minimum": 1, "maximum": 128, "default": 16 },
                    "timeout_ms": { "type": "integer", "minimum": 1 }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;
    use axum::http::Request;
    use tokio::net::TcpListener;

    use super::*;

    async fn post_rpc(router: &Router, body: Value, bearer: Option<&str>) -> (StatusCode, Value) {
        let mut req_builder = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(tok) = bearer {
            req_builder = req_builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let req = req_builder
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();

        let resp = call_axum_router(router.clone(), req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let val = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, val)
    }

    async fn call_axum_router(router: Router, req: Request<Body>) -> Response {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        // Raw HTTP/1.1 loopback roundtrip over Tokio TcpStream
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let method = req.method().as_str().to_string();
        let path = req.uri().path_and_query().map(|pq| pq.as_str()).unwrap_or("/mcp").to_string();
        let headers = req.headers().clone();
        let body_bytes = to_bytes(req.into_body(), 1024 * 1024).await.unwrap();

        let mut raw_req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {}\r\n",
            body_bytes.len()
        );
        for (k, v) in &headers {
            raw_req.push_str(&format!("{}: {}\r\n", k.as_str(), v.to_str().unwrap()));
        }
        raw_req.push_str("\r\n");

        stream.write_all(raw_req.as_bytes()).await.unwrap();
        stream.write_all(&body_bytes).await.unwrap();

        let mut raw_resp = Vec::new();
        stream.read_to_end(&mut raw_resp).await.unwrap();
        server.abort();

        let resp_str = String::from_utf8_lossy(&raw_resp);
        let (head, body_part) = resp_str.split_once("\r\n\r\n").unwrap();
        let status_code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        Response::builder()
            .status(StatusCode::from_u16(status_code).unwrap())
            .body(Body::from(body_part.as_bytes().to_vec()))
            .unwrap()
    }

    #[tokio::test]
    async fn streamable_http_mcp_tools_resources_and_idempotency() {
        let store = McpSessionStore::new(128);
        let mut engine_rx = store.attach_engine_channel();

        let mut rev = RevisionController::new("session_001", "turn_042");
        rev.push_planned_clause("Let me check the latest delivery update...");
        rev.push_planned_clause("I'm querying the carrier right now.");
        rev.mark_next_synthesized();
        rev.commit_next_buffered(); // Clause 1 committed
        rev.mark_next_synthesized(); // Clause 2 buffered

        store.upsert_session("session_001", "turn_042");
        store.sync_revision_controller("session_001", rev);

        let router = build_mcp_router(
            Arc::clone(&store),
            McpServerConfig {
                bearer_token: Some("secret-dev-token".to_string()),
                ..McpServerConfig::default()
            },
        );

        // 1. Reject unauthenticated request when bearer_token is configured
        let (unauth_status, _) = post_rpc(
            &router,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
            None,
        )
        .await;
        assert_eq!(unauth_status, StatusCode::UNAUTHORIZED);

        // 2. Initialize succeeds with Bearer token
        let (init_status, init_val) = post_rpc(
            &router,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
            Some("secret-dev-token"),
        )
        .await;
        assert_eq!(init_status, StatusCode::OK);
        assert_eq!(
            init_val["result"]["protocolVersion"],
            MCP_PROTOCOL_VERSION
        );

        // 3. Call `context.inject` (Design Doc §6 example)
        let (inj_status, inj_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "context.inject",
                    "arguments": {
                        "session_id": "session_001",
                        "turn_id": "turn_042",
                        "revision_id": 3,
                        "facts": [{ "text": "The package arrives tomorrow", "source": "order_lookup" }],
                        "guidance": "Incorporate the verified delivery date naturally."
                    }
                }
            }),
            Some("secret-dev-token"),
        )
        .await;
        assert_eq!(inj_status, StatusCode::OK);
        assert_eq!(inj_val["result"]["isError"], false);
        assert_eq!(
            inj_val["result"]["structuredContent"]["outcome"]["accepted"]["committed_prefix"],
            "Let me check the latest delivery update..."
        );
        assert_eq!(
            inj_val["result"]["structuredContent"]["outcome"]["accepted"]["discarded_buffered"],
            1
        );

        // Verify engine wakeup channel received `McpEngineCommand::ContextInjected`
        let cmd = engine_rx.try_recv().expect("expected engine wakeup command");
        assert!(matches!(cmd, McpEngineCommand::ContextInjected { .. }));

        // 4. Duplicate `revision_id = 3` is idempotently ignored
        let (_, dup_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "context.inject",
                    "arguments": {
                        "session_id": "session_001",
                        "turn_id": "turn_042",
                        "revision_id": 3,
                        "facts": [{ "text": "The package arrives tomorrow", "source": "order_lookup" }]
                    }
                }
            }),
            Some("secret-dev-token"),
        )
        .await;
        assert_eq!(
            dup_val["result"]["structuredContent"]["outcome"],
            "duplicate_ignored"
        );

        // 5. Read cursor-sequenced `events` resource (`?after_cursor=0`)
        let (_, ev_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {
                    "uri": "quixivoice://sessions/session_001/events?after_cursor=0"
                }
            }),
            Some("secret-dev-token"),
        )
        .await;
        let ev_text = ev_val["result"]["contents"][0]["text"].as_str().unwrap();
        let ev_parsed: Value = serde_json::from_str(ev_text).unwrap();
        let event_types: Vec<&str> = ev_parsed["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["event_type"].as_str())
            .collect();
        assert!(event_types.contains(&"speculation.hydrated"));
        assert!(event_types.contains(&"context.accepted"));
    }

    #[test]
    fn speculation_soft_hard_deadlines_and_stale_late_agent_results() {
        let store = McpSessionStore::new(128);
        let mut engine_rx = store.attach_engine_channel();

        // Dispatch turn at t = 1_000 ms (defaults: soft = 8_000 ms -> t=9_000, hard = 15_000 ms -> t=16_000)
        store.upsert_session_with_dispatch("session_001", "turn_100", 1_000, None);

        // Override per-request timeouts via `configure_speculation` (soft = 6_000 ms, hard = 12_000 ms)
        let snap = store
            .configure_speculation(
                "session_001",
                Some("turn_100"),
                SpeculationTimeoutPatch {
                    soft_timeout_ms: Some(6_000),
                    hard_timeout_ms: Some(12_000),
                    ..Default::default()
                },
            )
            .expect("configure_speculation");
        assert_eq!(snap.soft_deadline_ms, 7_000);
        assert_eq!(snap.hard_deadline_ms, 13_000);
        let _ = engine_rx.try_recv(); // drain SpeculationConfigured

        // Poll at t = 7_500 ms -> enters WINDING_DOWN
        let tr_soft = store.poll_speculation_deadlines("session_001", 7_500);
        assert_eq!(tr_soft.len(), 1);
        assert_eq!(
            store.get_session("session_001").unwrap().speculation.state,
            SpeculationState::WindingDown
        );

        // Poll at t = 13_000 ms -> enters TIMED_OUT!
        let tr_hard = store.poll_speculation_deadlines("session_001", 13_000);
        assert_eq!(tr_hard.len(), 1);
        assert_eq!(
            store.get_session("session_001").unwrap().speculation.state,
            SpeculationState::TimedOut
        );

        // Late external agent response arrives at t = 14_500 ms (13.5s > 12.0s hard speech deadline):
        // External agent was NOT killed; QuixiVoice cleanly marks the response StaleAfterTimeout
        // and does NOT splice into the already-closed turn!
        let outcome = store
            .inject_context(
                ContextInjection {
                    session_id: "session_001".into(),
                    turn_id: "turn_100".into(),
                    revision_id: 1,
                    facts: vec![],
                    response_text: Some("Here is the deep research synthesis you requested.".into()),
                    guidance: None,
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: false,
                },
                14_500,
            )
            .expect("late inject handled gracefully");
        assert_eq!(
            outcome,
            InjectionOutcome::StaleAfterTimeout {
                turn_id: "turn_100".into(),
                elapsed_ms: 13_500,
                hard_timeout_ms: 12_000,
                late_result_policy: LateResultPolicy::MarkStale,
            }
        );
        assert!(
            engine_rx.try_recv().is_err(),
            "late response must not trigger a live speech splice after hard_timeout_ms"
        );
        let late = store.late_results("session_001").unwrap();
        assert_eq!(late.len(), 1);
        assert_eq!(
            late[0].response_text.as_deref(),
            Some("Here is the deep research synthesis you requested.")
        );
    }

    #[tokio::test]
    async fn scenario_voice_turn_taking_pin_and_proactive_say_mcp_tools() {
        let store = McpSessionStore::new(128);
        let mut engine_rx = store.attach_engine_channel();
        let router = build_mcp_router(Arc::clone(&store), McpServerConfig::default());

        // 1. Pre-session `scenario.configure` (before any browser session connects!)
        let (_, sc_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "scenario.configure",
                    "arguments": {
                        "agent_name": "Atlas",
                        "purpose": "Real-time voice copilot",
                        "capabilities": ["Live weather", "Codebase search"],
                        "routing_mode": "auto",
                        "pinned_facts": { "User": "Eric", "City": "Charlotte" }
                    }
                }
            }),
            None,
        )
        .await;
        assert_eq!(sc_val["result"]["isError"], false);
        assert_eq!(
            sc_val["result"]["structuredContent"]["scenario"]["agent_name"],
            "Atlas"
        );
        assert!(matches!(
            engine_rx.try_recv().unwrap(),
            McpEngineCommand::ScenarioConfigured { .. }
        ));

        // 2. When `quixivoice-demo` connects later, it inherits `Atlas` + pinned facts automatically
        store.upsert_session("quixivoice-demo", "turn_001");
        let detail = store.get_session("quixivoice-demo").unwrap();
        assert_eq!(detail.scenario.agent_name, "Atlas");
        assert_eq!(detail.scenario.pinned_facts.len(), 2);

        // 3. `context.pin` updates pinned facts
        let (_, pin_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "context.pin",
                    "arguments": {
                        "facts": { "Port": "17880" },
                        "remove_keys": ["City"]
                    }
                }
            }),
            None,
        )
        .await;
        assert_eq!(pin_val["result"]["isError"], false);
        let _ = engine_rx.try_recv().unwrap();

        // 4. `voice.configure` + `turn_taking.configure`
        let (_, vc_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "voice.configure",
                    "arguments": {
                        "voice_id": "US_James",
                        "pronunciations": { "str0m": "strom" }
                    }
                }
            }),
            None,
        )
        .await;
        assert_eq!(vc_val["result"]["isError"], false);
        assert_eq!(
            vc_val["result"]["structuredContent"]["voice_config"]["voice_id"],
            "US_James"
        );
        assert!(matches!(
            engine_rx.try_recv().unwrap(),
            McpEngineCommand::VoiceConfigured { .. }
        ));

        let (_, tt_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "turn_taking.configure",
                    "arguments": {
                        "turn_end_silence_ms": 640,
                        "barge_in_mode": "strict"
                    }
                }
            }),
            None,
        )
        .await;
        assert_eq!(tt_val["result"]["isError"], false);
        assert_eq!(
            tt_val["result"]["structuredContent"]["turn_taking"]["barge_in_mode"],
            "strict"
        );
        assert!(matches!(
            engine_rx.try_recv().unwrap(),
            McpEngineCommand::TurnTakingConfigured { .. }
        ));

        // 5. `speech.say` resolves single active session automatically when `session_id` is omitted
        let (_, say_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "speech.say",
                    "arguments": {
                        "text": "Hey Eric, your release build just finished!",
                        "extend_hard_timeout_ms": 10000
                    }
                }
            }),
            None,
        )
        .await;
        assert_eq!(say_val["result"]["isError"], false);
        assert_eq!(
            say_val["result"]["structuredContent"]["request"]["session_id"],
            "quixivoice-demo"
        );
        assert!(matches!(
            engine_rx.try_recv().unwrap(),
            McpEngineCommand::ProactiveSay { .. }
        ));

        // 6. Read `quixivoice://sessions/quixivoice-demo/scenario` resource
        let (_, res_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 15,
                "method": "resources/read",
                "params": { "uri": "quixivoice://sessions/quixivoice-demo/scenario" }
            }),
            None,
        )
        .await;
        let sc_text = res_val["result"]["contents"][0]["text"].as_str().unwrap();
        let sc_parsed: ScenarioConfig = serde_json::from_str(sc_text).unwrap();
        assert_eq!(sc_parsed.agent_name, "Atlas");
        assert!(sc_parsed.pinned_facts.iter().any(|f| f.key == "Port" && f.value == "17880"));
    }

    #[tokio::test]
    async fn voice_list_catalog_resource_and_url_or_file_voice_ref_work() {
        let store = McpSessionStore::new(64);
        let router = build_mcp_router(Arc::clone(&store), McpServerConfig::default());

        // 1. `voice.list` returns all 4 built-in voices with descriptions
        let (_, list_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": { "name": "voice.list", "arguments": {} }
            }),
            None,
        )
        .await;
        assert_eq!(list_val["result"]["isError"], false);
        let builtins = list_val["result"]["structuredContent"]["builtin_voices"]
            .as_array()
            .expect("builtin_voices array");
        assert_eq!(builtins.len(), 4);
        assert!(builtins.iter().any(|b| b["id"] == "US_Emma" && !b["description"].as_str().unwrap().is_empty()));
        assert!(builtins.iter().any(|b| b["id"] == "UK_George" && !b["description"].as_str().unwrap().is_empty()));

        // 2. `quixivoice://voices/catalog` resource exposes the same catalog
        let (_, cat_res) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "resources/read",
                "params": { "uri": "quixivoice://voices/catalog" }
            }),
            None,
        )
        .await;
        let cat_json: Value =
            serde_json::from_str(cat_res["result"]["contents"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(cat_json["builtin_voices"].as_array().unwrap().len(), 4);

        // 3. Spin up a tiny local HTTP server serving a valid 1-second 16kHz WAV to test `voice_ref` URL + file path
        let tmp_wav = std::env::temp_dir().join(format!("qv_test_ref_{}.wav", unix_now_ms()));
        let sine_16k: Vec<f32> = (0..16_000)
            .map(|i| ((i as f32) * 2.0 * std::f32::consts::PI * 220.0 / 16_000.0).sin() * 0.25)
            .collect();
        voice_catalog::write_pcm16_wav(&tmp_wav, 16_000, &sine_16k).unwrap();
        let wav_bytes = std::fs::read(&tmp_wav).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/sample_voice.wav",
            get(move || {
                let b = wav_bytes.clone();
                async move { ([(header::CONTENT_TYPE, "audio/wav")], b) }
            }),
        );
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url_ref = format!("http://127.0.0.1:{port}/sample_voice.wav");
        let (_, url_vc) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "voice.configure",
                    "arguments": { "voice_ref": url_ref }
                }
            }),
            None,
        )
        .await;
        assert_eq!(url_vc["result"]["isError"], false);
        assert_eq!(
            url_vc["result"]["structuredContent"]["resolved_reference"]["source_kind"],
            "url"
        );
        assert!(
            url_vc["result"]["structuredContent"]["voice_config"]["voice_id"].is_null(),
            "zero-shot voice_ref should clear built-in voice_id automatically"
        );

        // 4. Switching back to a built-in `voice_id` clears `voice_ref_wav`
        let (_, reset_vc) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {
                    "name": "voice.configure",
                    "arguments": { "voice_id": "UK_Charlotte" }
                }
            }),
            None,
        )
        .await;
        assert_eq!(reset_vc["result"]["isError"], false);
        assert_eq!(
            reset_vc["result"]["structuredContent"]["voice_config"]["voice_id"],
            "UK_Charlotte"
        );
        assert!(
            reset_vc["result"]["structuredContent"]["voice_config"]["voice_ref_wav"].is_null()
        );

        srv.abort();
        let _ = std::fs::remove_file(&tmp_wav);
    }

    #[tokio::test]
    async fn turn_wait_next_and_events_wait_replay_and_live_wakeup() {
        let store = McpSessionStore::new(128);
        store.upsert_session("sess_live", "turn_001");
        let router = build_mcp_router(Arc::clone(&store), McpServerConfig::default());

        // 1. Live wakeup: spawn an async publisher while `turn.wait_next` is awaiting
        let store_pub = Arc::clone(&store);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            store_pub.publish_event(
                "sess_live",
                "turn.awaiting_mcp",
                json!({
                    "turn_id": "turn_001",
                    "user_text": "What is the weather in Los Angeles?",
                    "hold_text": "Just a sec, let me look that up."
                }),
            );
        });

        let (_, wait_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "turn.wait_next",
                    "arguments": { "after_cursor": 0, "timeout_ms": 2000 }
                }
            }),
            None,
        )
        .await;
        let sc = &wait_val["result"]["structuredContent"];
        assert_eq!(sc["status"], "utterance_ready");
        assert_eq!(sc["route"], "hold");
        assert_eq!(sc["needs_context_inject"], true);
        assert_eq!(sc["user_text"], "What is the weather in Los Angeles?");
        let cursor_1 = sc["next_after_cursor"].as_u64().expect("cursor");

        // 2. Ring-buffer replay (`after_cursor`): turn published BEFORE `turn.wait_next` is called is still delivered!
        store.publish_event(
            "sess_live",
            "turn.completed_locally",
            json!({
                "turn_id": "turn_002",
                "user_text": "What is your name?",
                "response_text": "My name is Atlas."
            }),
        );

        let (_, replay_val) = post_rpc(
            &router,
            json!({
                "jsonrpc": "2.0",
                "id": 32,
                "method": "tools/call",
                "params": {
                    "name": "turn.wait_next",
                    "arguments": { "after_cursor": cursor_1, "timeout_ms": 200 }
                }
            }),
            None,
        )
        .await;
        let sc2 = &replay_val["result"]["structuredContent"];
        assert_eq!(sc2["status"], "utterance_ready");
        assert_eq!(sc2["route"], "direct");
        assert_eq!(sc2["needs_context_inject"], false);
        assert_eq!(sc2["spoken_text"], "My name is Atlas.");
    }

    #[tokio::test]
    async fn burst_coalescing_silent_dismissal_transcript_dedup_and_persistence() {
        let tmp_state =
            std::env::temp_dir().join(format!("qv_mcp_state_test_{}.json", unix_now_ms()));
        let store = McpSessionStore::new_persistent(128, &tmp_state);
        let mut engine_rx = store.attach_engine_channel();

        // 1. Configure voice + scenario on a session, disconnect, and verify state survives both
        //    WebRTC disconnect (`mark_session_disconnected`) AND full server restart (`new_persistent`)!
        store.upsert_session("quixivoice-demo", "turn_001");
        store
            .configure_scenario(
                Some("quixivoice-demo"),
                ScenarioPatch {
                    agent_name: Some("Antigravity".into()),
                    routing_mode: Some(RoutingMode::AlwaysHold),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        store
            .configure_voice(
                Some("quixivoice-demo"),
                VoiceConfigPatch {
                    voice_id: Some(Some("UK_George".into())),
                    ..Default::default()
                },
            )
            .unwrap();
        let _ = engine_rx.try_recv();
        let _ = engine_rx.try_recv();

        // 2. Overlapping user partial + assistant commit + user final (`utt_019` bug) must NOT duplicate!
        store.record_user_hypothesis(&SpeechHypothesis {
            session_id: "quixivoice-demo".into(),
            utterance_id: "utt_019".into(),
            speaker_id: None,
            revision: 1,
            start_ms: 100,
            end_ms: 400,
            text: "Okay well my daughter wants me".into(),
            stability: qv_core::HypothesisStability::Partial,
            overlap: true,
        });
        store.record_assistant_committed(
            "quixivoice-demo",
            "proactive_001",
            1,
            "Found the answer for you.",
            500,
        );
        store.record_user_hypothesis(&SpeechHypothesis {
            session_id: "quixivoice-demo".into(),
            utterance_id: "utt_019".into(),
            speaker_id: None,
            revision: 2,
            start_ms: 100,
            end_ms: 950,
            text: "Okay well my daughter wants me to read her books.".into(),
            stability: qv_core::HypothesisStability::Final,
            overlap: true,
        });
        let turns = store.transcript("quixivoice-demo").unwrap();
        let utt_019_entries: Vec<_> = turns.iter().filter(|e| e.turn_id == "utt_019").collect();
        assert_eq!(
            utt_019_entries.len(),
            1,
            "utt_019 must update in place even when assistant commits in between"
        );
        assert!(utt_019_entries[0].final_segment);
        assert_eq!(
            utt_019_entries[0].text,
            "Okay well my daughter wants me to read her books."
        );

        // 3. Burst coalescing in `wait_for_next_turn`: if `turn_017` is superseded by `turn_018`
        //    before `turn_wait_next` runs, return `turn_018` with coalesced user_text!
        let baseline = store.latest_event_cursor();
        store.upsert_session_with_dispatch("quixivoice-demo", "turn_017", 1_000, None);
        store.publish_event(
            "quixivoice-demo",
            "turn.awaiting_mcp",
            json!({
                "turn_id": "turn_017",
                "user_text": "Did you hear how good that is?",
                "hold_text": "",
                "silent_passthrough": true
            }),
        );
        store.upsert_session_with_dispatch("quixivoice-demo", "turn_018", 2_000, None);
        store.publish_event(
            "quixivoice-demo",
            "turn.awaiting_mcp",
            json!({
                "turn_id": "turn_018",
                "user_text": "Okay, I'm going to leave you on.",
                "hold_text": "",
                "silent_passthrough": true
            }),
        );

        let burst_res = store
            .wait_for_next_turn(Some("quixivoice-demo"), Some(baseline), true, Some(200))
            .await;
        assert_eq!(burst_res["turn_id"], "turn_018");
        assert_eq!(
            burst_res["user_text"],
            "Did you hear how good that is? Okay, I'm going to leave you on."
        );

        // 4. Silent dismissal (`response_text: ""` with empty `facts`) is flagged cleanly
        let silent_inj = ContextInjection {
            session_id: "quixivoice-demo".into(),
            turn_id: "turn_018".into(),
            revision_id: 1,
            facts: vec![],
            response_text: Some(String::new()),
            guidance: None,
            expires_at_ms: None,
            silent: false,
            deliver_if_stale: false,
        };
        assert!(silent_inj.is_silent_dismissal());
        let outcome = store.inject_context(silent_inj, 2_500).unwrap();
        assert!(matches!(outcome, InjectionOutcome::Accepted { .. }));
        let _ = engine_rx.try_recv();

        // 5. `deliver_if_stale: true` auto-queues `ProactiveSay` when a turn already timed out
        store.upsert_session_with_dispatch("quixivoice-demo", "turn_020", 10_000, None);
        let _ = store.poll_speculation_deadlines("quixivoice-demo", 30_000);
        let stale_deliv = store
            .inject_context(
                ContextInjection {
                    session_id: "quixivoice-demo".into(),
                    turn_id: "turn_020".into(),
                    revision_id: 1,
                    facts: vec![],
                    response_text: Some("Finished checking all seven bugs.".into()),
                    guidance: None,
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: true,
                },
                30_500,
            )
            .unwrap();
        assert!(matches!(
            stale_deliv,
            InjectionOutcome::DeliveredProactively { .. }
        ));
        assert!(matches!(
            engine_rx.try_recv().unwrap(),
            McpEngineCommand::ProactiveSay { .. }
        ));

        // 6. Disconnect + reboot store from `tmp_state` -> preserves `AlwaysHold`, `UK_George`, & transcript!
        store.mark_session_disconnected("quixivoice-demo");
        drop(store);

        let rebooted = McpSessionStore::new_persistent(128, &tmp_state);
        let (sc, vc, _tt) = rebooted.initial_session_configs("quixivoice-demo");
        assert_eq!(sc.routing_mode, RoutingMode::AlwaysHold);
        assert_eq!(vc.voice_id.as_deref(), Some("UK_George"));
        assert_eq!(rebooted.next_turn_counter("quixivoice-demo"), 1);
        assert!(
            rebooted
                .transcript("quixivoice-demo")
                .unwrap()
                .iter()
                .any(|e| e.turn_id == "utt_019")
        );

        let _ = std::fs::remove_file(&tmp_state);
    }
}
