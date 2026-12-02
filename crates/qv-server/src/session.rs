use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use qv_asr::{NemotronConfig, ScriptedAsrSession};
use qv_audio::{
    AsrChunkPreset, PreRollBuffer, SILERO_VAD_WINDOW_SAMPLES, SileroVadModel, StreamingResampler,
    VadEvent, VadGate, VadGateConfig,
};
use qv_core::{
    AsrSession, AudioObservation, ContextInjection, DialoguePlanner, FloorConfig, FloorManager,
    FloorObservation, FloorState, HypothesisStability, InitialTurnPlan, InjectedFact,
    InjectionOutcome, RevisionController, ScenarioConfig, SpeculationState,
    SpeculationTimeoutConfig, SpeculationTimeoutPatch, SpeculationTransition, SpeechHypothesis,
    TurnRouteMode, TurnSpeculationTracker, TtsSynthesizer, VoiceSessionConfig,
};
use qv_llm::StubGemmaPlanner;
use qv_mcp::{McpEngineCommand, McpSessionStore};
use qv_models::ResolvedMvpModels;
use qv_transport::{
    FullDuplexAudioBridge, LiveKitWorkerHandle, WebRtcEgressCmd, WebRtcPeerEvent, WebRtcPeerHandle,
};
use qv_tts::{MingTtsConfig, SyntheticTts};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tracing::{info, warn};

#[cfg(target_os = "macos")]
use qv_asr::{NemotronAsrSession, NemotronModel};
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::MetalBackend;
#[cfg(target_os = "macos")]
use qv_llm::{Gemma4Model, GemmaDialoguePlanner};
#[cfg(target_os = "macos")]
use qv_tts::{Ming3TtsModel, Ming3TtsSynthesizer};

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Shared model weights loaded once at process startup and reused across voice sessions.
pub enum SharedVoiceEngine {
    #[cfg(target_os = "macos")]
    Neural {
        vad: Arc<SileroVadModel>,
        asr_model: NemotronModel,
        gemma_model: Arc<Gemma4Model>,
        tts_model: Arc<Ming3TtsModel>,
        voice_id: String,
        voice_ref_wav: Option<PathBuf>,
        default_speculation: SpeculationTimeoutConfig,
    },
    Synthetic {
        vad: Option<Arc<SileroVadModel>>,
        default_speculation: SpeculationTimeoutConfig,
    },
}

impl SharedVoiceEngine {
    #[cfg(target_os = "macos")]
    pub fn load_neural(
        models: &ResolvedMvpModels,
        voice_id: String,
        voice_ref_wav: Option<PathBuf>,
        default_speculation: SpeculationTimeoutConfig,
    ) -> Result<Arc<Self>> {
        let t0 = Instant::now();
        let backend = MetalBackend::new()?;
        let vad = Arc::new(SileroVadModel::from_file(&models.vad_model)?);
        let asr_model = NemotronModel::load(backend.clone(), &models.asr_model)?;
        let gemma_model = Gemma4Model::load(backend.clone(), &models.dialogue_model)?;
        let tts_model = Arc::new(Ming3TtsModel::load_with_backend(
            backend.clone(),
            &models.tts_model,
        )?);
        info!(
            device = backend.device_name(),
            elapsed_ms = t0.elapsed().as_millis(),
            "Loaded Silero VAD v5 + Nemotron 0.6B Q8_0 + Gemma 4 E2B Q4_0 + Ming 3.0 TTS 0.5B Q8_0"
        );
        Ok(Arc::new(Self::Neural {
            vad,
            asr_model,
            gemma_model,
            tts_model,
            voice_id,
            voice_ref_wav,
            default_speculation,
        }))
    }

    pub fn load_synthetic(
        vad_path: Option<&Path>,
        default_speculation: SpeculationTimeoutConfig,
    ) -> Result<Arc<Self>> {
        let vad = match vad_path.filter(|p| p.exists()) {
            Some(p) => Some(Arc::new(SileroVadModel::from_file(p)?)),
            None => None,
        };
        Ok(Arc::new(Self::Synthetic {
            vad,
            default_speculation,
        }))
    }

    pub fn vad_model(&self) -> Option<&Arc<SileroVadModel>> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { vad, .. } => Some(vad),
            Self::Synthetic { vad, .. } => vad.as_ref(),
        }
    }

    pub fn default_speculation(&self) -> &SpeculationTimeoutConfig {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural {
                default_speculation,
                ..
            } => default_speculation,
            Self::Synthetic {
                default_speculation,
                ..
            } => default_speculation,
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { .. } => "metal-neural",
            Self::Synthetic { .. } => "synthetic-stub",
        }
    }
}

/// Transport-agnostic outbound sink supporting both WebSocket (`AudioWorklet`) and WebRTC (`str0m` Opus + `RTCDataChannel`).
#[derive(Clone)]
enum SessionOutSink {
    WebSocket(mpsc::UnboundedSender<Message>),
    WebRtc(mpsc::UnboundedSender<WebRtcEgressCmd>),
}

impl SessionOutSink {
    fn send_json(&self, val: Value) {
        let txt = val.to_string();
        match self {
            Self::WebSocket(tx) => {
                let _ = tx.send(Message::Text(txt.into()));
            }
            Self::WebRtc(tx) => {
                let _ = tx.send(WebRtcEgressCmd::SendDataJson(txt));
            }
        }
    }

    fn send_frame_48k(&self, samples_48k: Vec<f32>) -> bool {
        match self {
            Self::WebSocket(tx) => {
                let mut pcm16 = Vec::with_capacity(samples_48k.len() * 2);
                for s in samples_48k {
                    let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                    pcm16.extend_from_slice(&q.to_le_bytes());
                }
                tx.send(Message::Binary(pcm16.into())).is_ok()
            }
            Self::WebRtc(tx) => tx.send(WebRtcEgressCmd::PushFrame48k(samples_48k)).is_ok(),
        }
    }

    fn flush_barge_in(&self) {
        if let Self::WebRtc(tx) = self {
            let _ = tx.send(WebRtcEgressCmd::FlushBargeIn);
        }
    }
}

enum WorkerInput {
    AudioChunk16k {
        timestamp_ms: u64,
        pcm_16k: Vec<f32>,
    },
    EndpointReached {
        timestamp_ms: u64,
    },
    SpokenUtterance {
        text: String,
    },
    DirectTextUtterance {
        timestamp_ms: u64,
        text: String,
        turn_patch: Option<SpeculationTimeoutPatch>,
    },
    ConfigureSpeculation {
        patch: SpeculationTimeoutPatch,
    },
    VoiceBargeInInterrupt,
    ManualBargeInReset,
    McpCommand(McpEngineCommand),
    Shutdown,
}

struct SharedTurnHorizon {
    session_id: String,
    revision: RevisionController,
}

enum SessionExecutors {
    #[cfg(target_os = "macos")]
    Neural {
        asr: Box<NemotronAsrSession>,
        planner: Box<GemmaDialoguePlanner>,
        tts: Box<Ming3TtsSynthesizer>,
    },
    Synthetic {
        asr: ScriptedAsrSession,
        planner: Box<StubGemmaPlanner>,
        tts: SyntheticTts,
    },
}

impl SessionExecutors {
    fn create(
        engine: &SharedVoiceEngine,
        preset: AsrChunkPreset,
        initial_scenario: ScenarioConfig,
        initial_voice: &VoiceSessionConfig,
    ) -> Result<Self> {
        match engine {
            #[cfg(target_os = "macos")]
            SharedVoiceEngine::Neural {
                asr_model,
                gemma_model,
                tts_model,
                voice_id,
                voice_ref_wav,
                ..
            } => {
                let asr = NemotronAsrSession::new(
                    asr_model.clone(),
                    NemotronConfig {
                        chunk_preset: preset,
                        language: "en-US".to_string(),
                    },
                )?;
                let planner = GemmaDialoguePlanner::from_model_with_scenario(
                    Arc::clone(gemma_model),
                    initial_scenario,
                )?;
                let effective_ref_wav = initial_voice
                    .voice_ref_wav
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .or_else(|| voice_ref_wav.clone());
                let effective_voice_id = if effective_ref_wav.is_some() {
                    initial_voice.voice_id.clone()
                } else {
                    initial_voice
                        .voice_id
                        .clone()
                        .or_else(|| Some(voice_id.clone()))
                };
                let tts = Ming3TtsSynthesizer::new(
                    Arc::clone(tts_model),
                    MingTtsConfig {
                        voice_id: effective_voice_id,
                        style_instruction: initial_voice.style_instruction.clone(),
                        voice_ref_wav: effective_ref_wav,
                        pronunciations: initial_voice.pronunciations.clone(),
                        ..MingTtsConfig::default()
                    },
                )?;
                Ok(Self::Neural {
                    asr: Box::new(asr),
                    planner: Box::new(planner),
                    tts: Box::new(tts),
                })
            }
            SharedVoiceEngine::Synthetic { .. } => {
                let mut planner = StubGemmaPlanner::default();
                let _ = planner.set_scenario(initial_scenario);
                Ok(Self::Synthetic {
                    asr: ScriptedAsrSession::new(
                        "Hello, when is my order arriving?",
                        NemotronConfig {
                            chunk_preset: preset,
                            language: "en-US".to_string(),
                        },
                    ),
                    planner: Box::new(planner),
                    tts: SyntheticTts::default(),
                })
            }
        }
    }

    fn set_scenario(&mut self, scenario: ScenarioConfig) -> Result<(), String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, .. } => planner.set_scenario(scenario),
            Self::Synthetic { planner, .. } => planner.set_scenario(scenario),
        }
    }

    fn apply_voice_config(&mut self, cfg: &VoiceSessionConfig) -> Result<(), String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { tts, .. } => tts
                .apply_voice_session_config(cfg)
                .map_err(|e| format!("{e:#}")),
            Self::Synthetic { .. } => Ok(()),
        }
    }

    fn accept_audio(&mut self, obs: &AudioObservation) -> Result<Vec<SpeechHypothesis>, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { asr, .. } => asr.accept_audio(obs),
            Self::Synthetic { asr, .. } => asr.accept_audio(obs),
        }
    }

    fn flush_utterance(&mut self, ts_ms: u64) -> Result<Option<SpeechHypothesis>, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { asr, .. } => asr.flush_utterance(ts_ms),
            Self::Synthetic { asr, .. } => asr.flush_utterance(ts_ms),
        }
    }

    fn reset_asr(&mut self) {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { asr, .. } => asr.reset_cache(),
            Self::Synthetic { asr, .. } => asr.reset_cache(),
        }
    }

    /// Streams Clause #0 out of Gemma (~80 ms) with `[DIRECT]` vs `[HOLD]` routing and IMMEDIATELY
    /// begins 4-patch streaming Ming 3.0 TTS (~155 ms first 250 ms audio chunk -> ~235 ms total TTFA!)
    /// before Gemma even finishes Clauses #1..#N!
    #[allow(clippy::type_complexity)]
    fn plan_and_stream_first_clause(
        &mut self,
        user_text: &str,
        mut on_clause0_ready: impl FnMut(TurnRouteMode, &str) -> u64,
        on_clause0_audio_chunk: &mut dyn FnMut(u64, &[f32]) -> Result<bool, String>,
    ) -> Result<InitialTurnPlan, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, tts, .. } => {
                planner.plan_initial_turn_streaming(user_text, &mut |route, idx, clause_text| {
                    if idx == 0 {
                        let cid = on_clause0_ready(route, clause_text);
                        let _ = tts.synthesize_clause_streaming(clause_text, &mut |chunk_44k| {
                            on_clause0_audio_chunk(cid, chunk_44k)
                        })?;
                    }
                    Ok(true)
                })
            }
            Self::Synthetic { planner, tts, .. } => {
                let plan = planner.plan_initial_turn(user_text)?;
                if let Some(first) = plan.clauses.first() {
                    let cid = on_clause0_ready(plan.route, first);
                    let pcm = tts.synthesize_clause(first)?;
                    let _ = on_clause0_audio_chunk(cid, &pcm)?;
                }
                Ok(plan)
            }
        }
    }

    fn plan_revised(
        &mut self,
        user_text: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
    ) -> Result<Vec<String>, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { planner, .. } => {
                planner.plan_revised_continuation(user_text, committed_prefix, facts, guidance)
            }
            Self::Synthetic { planner, .. } => {
                planner.plan_revised_continuation(user_text, committed_prefix, facts, guidance)
            }
        }
    }

    fn synthesize_clause_streaming(
        &mut self,
        text: &str,
        on_chunk: &mut dyn FnMut(&[f32]) -> Result<bool, String>,
    ) -> Result<Vec<f32>, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Neural { tts, .. } => tts.synthesize_clause_streaming(text, on_chunk),
            Self::Synthetic { tts, .. } => tts.synthesize_clause_streaming(text, on_chunk),
        }
    }
}

/// Shared session harness wiring `FullDuplexAudioBridge`, `RevisionController`, `McpSessionStore`,
/// 20 ms real-time frame pacing, and the dedicated GPU inference thread.
struct LiveSessionHarness {
    bridge: Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: Arc<Mutex<SharedTurnHorizon>>,
    vad_gate_cfg: Arc<Mutex<VadGateConfig>>,
    vad_cfg_dirty: Arc<AtomicBool>,
    cancel_flag: Arc<AtomicBool>,
    turn_active: Arc<AtomicBool>,
    worker_tx: std::sync::mpsc::Sender<WorkerInput>,
    mcp_forward_task: tokio::task::JoinHandle<()>,
    pacer_task: tokio::task::JoinHandle<()>,
}

impl LiveSessionHarness {
    fn initial_vad_gate_cfg(&self) -> VadGateConfig {
        self.vad_gate_cfg
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

fn start_live_session_harness(
    engine: Arc<SharedVoiceEngine>,
    mcp_store: Arc<McpSessionStore>,
    session_id: String,
    out_sink: SessionOutSink,
) -> LiveSessionHarness {
    let preset = AsrChunkPreset::Ms160;
    let next_turn = mcp_store.next_turn_counter(&session_id);
    let initial_turn_id = format!("turn_{next_turn:03}");
    let default_spec = engine.default_speculation().clone();
    mcp_store.upsert_session_with_dispatch(&session_id, &initial_turn_id, unix_now_ms(), None);
    let _ = mcp_store.configure_speculation(
        &session_id,
        None,
        SpeculationTimeoutPatch {
            soft_timeout_ms: Some(default_spec.soft_timeout_ms),
            hard_timeout_ms: Some(default_spec.hard_timeout_ms),
            ..Default::default()
        },
    );
    let (init_scenario, _init_voice, init_turn_taking) =
        mcp_store.initial_session_configs(&session_id);
    mcp_store.publish_event(
        &session_id,
        "session.started",
        json!({
            "mode": engine.mode_label(),
            "agent_name": init_scenario.agent_name,
            "routing_mode": init_scenario.routing_mode,
        }),
    );

    let bridge = Arc::new(Mutex::new(FullDuplexAudioBridge::new(preset)));
    let horizon = Arc::new(Mutex::new(SharedTurnHorizon {
        session_id: session_id.clone(),
        revision: RevisionController::new(&session_id, &initial_turn_id),
    }));
    let vad_gate_cfg = Arc::new(Mutex::new(VadGateConfig::from_turn_taking(
        &init_turn_taking,
    )));
    let vad_cfg_dirty = Arc::new(AtomicBool::new(false));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let turn_active = Arc::new(AtomicBool::new(false));
    let (worker_tx, worker_rx) = std::sync::mpsc::channel::<WorkerInput>();

    let mut mcp_cmd_rx = mcp_store.attach_engine_channel();
    let worker_tx_mcp = worker_tx.clone();
    let bridge_mcp = Arc::clone(&bridge);
    let vad_cfg_mcp = Arc::clone(&vad_gate_cfg);
    let vad_dirty_mcp = Arc::clone(&vad_cfg_dirty);
    let cancel_mcp = Arc::clone(&cancel_flag);
    let out_mcp = out_sink.clone();
    let sid_mcp = session_id.clone();
    let mcp_forward_task = tokio::spawn(async move {
        while let Some(cmd) = mcp_cmd_rx.recv().await {
            match &cmd {
                McpEngineCommand::SpeechInterrupted { session_id: s, .. } if s == &sid_mcp => {
                    cancel_mcp.store(true, Ordering::SeqCst);
                    if let Ok(mut b) = bridge_mcp.lock() {
                        b.clear_on_barge_in();
                    }
                    out_mcp.flush_barge_in();
                    out_mcp.send_json(json!({ "type": "barge_in", "source": "mcp_interrupt" }));
                }
                McpEngineCommand::TurnTakingConfigured {
                    session_id: target_opt,
                    turn_taking,
                } if target_opt.as_deref().is_none_or(|s| s == sid_mcp) => {
                    if let Ok(mut g) = vad_cfg_mcp.lock() {
                        *g = VadGateConfig::from_turn_taking(turn_taking);
                        vad_dirty_mcp.store(true, Ordering::Release);
                    }
                    out_mcp.send_json(json!({
                        "type": "turn_taking_configured",
                        "turn_taking": turn_taking
                    }));
                }
                McpEngineCommand::ProactiveSay { request }
                    if request.session_id == sid_mcp && request.interrupt_if_speaking =>
                {
                    cancel_mcp.store(true, Ordering::SeqCst);
                    if let Ok(mut b) = bridge_mcp.lock() {
                        b.clear_on_barge_in();
                    }
                    out_mcp.flush_barge_in();
                }
                _ => {}
            }
            if worker_tx_mcp.send(WorkerInput::McpCommand(cmd)).is_err() {
                break;
            }
        }
    });

    out_sink.send_json(json!({
        "type": "session_ready",
        "session_id": session_id,
        "turn_id": initial_turn_id,
        "mode": engine.mode_label(),
        "agent_name": init_scenario.agent_name,
        "routing_mode": init_scenario.routing_mode,
        "sample_rate_hz": 48_000,
        "soft_timeout_ms": default_spec.soft_timeout_ms,
        "hard_timeout_ms": default_spec.hard_timeout_ms,
    }));

    let engine_worker = Arc::clone(&engine);
    let bridge_worker = Arc::clone(&bridge);
    let horizon_worker = Arc::clone(&horizon);
    let mcp_worker = Arc::clone(&mcp_store);
    let cancel_worker = Arc::clone(&cancel_flag);
    let turn_active_worker = Arc::clone(&turn_active);
    let out_worker = out_sink.clone();
    let sid_worker = session_id.clone();

    std::thread::Builder::new()
        .name(format!("qv-gpu-{session_id}"))
        .spawn(move || {
            run_gpu_worker_loop(
                engine_worker,
                preset,
                sid_worker,
                worker_rx,
                bridge_worker,
                horizon_worker,
                mcp_worker,
                cancel_worker,
                turn_active_worker,
                out_worker,
            );
        })
        .expect("failed to spawn qv-gpu session worker");

    let bridge_pacer = Arc::clone(&bridge);
    let horizon_pacer = Arc::clone(&horizon);
    let mcp_pacer = Arc::clone(&mcp_store);
    let out_pacer = out_sink.clone();
    let pacer_task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(20));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let silence_frame_48k = vec![0.0f32; 960];
        loop {
            ticker.tick().await;
            let maybe_frame = bridge_pacer
                .lock()
                .ok()
                .and_then(|mut b| b.pop_20ms_frame_48k());
            let Some(frame) = maybe_frame else {
                // Keep WebRTC RTP timestamps + sequence numbers locked at a rock-solid 50.00 Hz
                // across inter-clause and inter-turn silence so browser NetEq never clock-warps!
                if matches!(out_pacer, SessionOutSink::WebRtc(_))
                    && !out_pacer.send_frame_48k(silence_frame_48k.clone())
                {
                    break;
                }
                continue;
            };

            if let Some(committed_id) = frame.newly_committed_clause_id {
                let mut committed_event: Option<(String, String, String, Value)> = None;
                if let Ok(mut h) = horizon_pacer.lock() {
                    while h
                        .revision
                        .snapshot()
                        .buffered
                        .first()
                        .is_some_and(|c| c.clause_id <= committed_id)
                    {
                        if let Some(c) = h.revision.commit_next_buffered().cloned() {
                            let snap = h.revision.snapshot();
                            committed_event = Some((
                                h.session_id.clone(),
                                snap.turn_id.clone(),
                                c.text,
                                serde_json::to_value(&snap).unwrap_or_default(),
                            ));
                        } else {
                            break;
                        }
                    }
                    mcp_pacer.sync_revision_controller(&h.session_id, h.revision.clone());
                }

                if let Some((sid, tid, text, snap_json)) = committed_event {
                    mcp_pacer.record_assistant_committed(
                        &sid,
                        &tid,
                        committed_id,
                        &text,
                        unix_now_ms(),
                    );
                    out_pacer.send_json(json!({
                        "type": "speech_plan",
                        "plan": snap_json
                    }));
                }
            }

            if !out_pacer.send_frame_48k(frame.samples) {
                break;
            }
        }
    });

    LiveSessionHarness {
        bridge,
        horizon,
        vad_gate_cfg,
        vad_cfg_dirty,
        cancel_flag,
        turn_active,
        worker_tx,
        mcp_forward_task,
        pacer_task,
    }
}

/// Processes a 16 kHz audio chunk through Silero VAD v5 + `VadGate` + Stage 2 `FloorManager`.
#[allow(clippy::too_many_arguments)]
fn feed_ingress_16k_chunk(
    chunk: Vec<f32>,
    now_ms: u64,
    session_id: &str,
    vad_session: &mut Option<qv_audio::SileroVadSession>,
    vad_gate: &mut VadGate,
    vad_gate_cfg: &Arc<Mutex<VadGateConfig>>,
    vad_cfg_dirty: &Arc<AtomicBool>,
    floor_mgr: &mut FloorManager,
    preroll: &mut PreRollBuffer,
    speech_active: &mut bool,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    _turn_active: &Arc<AtomicBool>,
    worker_tx: &std::sync::mpsc::Sender<WorkerInput>,
    out_sink: &SessionOutSink,
) {
    if vad_cfg_dirty.swap(false, Ordering::AcqRel)
        && let Ok(g) = vad_gate_cfg.lock()
    {
        vad_gate.update_config(g.clone());
    }
    let assistant_speaking = bridge.lock().map(|b| b.is_speaking()).unwrap_or(false);
    if assistant_speaking && floor_mgr.state() != FloorState::AssistantResponding {
        floor_mgr.notify_assistant_speaking(now_ms);
    } else if !assistant_speaking && floor_mgr.state() == FloorState::AssistantResponding {
        floor_mgr.notify_assistant_finished();
    }

    if let Some(vad) = vad_session.as_mut() {
        let probs = vad.push_samples(&chunk);
        let mut endpoint_ts: Option<u64> = None;

        for (w_idx, &p) in probs.iter().enumerate() {
            let win_ts = now_ms + (w_idx as u64) * 32;
            let _ = floor_mgr.step(FloorObservation {
                timestamp_ms: win_ts,
                vad_speech_active: p >= 0.5,
                vad_probability: p,
                latest_hypothesis: None,
                endpoint_signal: None,
                assistant_audio_playing: assistant_speaking,
            });

            // Only treat mic onset as barge-in when QuixiVoice is audibly playing audio (`assistant_speaking`).
            // During silent `[HOLD]` / `[PASSTHROUGH]` waits, normal `SpeechDetected -> TurnSilenceReached`
            // captures speech and only supersedes once ASR confirms non-empty spoken words!
            for ev in vad_gate.observe_window(p, assistant_speaking) {
                match ev {
                    VadEvent::SpeechDetected { probability } => {
                        *speech_active = true;
                        mcp_store.set_floor_state(session_id, FloorState::UserActive);
                        let pre = preroll.drain_all();
                        if !pre.is_empty() {
                            let pre_ms = ((pre.len() as u64) * 1000) / 16_000;
                            let _ = worker_tx.send(WorkerInput::AudioChunk16k {
                                timestamp_ms: win_ts.saturating_sub(pre_ms),
                                pcm_16k: pre,
                            });
                        }
                        out_sink.send_json(json!({
                            "type": "vad",
                            "event": "speech_detected",
                            "probability": probability
                        }));
                    }
                    VadEvent::BargeInConfirmed { probability } => {
                        *speech_active = true;
                        cancel_flag.store(true, Ordering::SeqCst);
                        let _ = floor_mgr.force_yield(win_ts, "vad_barge_in");
                        if let Ok(mut b) = bridge.lock() {
                            b.clear_on_barge_in();
                        }
                        out_sink.flush_barge_in();
                        if let Ok(mut h) = horizon.lock() {
                            h.revision.cancel_uncommitted_on_barge_in();
                            mcp_store.sync_revision_controller(&h.session_id, h.revision.clone());
                        }
                        mcp_store.set_floor_state(session_id, FloorState::Yielding);
                        mcp_store.publish_event(
                            session_id,
                            "assistant.interrupted",
                            json!({ "source": "vad_barge_in", "probability": probability }),
                        );
                        out_sink.send_json(json!({
                            "type": "barge_in",
                            "source": "vad",
                            "probability": probability
                        }));
                        // Do NOT reset ASR here: `SpeechDetected` already started capturing
                        // the user's pre-roll + onset windows for this barge-in utterance!
                        let _ = worker_tx.send(WorkerInput::VoiceBargeInInterrupt);
                    }
                    VadEvent::TurnSilenceReached { silence_ms } => {
                        if *speech_active {
                            *speech_active = false;
                            endpoint_ts = Some(win_ts);
                            out_sink.send_json(json!({
                                "type": "vad",
                                "event": "turn_silence_reached",
                                "silence_ms": silence_ms
                            }));
                        }
                    }
                }
            }
        }
        if *speech_active || endpoint_ts.is_some() {
            let _ = worker_tx.send(WorkerInput::AudioChunk16k {
                timestamp_ms: now_ms,
                pcm_16k: chunk,
            });
        } else {
            preroll.push(&chunk);
        }
        if let Some(ep_ms) = endpoint_ts {
            let _ = worker_tx.send(WorkerInput::EndpointReached {
                timestamp_ms: ep_ms,
            });
        }
    } else {
        let _ = worker_tx.send(WorkerInput::AudioChunk16k {
            timestamp_ms: now_ms,
            pcm_16k: chunk,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_client_control_json(
    ctrl: Value,
    now_ms: u64,
    session_id: &str,
    ingress_sr: &mut u32,
    ingress_resampler: &mut StreamingResampler,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    worker_tx: &std::sync::mpsc::Sender<WorkerInput>,
    out_sink: &SessionOutSink,
) {
    match ctrl.get("type").and_then(Value::as_str) {
        Some("config") => {
            if let Some(sr) = ctrl.get("sample_rate").and_then(Value::as_u64) {
                let sr = sr as u32;
                if sr > 0 && sr != *ingress_sr {
                    *ingress_sr = sr;
                    *ingress_resampler = StreamingResampler::new(sr, 16_000);
                }
            }
        }
        Some("configure_speculation") => {
            let patch = SpeculationTimeoutPatch {
                soft_timeout_ms: ctrl.get("soft_timeout_ms").and_then(Value::as_u64),
                hard_timeout_ms: ctrl.get("hard_timeout_ms").and_then(Value::as_u64),
                ..Default::default()
            };
            if let Ok(snap) = mcp_store.configure_speculation(session_id, None, patch.clone()) {
                let _ = worker_tx.send(WorkerInput::ConfigureSpeculation { patch });
                out_sink.send_json(json!({
                    "type": "speculation_state",
                    "state": snap.state,
                    "soft_timeout_ms": snap.config.soft_timeout_ms,
                    "hard_timeout_ms": snap.config.hard_timeout_ms
                }));
            }
        }
        Some("text_utterance") => {
            if let Some(utterance) = ctrl.get("text").and_then(Value::as_str)
                && !utterance.trim().is_empty()
            {
                let turn_patch = if ctrl.get("soft_timeout_ms").is_some()
                    || ctrl.get("hard_timeout_ms").is_some()
                {
                    Some(SpeculationTimeoutPatch {
                        soft_timeout_ms: ctrl.get("soft_timeout_ms").and_then(Value::as_u64),
                        hard_timeout_ms: ctrl.get("hard_timeout_ms").and_then(Value::as_u64),
                        ..Default::default()
                    })
                } else {
                    None
                };
                cancel_flag.store(true, Ordering::SeqCst);
                if let Ok(mut b) = bridge.lock() {
                    b.clear_on_barge_in();
                }
                out_sink.flush_barge_in();
                let _ = worker_tx.send(WorkerInput::DirectTextUtterance {
                    timestamp_ms: now_ms,
                    text: utterance.trim().to_string(),
                    turn_patch,
                });
            }
        }
        Some("barge_in") => {
            cancel_flag.store(true, Ordering::SeqCst);
            if let Ok(mut b) = bridge.lock() {
                b.clear_on_barge_in();
            }
            out_sink.flush_barge_in();
            let _ = worker_tx.send(WorkerInput::ManualBargeInReset);
        }
        _ => {}
    }
}

/// Runs a live full-duplex WebSocket `AudioWorklet` voice session (`/ws/audio`).
pub async fn run_ws_voice_session(
    ws: WebSocket,
    engine: Arc<SharedVoiceEngine>,
    mcp_store: Arc<McpSessionStore>,
    session_id: String,
) {
    let (ws_out_tx, mut ws_out_rx) = mpsc::unbounded_channel::<Message>();
    let out_sink = SessionOutSink::WebSocket(ws_out_tx);
    let harness = start_live_session_harness(
        Arc::clone(&engine),
        Arc::clone(&mcp_store),
        session_id.clone(),
        out_sink.clone(),
    );

    let (mut ws_sink, mut ws_stream) = ws.split();
    let writer_task = tokio::spawn(async move {
        while let Some(msg) = ws_out_rx.recv().await {
            if ws_sink.send(msg).await.is_err() {
                break;
            }
        }
    });

    let preset = AsrChunkPreset::Ms160;
    let mut ingress_sr = 48_000u32;
    let mut ingress_resampler = StreamingResampler::webrtc_to_asr();
    let mut fifo_16k: Vec<f32> = Vec::with_capacity(preset.samples_at_16khz() * 2);
    let mut vad_session = engine.vad_model().map(|m| m.new_session());
    let mut vad_gate = VadGate::new(harness.initial_vad_gate_cfg());
    let mut floor_mgr = FloorManager::new(FloorConfig::default());
    let mut preroll = PreRollBuffer::default_16khz();
    let session_t0 = Instant::now();
    let mut speech_active = false;

    while let Some(Ok(msg)) = ws_stream.next().await {
        let now_ms = session_t0.elapsed().as_millis() as u64;
        match msg {
            Message::Binary(bytes) => {
                if bytes.len() < 2 {
                    continue;
                }
                let mut pcm_in = Vec::with_capacity(bytes.len() / 2);
                for b in bytes.chunks_exact(2) {
                    let s = i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0;
                    pcm_in.push(s);
                }
                let samples_16k = if ingress_sr == 16_000 {
                    pcm_in
                } else {
                    ingress_resampler.process(&pcm_in)
                };
                fifo_16k.extend_from_slice(&samples_16k);

                let chunk_len = SILERO_VAD_WINDOW_SAMPLES;
                while fifo_16k.len() >= chunk_len {
                    let chunk: Vec<f32> = fifo_16k.drain(..chunk_len).collect();
                    feed_ingress_16k_chunk(
                        chunk,
                        now_ms,
                        &session_id,
                        &mut vad_session,
                        &mut vad_gate,
                        &harness.vad_gate_cfg,
                        &harness.vad_cfg_dirty,
                        &mut floor_mgr,
                        &mut preroll,
                        &mut speech_active,
                        &harness.bridge,
                        &harness.horizon,
                        &mcp_store,
                        &harness.cancel_flag,
                        &harness.turn_active,
                        &harness.worker_tx,
                        &out_sink,
                    );
                }
            }
            Message::Text(txt) => {
                if let Ok(ctrl) = serde_json::from_str::<Value>(&txt) {
                    handle_client_control_json(
                        ctrl,
                        now_ms,
                        &session_id,
                        &mut ingress_sr,
                        &mut ingress_resampler,
                        &harness.bridge,
                        &mcp_store,
                        &harness.cancel_flag,
                        &harness.worker_tx,
                        &out_sink,
                    );
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    let _ = harness.worker_tx.send(WorkerInput::Shutdown);
    harness.mcp_forward_task.abort();
    harness.pacer_task.abort();
    writer_task.abort();
    mcp_store.publish_event(&session_id, "session.ended", json!({}));
    mcp_store.mark_session_disconnected(&session_id);
}

/// Runs a live pure-Rust Direct WebRTC (`str0m` DTLS-SRTP + `mousiki` 48 kHz Opus + `RTCDataChannel`) voice session.
pub async fn run_webrtc_voice_session(
    mut peer: WebRtcPeerHandle,
    engine: Arc<SharedVoiceEngine>,
    mcp_store: Arc<McpSessionStore>,
) {
    let session_id = peer.session_id.clone();
    let out_sink = SessionOutSink::WebRtc(peer.egress_tx.clone());
    let harness = start_live_session_harness(
        Arc::clone(&engine),
        Arc::clone(&mcp_store),
        session_id.clone(),
        out_sink.clone(),
    );

    let preset = AsrChunkPreset::Ms160;
    let mut ingress_sr = 48_000u32;
    let mut ingress_resampler = StreamingResampler::webrtc_to_asr();
    let mut fifo_16k: Vec<f32> = Vec::with_capacity(preset.samples_at_16khz() * 2);
    let mut vad_session = engine.vad_model().map(|m| m.new_session());
    let mut vad_gate = VadGate::new(harness.initial_vad_gate_cfg());
    let mut floor_mgr = FloorManager::new(FloorConfig::default());
    let mut preroll = PreRollBuffer::default_16khz();
    let session_t0 = Instant::now();
    let mut speech_active = false;

    loop {
        let now_ms = session_t0.elapsed().as_millis() as u64;
        tokio::select! {
            pcm_opt = peer.ingress_48k_rx.recv() => {
                let Some(pcm_48k) = pcm_opt else { break; };
                let samples_16k = ingress_resampler.process(&pcm_48k);
                fifo_16k.extend_from_slice(&samples_16k);
                let chunk_len = SILERO_VAD_WINDOW_SAMPLES;
                while fifo_16k.len() >= chunk_len {
                    let chunk: Vec<f32> = fifo_16k.drain(..chunk_len).collect();
                    feed_ingress_16k_chunk(
                        chunk,
                        now_ms,
                        &session_id,
                        &mut vad_session,
                        &mut vad_gate,
                        &harness.vad_gate_cfg,
                        &harness.vad_cfg_dirty,
                        &mut floor_mgr,
                        &mut preroll,
                        &mut speech_active,
                        &harness.bridge,
                        &harness.horizon,
                        &mcp_store,
                        &harness.cancel_flag,
                        &harness.turn_active,
                        &harness.worker_tx,
                        &out_sink,
                    );
                }
            }
            ev_opt = peer.events_rx.recv() => {
                match ev_opt {
                    Some(WebRtcPeerEvent::DataChannelOpen { .. })
                    | Some(WebRtcPeerEvent::Connected) => {}
                    Some(WebRtcPeerEvent::DataChannelJson(txt)) => {
                        if let Ok(ctrl) = serde_json::from_str::<Value>(&txt) {
                            handle_client_control_json(
                                ctrl,
                                now_ms,
                                &session_id,
                                &mut ingress_sr,
                                &mut ingress_resampler,
                                &harness.bridge,
                                &mcp_store,
                                &harness.cancel_flag,
                                &harness.worker_tx,
                                &out_sink,
                            );
                        }
                    }
                    Some(WebRtcPeerEvent::Disconnected) | None => break,
                }
            }
        }
    }

    let _ = harness.worker_tx.send(WorkerInput::Shutdown);
    harness.mcp_forward_task.abort();
    harness.pacer_task.abort();
    mcp_store.publish_event(&session_id, "session.ended", json!({}));
    mcp_store.mark_session_disconnected(&session_id);
}

/// Runs a LiveKit SFU room participant voice session (`--enable-livekit-worker`).
pub async fn run_livekit_voice_session(
    mut lk: LiveKitWorkerHandle,
    engine: Arc<SharedVoiceEngine>,
    mcp_store: Arc<McpSessionStore>,
    session_id: String,
) {
    let out_sink = SessionOutSink::WebRtc(lk.egress_tx.clone());
    let harness = start_live_session_harness(
        Arc::clone(&engine),
        Arc::clone(&mcp_store),
        session_id.clone(),
        out_sink.clone(),
    );

    let preset = AsrChunkPreset::Ms160;
    let mut ingress_resampler = StreamingResampler::webrtc_to_asr();
    let mut fifo_16k: Vec<f32> = Vec::with_capacity(preset.samples_at_16khz() * 2);
    let mut vad_session = engine.vad_model().map(|m| m.new_session());
    let mut vad_gate = VadGate::new(harness.initial_vad_gate_cfg());
    let mut floor_mgr = FloorManager::new(FloorConfig::default());
    let mut preroll = PreRollBuffer::default_16khz();
    let session_t0 = Instant::now();
    let mut speech_active = false;

    while let Some(pcm_48k) = lk.ingress_48k_rx.recv().await {
        let now_ms = session_t0.elapsed().as_millis() as u64;
        let samples_16k = ingress_resampler.process(&pcm_48k);
        fifo_16k.extend_from_slice(&samples_16k);
        let chunk_len = SILERO_VAD_WINDOW_SAMPLES;
        while fifo_16k.len() >= chunk_len {
            let chunk: Vec<f32> = fifo_16k.drain(..chunk_len).collect();
            feed_ingress_16k_chunk(
                chunk,
                now_ms,
                &session_id,
                &mut vad_session,
                &mut vad_gate,
                &harness.vad_gate_cfg,
                &harness.vad_cfg_dirty,
                &mut floor_mgr,
                &mut preroll,
                &mut speech_active,
                &harness.bridge,
                &harness.horizon,
                &mcp_store,
                &harness.cancel_flag,
                &harness.turn_active,
                &harness.worker_tx,
                &out_sink,
            );
        }
    }

    let _ = harness.worker_tx.send(WorkerInput::Shutdown);
    harness.mcp_forward_task.abort();
    harness.pacer_task.abort();
    mcp_store.publish_event(&session_id, "session.ended", json!({}));
    mcp_store.mark_session_disconnected(&session_id);
}

struct TurnActiveGuard<'a>(&'a AtomicBool);

impl<'a> TurnActiveGuard<'a> {
    fn enter(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::SeqCst);
        Self(flag)
    }
}

impl Drop for TurnActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[allow(clippy::large_enum_variant)]
enum InTurnOutcome {
    Continue,
    ExitTurn,
    Supersede(WorkerInput),
}

fn accept_asr_chunk(
    exec: &mut SessionExecutors,
    session_id: &str,
    timestamp_ms: u64,
    pcm_16k: Vec<f32>,
    latest_partial: &mut String,
    mcp_store: &Arc<McpSessionStore>,
    out_sink: &SessionOutSink,
) {
    let obs = AudioObservation {
        session_id: session_id.to_string(),
        source_track_id: Some("browser_mic".to_string()),
        timestamp_ms,
        sample_rate_hz: 16_000,
        pcm_f32: pcm_16k,
    };
    if let Ok(hyps) = exec.accept_audio(&obs) {
        for hyp in hyps {
            if !hyp.text.trim().is_empty() {
                latest_partial.clone_from(&hyp.text);
            }
            mcp_store.record_user_hypothesis(&hyp);
            out_sink.send_json(json!({
                "type": "asr_partial",
                "text": hyp.text,
                "revision": hyp.revision
            }));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_worker_loop(
    engine: Arc<SharedVoiceEngine>,
    preset: AsrChunkPreset,
    session_id: String,
    rx: std::sync::mpsc::Receiver<WorkerInput>,
    bridge: Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: Arc<McpSessionStore>,
    cancel_flag: Arc<AtomicBool>,
    turn_active: Arc<AtomicBool>,
    out_sink: SessionOutSink,
) {
    let (init_scenario, init_voice, _init_tt) = mcp_store.initial_session_configs(&session_id);
    let mut exec =
        match SessionExecutors::create(&engine, preset, init_scenario.clone(), &init_voice) {
            Ok(e) => e,
            Err(err) => {
                warn!(error = %err, "Failed to initialize session GPU executors");
                out_sink.send_json(json!({ "type": "error", "message": err.to_string() }));
                return;
            }
        };

    let mut session_spec_cfg = engine.default_speculation().clone();
    let mut turn_counter = mcp_store.next_turn_counter(&session_id);
    let mut proactive_counter = 1u64;
    let mut active_user_text = String::new();
    let mut latest_partial = String::new();
    let mut steering_goal: Option<String> = None;
    let mut deferred_input: Option<WorkerInput> = None;

    if let Some(greet) = init_scenario
        .greeting
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        speak_proactive_utterance(
            &mut exec,
            &session_id,
            &mut proactive_counter,
            greet,
            false,
            &bridge,
            &horizon,
            &mcp_store,
            &cancel_flag,
            &out_sink,
        );
    }

    while let Some(item) = deferred_input.take().or_else(|| rx.recv().ok()) {
        match item {
            WorkerInput::Shutdown => break,
            WorkerInput::VoiceBargeInInterrupt => {
                // SpeechDetected already began feeding pre-roll + onset windows for this new
                // barge-in utterance; only clear `cancel_flag`, NEVER reset ASR here!
                cancel_flag.store(false, Ordering::SeqCst);
            }
            WorkerInput::ManualBargeInReset => {
                exec.reset_asr();
                latest_partial.clear();
                cancel_flag.store(false, Ordering::SeqCst);
            }
            WorkerInput::ConfigureSpeculation { patch } => {
                if let Ok(next) = session_spec_cfg.with_overrides(&patch) {
                    session_spec_cfg = next;
                }
            }
            WorkerInput::AudioChunk16k {
                timestamp_ms,
                pcm_16k,
            } => {
                accept_asr_chunk(
                    &mut exec,
                    &session_id,
                    timestamp_ms,
                    pcm_16k,
                    &mut latest_partial,
                    &mcp_store,
                    &out_sink,
                );
            }
            WorkerInput::EndpointReached { timestamp_ms } => {
                let final_text = match exec.flush_utterance(timestamp_ms) {
                    Ok(Some(hyp)) if !hyp.text.trim().is_empty() => {
                        mcp_store.record_user_hypothesis(&hyp);
                        hyp.text
                    }
                    _ => {
                        let fallback = latest_partial.clone();
                        mcp_store.finalize_open_user_utterance(
                            &session_id,
                            &fallback,
                            timestamp_ms,
                        );
                        fallback
                    }
                };
                exec.reset_asr();
                latest_partial.clear();

                let trimmed = final_text.trim().to_string();
                if trimmed.is_empty() {
                    continue;
                }

                active_user_text.clone_from(&trimmed);
                deferred_input = execute_assistant_turn(
                    &mut exec,
                    &session_id,
                    &mut turn_counter,
                    &mut proactive_counter,
                    &active_user_text,
                    &mut latest_partial,
                    &mut session_spec_cfg,
                    None,
                    &mut steering_goal,
                    &rx,
                    &bridge,
                    &horizon,
                    &mcp_store,
                    &cancel_flag,
                    &turn_active,
                    &out_sink,
                );
            }
            WorkerInput::SpokenUtterance { text } => {
                active_user_text.clone_from(&text);
                deferred_input = execute_assistant_turn(
                    &mut exec,
                    &session_id,
                    &mut turn_counter,
                    &mut proactive_counter,
                    &active_user_text,
                    &mut latest_partial,
                    &mut session_spec_cfg,
                    None,
                    &mut steering_goal,
                    &rx,
                    &bridge,
                    &horizon,
                    &mcp_store,
                    &cancel_flag,
                    &turn_active,
                    &out_sink,
                );
            }
            WorkerInput::DirectTextUtterance {
                timestamp_ms,
                text,
                turn_patch,
            } => {
                let turn_id = format!("turn_{turn_counter:03}");
                let synthetic_hyp = SpeechHypothesis {
                    session_id: session_id.clone(),
                    utterance_id: turn_id,
                    speaker_id: Some("browser_user".to_string()),
                    revision: 1,
                    start_ms: timestamp_ms,
                    end_ms: timestamp_ms,
                    text: text.clone(),
                    stability: HypothesisStability::Final,
                    overlap: false,
                };
                mcp_store.record_user_hypothesis(&synthetic_hyp);
                active_user_text.clone_from(&text);
                deferred_input = execute_assistant_turn(
                    &mut exec,
                    &session_id,
                    &mut turn_counter,
                    &mut proactive_counter,
                    &active_user_text,
                    &mut latest_partial,
                    &mut session_spec_cfg,
                    turn_patch.as_ref(),
                    &mut steering_goal,
                    &rx,
                    &bridge,
                    &horizon,
                    &mcp_store,
                    &cancel_flag,
                    &turn_active,
                    &out_sink,
                );
            }
            WorkerInput::McpCommand(cmd) => {
                if let McpEngineCommand::SpeculationConfigured {
                    session_id: sid,
                    patch,
                    ..
                } = &cmd
                    && sid == &session_id
                    && let Ok(next) = session_spec_cfg.with_overrides(patch)
                {
                    session_spec_cfg = next;
                }
                handle_mcp_command(
                    cmd,
                    &mut exec,
                    &session_id,
                    &mut proactive_counter,
                    &active_user_text,
                    &mut steering_goal,
                    &bridge,
                    &horizon,
                    &mcp_store,
                    &cancel_flag,
                    &out_sink,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn speak_proactive_utterance(
    exec: &mut SessionExecutors,
    session_id: &str,
    proactive_counter: &mut u64,
    text: &str,
    interrupt_if_speaking: bool,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    out_sink: &SessionOutSink,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    cancel_flag.store(false, Ordering::SeqCst);

    let currently_speaking = bridge.lock().ok().is_some_and(|b| b.is_speaking());
    if interrupt_if_speaking || !currently_speaking {
        let proactive_tid = format!("proactive_{:03}", *proactive_counter);
        *proactive_counter += 1;
        if let Ok(mut b) = bridge.lock() {
            if interrupt_if_speaking {
                b.clear_on_barge_in();
            }
            b.reset_turn_commit_tracking();
        }
        if interrupt_if_speaking {
            out_sink.flush_barge_in();
        }
        if let Ok(mut h) = horizon.lock() {
            h.revision = RevisionController::new(session_id, &proactive_tid);
            mcp_store.sync_revision_controller(session_id, h.revision.clone());
        }
    }

    let clauses = {
        let split = qv_llm::split_into_spoken_clauses(trimmed);
        if split.is_empty() {
            vec![trimmed.to_string()]
        } else {
            split
        }
    };

    if let Ok(mut h) = horizon.lock() {
        for c in &clauses {
            h.revision.push_planned_clause(c.clone());
        }
        mcp_store.sync_revision_controller(session_id, h.revision.clone());
        out_sink.send_json(json!({
            "type": "proactive_speech",
            "text": trimmed,
            "plan": h.revision.snapshot()
        }));
    }

    while let Some(clause) = pop_next_planned_for_synthesis(session_id, horizon, mcp_store, out_sink)
    {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }
        stream_clause_to_bridge(exec, &clause, bridge, horizon, cancel_flag);
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_assistant_turn(
    exec: &mut SessionExecutors,
    session_id: &str,
    turn_counter: &mut u64,
    proactive_counter: &mut u64,
    user_text: &str,
    latest_partial: &mut String,
    session_spec_cfg: &mut SpeculationTimeoutConfig,
    turn_patch: Option<&SpeculationTimeoutPatch>,
    steering_goal: &mut Option<String>,
    rx: &std::sync::mpsc::Receiver<WorkerInput>,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    turn_active: &Arc<AtomicBool>,
    out_sink: &SessionOutSink,
) -> Option<WorkerInput> {
    let _turn_guard = TurnActiveGuard::enter(turn_active);
    cancel_flag.store(false, Ordering::SeqCst);
    if let Ok(mut b) = bridge.lock() {
        b.reset_turn_commit_tracking();
    }

    let turn_id = format!("turn_{:03}", *turn_counter);
    *turn_counter += 1;

    // Clock origin (`dispatched_at_ms`): strictly when QuixiVoice dispatches the user's request!
    let dispatched_at_ms = unix_now_ms();
    let turn_cfg = turn_patch
        .and_then(|p| session_spec_cfg.with_overrides(p).ok())
        .unwrap_or_else(|| session_spec_cfg.clone());
    let mut spec_tracker = TurnSpeculationTracker::new(&turn_id, dispatched_at_ms, turn_cfg.clone());

    mcp_store.upsert_session_with_dispatch(session_id, &turn_id, dispatched_at_ms, turn_patch);
    mcp_store.set_floor_state(session_id, FloorState::AssistantResponding);

    out_sink.send_json(json!({
        "type": "asr_final",
        "turn_id": turn_id,
        "text": user_text
    }));
    out_sink.send_json(json!({
        "type": "speculation_state",
        "turn_id": turn_id,
        "state": SpeculationState::Speculating,
        "elapsed_ms": 0,
        "soft_timeout_ms": turn_cfg.soft_timeout_ms,
        "hard_timeout_ms": turn_cfg.hard_timeout_ms,
    }));

    let mut rev_ctrl = RevisionController::new(session_id, &turn_id);
    if let Ok(mut h) = horizon.lock() {
        h.revision = rev_ctrl.clone();
        mcp_store.sync_revision_controller(session_id, h.revision.clone());
    }
    mcp_store.publish_event(session_id, "assistant.started", json!({ "turn_id": turn_id }));

    let is_wake_passthrough = mcp_store
        .scenario(Some(session_id))
        .is_some_and(|sc| sc.matches_agent_wake_phrase(user_text));

    let mut prompt_input = String::new();
    if let Some(mut hist) = mcp_store.transcript(session_id) {
        if hist
            .last()
            .is_some_and(|last| last.role == "user" && last.text.trim() == user_text.trim())
        {
            hist.pop();
        }
        let non_empty: Vec<_> = hist
            .into_iter()
            .filter(|e| !e.text.trim().is_empty() && (e.role != "user" || e.final_segment))
            .collect();
        let skip_n = non_empty.len().saturating_sub(6);
        let recent: Vec<_> = non_empty.into_iter().skip(skip_n).collect();
        if !recent.is_empty() {
            prompt_input.push_str("[Recent Conversation]\n");
            for entry in recent {
                let role_label = if entry.role == "assistant" {
                    "Assistant"
                } else {
                    "User"
                };
                prompt_input.push_str(&format!("{role_label}: {}\n", entry.text.trim()));
            }
            prompt_input.push_str("\n[Current User Utterance]\n");
        }
    }
    prompt_input.push_str(user_text);
    if let Some(g) = steering_goal.as_deref() {
        prompt_input.push_str(&format!("\n[Guidance: {g}]"));
    }

    // 1. Zero-latency Silent Pass-Through when user addresses the MCP agent directly (e.g. "Antigravity, ..."),
    //    OR Sub-500ms Streaming Route + Opening (`[DIRECT]` | `[HOLD]` | `[PASSTHROUGH]`) via Gemma 4 E2B + Ming 3.0 TTS!
    let turn_t0 = Instant::now();
    let mut logged_ttfa = false;
    let mut hold_announced_early = false;
    let plan: InitialTurnPlan = if is_wake_passthrough {
        info!(
            session_id = %session_id,
            turn_id = %turn_id,
            user_text = %user_text,
            "Wake-phrase match -> SilentHold pass-through directly to MCP agent"
        );
        hold_announced_early = true;
        mcp_store.publish_event(
            session_id,
            "turn.routed",
            json!({
                "turn_id": turn_id,
                "route": TurnRouteMode::SilentHold,
                "user_text": user_text,
                "clauses": [],
            }),
        );
        out_sink.send_json(json!({
            "type": "turn_routed",
            "turn_id": turn_id,
            "route": TurnRouteMode::SilentHold,
            "clauses": [],
        }));
        mcp_store.publish_event(
            session_id,
            "turn.awaiting_mcp",
            json!({
                "turn_id": turn_id,
                "user_text": user_text,
                "hold_text": "",
                "silent_passthrough": true,
            }),
        );
        InitialTurnPlan {
            route: TurnRouteMode::SilentHold,
            clauses: Vec::new(),
        }
    } else {
        match exec.plan_and_stream_first_clause(
            &prompt_input,
            |route, clause0_text| {
                let cid = rev_ctrl.push_planned_clause(clause0_text);
                let _ = rev_ctrl.mark_next_synthesized();
                if let Ok(mut h) = horizon.lock() {
                    h.revision = rev_ctrl.clone();
                    mcp_store.sync_revision_controller(session_id, h.revision.clone());
                    out_sink.send_json(json!({
                        "type": "speech_plan",
                        "plan": h.revision.snapshot()
                    }));
                }
                if route == TurnRouteMode::Hold && !hold_announced_early {
                    hold_announced_early = true;
                    mcp_store.publish_event(
                        session_id,
                        "turn.routed",
                        json!({
                            "turn_id": turn_id,
                            "route": route,
                            "user_text": user_text,
                            "clauses": [clause0_text],
                        }),
                    );
                    out_sink.send_json(json!({
                        "type": "turn_routed",
                        "turn_id": turn_id,
                        "route": route,
                        "clauses": [clause0_text],
                    }));
                    mcp_store.publish_event(
                        session_id,
                        "turn.awaiting_mcp",
                        json!({
                            "turn_id": turn_id,
                            "user_text": user_text,
                            "hold_text": clause0_text,
                            "silent_passthrough": false,
                        }),
                    );
                }
                cid
            },
            &mut |cid, chunk_44k| {
                if cancel_flag.load(Ordering::SeqCst) {
                    return Ok(false);
                }
                if !logged_ttfa {
                    logged_ttfa = true;
                    let ttfa_ms = turn_t0.elapsed().as_secs_f64() * 1_000.0;
                    info!(
                        session_id = %session_id,
                        turn_id = %turn_id,
                        ttfa_ms = format!("{ttfa_ms:.1}"),
                        "Sub-500ms streaming first audio chunk queued"
                    );
                    out_sink.send_json(json!({
                        "type": "ttfa_telemetry",
                        "turn_id": turn_id,
                        "ttfa_ms": ttfa_ms,
                    }));
                }
                if let Ok(mut b) = bridge.lock() {
                    b.enqueue_clause_44k(cid, chunk_44k);
                }
                Ok(true)
            },
        ) {
            Ok(p) => p,
            Err(e) => {
                warn!(error = %e, "Gemma streaming initial plan failed");
                return None;
            }
        }
    };

    if !hold_announced_early {
        mcp_store.publish_event(
            session_id,
            "turn.routed",
            json!({
                "turn_id": turn_id,
                "route": plan.route,
                "user_text": user_text,
                "clauses": plan.clauses,
            }),
        );
        out_sink.send_json(json!({
            "type": "turn_routed",
            "turn_id": turn_id,
            "route": plan.route,
            "clauses": plan.clauses,
        }));
    }

    // Push remaining initial clauses (#1..#N) into Planned zone
    if let Ok(mut h) = horizon.lock() {
        for c in plan.clauses.iter().skip(1) {
            h.revision.push_planned_clause(c.clone());
        }
        mcp_store.sync_revision_controller(session_id, h.revision.clone());
        out_sink.send_json(json!({
            "type": "speech_plan",
            "plan": h.revision.snapshot()
        }));
    }

    // Fast Path (`TurnRouteMode::Direct`): Gemma answered locally from persona / capabilities /
    // pinned facts — synthesize any second clause and complete the turn immediately without waiting on MCP!
    if plan.route == TurnRouteMode::Direct {
        loop {
            while let Ok(pending) = rx.try_recv() {
                match process_in_turn_input(
                    pending,
                    exec,
                    session_id,
                    proactive_counter,
                    &turn_id,
                    user_text,
                    latest_partial,
                    session_spec_cfg,
                    &mut spec_tracker,
                    steering_goal,
                    bridge,
                    horizon,
                    mcp_store,
                    cancel_flag,
                    out_sink,
                ) {
                    InTurnOutcome::Continue => {}
                    InTurnOutcome::ExitTurn => return None,
                    InTurnOutcome::Supersede(next_item) => return Some(next_item),
                }
            }
            if cancel_flag.load(Ordering::SeqCst) {
                let now_ms = unix_now_ms();
                let _ = spec_tracker.on_interrupted(now_ms, "barge_in");
                mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
                return None;
            }
            let Some(clause) =
                pop_next_planned_for_synthesis(session_id, horizon, mcp_store, out_sink)
            else {
                break;
            };
            stream_clause_to_bridge(exec, &clause, bridge, horizon, cancel_flag);
        }

        let done_ms = unix_now_ms();
        let _ = spec_tracker.on_agent_response(done_ms);
        let _ = spec_tracker.on_delivery_complete(done_ms);
        mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
        mcp_store.set_floor_state(session_id, FloorState::Listening);
        let response_text = plan.clauses.join(" ");
        mcp_store.publish_event(
            session_id,
            "turn.completed_locally",
            json!({
                "turn_id": turn_id,
                "user_text": user_text,
                "response_text": response_text,
            }),
        );
        out_sink.send_json(json!({
            "type": "speculation_state",
            "turn_id": turn_id,
            "state": SpeculationState::Complete,
            "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(done_ms),
            "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
            "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
            "reason": "direct_local",
        }));
        return None;
    }

    // Hold / SilentHold Path: wait quietly in silence for `context_inject` / `speech_say` / barge-in / timeout.
    if !hold_announced_early {
        mcp_store.publish_event(
            session_id,
            "turn.awaiting_mcp",
            json!({
                "turn_id": turn_id,
                "user_text": user_text,
                "hold_text": plan.clauses.join(" "),
                "silent_passthrough": plan.route == TurnRouteMode::SilentHold,
            }),
        );
    }

    // 2. Bounded Conversational Speculation Loop (`0..soft_timeout` -> `WINDING_DOWN` -> `HYDRATED` | `TIMED_OUT`)
    loop {
        // Synthesize any currently Planned clauses one by one while draining inbound commands/barge-ins first
        loop {
            while let Ok(pending) = rx.try_recv() {
                match process_in_turn_input(
                    pending,
                    exec,
                    session_id,
                    proactive_counter,
                    &turn_id,
                    user_text,
                    latest_partial,
                    session_spec_cfg,
                    &mut spec_tracker,
                    steering_goal,
                    bridge,
                    horizon,
                    mcp_store,
                    cancel_flag,
                    out_sink,
                ) {
                    InTurnOutcome::Continue => {}
                    InTurnOutcome::ExitTurn => return None,
                    InTurnOutcome::Supersede(next_item) => return Some(next_item),
                }
            }
            if cancel_flag.load(Ordering::SeqCst) {
                break;
            }
            let Some(clause) = pop_next_planned_for_synthesis(session_id, horizon, mcp_store, out_sink)
            else {
                break;
            };
            stream_clause_to_bridge(exec, &clause, bridge, horizon, cancel_flag);
        }

        if cancel_flag.load(Ordering::SeqCst) {
            // Drain any accompanying WorkerInput before concluding interrupt
            if let Ok(pending) = rx.try_recv() {
                match process_in_turn_input(
                    pending,
                    exec,
                    session_id,
                    proactive_counter,
                    &turn_id,
                    user_text,
                    latest_partial,
                    session_spec_cfg,
                    &mut spec_tracker,
                    steering_goal,
                    bridge,
                    horizon,
                    mcp_store,
                    cancel_flag,
                    out_sink,
                ) {
                    InTurnOutcome::Continue => continue,
                    InTurnOutcome::ExitTurn => return None,
                    InTurnOutcome::Supersede(next_item) => return Some(next_item),
                }
            }
            let _ = spec_tracker.on_interrupted(unix_now_ms(), "barge_in");
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            out_sink.send_json(json!({
                "type": "speculation_state",
                "turn_id": turn_id,
                "state": SpeculationState::Interrupted,
                "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(unix_now_ms()),
                "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
            }));
            return None;
        }

        let now_ms = unix_now_ms();
        // If already HYDRATED and all planned hydrated clauses are synthesized -> COMPLETE!
        if spec_tracker.state() == SpeculationState::Hydrated {
            let _ = spec_tracker.on_delivery_complete(now_ms);
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            mcp_store.set_floor_state(session_id, FloorState::Listening);
            out_sink.send_json(json!({
                "type": "speculation_state",
                "turn_id": turn_id,
                "state": SpeculationState::Complete,
                "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(now_ms),
                "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
            }));
            return None;
        }

        // Advance soft / hard deadlines from `dispatched_at_ms`
        let transitions = spec_tracker.poll_deadlines(now_ms);
        if !transitions.is_empty() {
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            let _ = mcp_store.poll_speculation_deadlines(session_id, now_ms);
        }
        for tr in transitions {
            match tr {
                SpeculationTransition::EnteredWindingDown { elapsed_ms, .. } => {
                    info!(
                        session_id = %session_id,
                        turn_id = %turn_id,
                        elapsed_ms,
                        "Soft timeout reached -> WINDING_DOWN (waiting silently for MCP until hard deadline)"
                    );
                    out_sink.send_json(json!({
                        "type": "speculation_state",
                        "turn_id": turn_id,
                        "state": SpeculationState::WindingDown,
                        "elapsed_ms": elapsed_ms,
                        "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                        "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
                    }));
                }
                SpeculationTransition::EnteredTimedOut {
                    elapsed_ms,
                    fallback_conclusion,
                    ..
                } => {
                    info!(
                        session_id = %session_id,
                        turn_id = %turn_id,
                        elapsed_ms,
                        "Hard speech timeout reached -> TIMED_OUT (speaking graceful fallback; external agent left running)"
                    );
                    out_sink.send_json(json!({
                        "type": "speculation_state",
                        "turn_id": turn_id,
                        "state": SpeculationState::TimedOut,
                        "elapsed_ms": elapsed_ms,
                        "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                        "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
                    }));
                    // Discard any remaining filler and speak the graceful fallback conclusion!
                    if let Ok(mut b) = bridge.lock() {
                        b.discard_uncommitted_for_revision();
                    }
                    if let Ok(mut h) = horizon.lock() {
                        h.revision.cancel_uncommitted_on_barge_in();
                        h.revision.push_planned_clause(fallback_conclusion);
                        mcp_store.sync_revision_controller(session_id, h.revision.clone());
                        out_sink.send_json(json!({
                            "type": "speech_plan",
                            "plan": h.revision.snapshot()
                        }));
                    }
                    if let Some(fb_clause) =
                        pop_next_planned_for_synthesis(session_id, horizon, mcp_store, out_sink)
                    {
                        stream_clause_to_bridge(exec, &fb_clause, bridge, horizon, cancel_flag);
                    }
                    let done_ms = unix_now_ms();
                    let _ = spec_tracker.on_delivery_complete(done_ms);
                    mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
                    mcp_store.set_floor_state(session_id, FloorState::Listening);
                    out_sink.send_json(json!({
                        "type": "speculation_state",
                        "turn_id": turn_id,
                        "state": SpeculationState::Complete,
                        "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(done_ms),
                        "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                        "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
                    }));
                    return None;
                }
                _ => {}
            }
        }

        // After speaking the single brief hold phrase (e.g. "Just a sec, let me look that up."),
        // wait quietly in silence for an MCP `context.inject`, `speech.say`, barge-in, user speech, or deadline tick.
        match rx.recv_timeout(Duration::from_millis(80)) {
            Ok(item) => {
                match process_in_turn_input(
                    item,
                    exec,
                    session_id,
                    proactive_counter,
                    &turn_id,
                    user_text,
                    latest_partial,
                    session_spec_cfg,
                    &mut spec_tracker,
                    steering_goal,
                    bridge,
                    horizon,
                    mcp_store,
                    cancel_flag,
                    out_sink,
                ) {
                    InTurnOutcome::Continue => {}
                    InTurnOutcome::ExitTurn => return None,
                    InTurnOutcome::Supersede(next_item) => return Some(next_item),
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

fn pop_next_planned_for_synthesis(
    session_id: &str,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    out_sink: &SessionOutSink,
) -> Option<qv_core::SpeechClause> {
    horizon.lock().ok().and_then(|mut h| {
        let next = h.revision.mark_next_synthesized().cloned();
        if next.is_some() {
            mcp_store.sync_revision_controller(session_id, h.revision.clone());
            out_sink.send_json(json!({
                "type": "speech_plan",
                "plan": h.revision.snapshot()
            }));
        }
        next
    })
}

fn stream_clause_to_bridge(
    exec: &mut SessionExecutors,
    clause: &qv_core::SpeechClause,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    cancel_flag: &Arc<AtomicBool>,
) {
    let cid = clause.clause_id;
    let res = exec.synthesize_clause_streaming(&clause.text, &mut |chunk_44k| {
        if cancel_flag.load(Ordering::SeqCst) {
            return Ok(false);
        }
        let still_valid = horizon
            .lock()
            .ok()
            .map(|h| {
                let snap = h.revision.snapshot();
                snap.buffered.iter().any(|c| c.clause_id == cid)
                    || snap.committed.iter().any(|c| c.clause_id == cid)
            })
            .unwrap_or(false);
        if !still_valid {
            return Ok(false);
        }
        if let Ok(mut b) = bridge.lock() {
            b.enqueue_clause_44k(cid, chunk_44k);
        }
        Ok(true)
    });
    if let Err(e) = res {
        warn!(error = %e, "Ming TTS streaming synthesis failed");
    }
}

/// Processes any `WorkerInput` arriving while `execute_assistant_turn` is running, ensuring
/// user microphone chunks, endpoints, and direct utterances are NEVER dropped.
#[allow(clippy::too_many_arguments)]
fn process_in_turn_input(
    item: WorkerInput,
    exec: &mut SessionExecutors,
    session_id: &str,
    proactive_counter: &mut u64,
    turn_id: &str,
    user_text: &str,
    latest_partial: &mut String,
    session_spec_cfg: &mut SpeculationTimeoutConfig,
    spec_tracker: &mut TurnSpeculationTracker,
    steering_goal: &mut Option<String>,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    out_sink: &SessionOutSink,
) -> InTurnOutcome {
    match item {
        WorkerInput::Shutdown => InTurnOutcome::Supersede(WorkerInput::Shutdown),
        WorkerInput::VoiceBargeInInterrupt => {
            // Audible speaker playback has already been flushed by `feed_ingress_16k_chunk`.
            // Do NOT abort `spec_tracker` yet: wait for `EndpointReached` to confirm ASR words
            // so throat-clears / mic bumps with empty ASR text never kill an in-flight MCP turn!
            cancel_flag.store(false, Ordering::SeqCst);
            InTurnOutcome::Continue
        }
        WorkerInput::ManualBargeInReset => {
            exec.reset_asr();
            latest_partial.clear();
            let now_ms = unix_now_ms();
            let _ = spec_tracker.on_interrupted(now_ms, "manual_barge_in");
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            out_sink.send_json(json!({
                "type": "speculation_state",
                "turn_id": turn_id,
                "state": SpeculationState::Interrupted,
                "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(now_ms),
                "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
            }));
            cancel_flag.store(false, Ordering::SeqCst);
            InTurnOutcome::ExitTurn
        }
        WorkerInput::AudioChunk16k {
            timestamp_ms,
            pcm_16k,
        } => {
            accept_asr_chunk(
                exec,
                session_id,
                timestamp_ms,
                pcm_16k,
                latest_partial,
                mcp_store,
                out_sink,
            );
            InTurnOutcome::Continue
        }
        WorkerInput::EndpointReached { timestamp_ms } => {
            let final_text = match exec.flush_utterance(timestamp_ms) {
                Ok(Some(hyp)) if !hyp.text.trim().is_empty() => {
                    mcp_store.record_user_hypothesis(&hyp);
                    hyp.text
                }
                _ => {
                    let fallback = latest_partial.clone();
                    mcp_store.finalize_open_user_utterance(session_id, &fallback, timestamp_ms);
                    fallback
                }
            };
            exec.reset_asr();
            latest_partial.clear();

            let trimmed = final_text.trim().to_string();
            if trimmed.is_empty() {
                // Non-verbal mic bump / cough / breath: keep the in-flight MCP turn alive!
                mcp_store.set_floor_state(session_id, FloorState::AssistantResponding);
                cancel_flag.store(false, Ordering::SeqCst);
                return InTurnOutcome::Continue;
            }

            let now_ms = unix_now_ms();
            let _ = spec_tracker.on_interrupted(now_ms, "superseded_by_utterance");
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            if let Ok(mut b) = bridge.lock() {
                b.clear_on_barge_in();
            }
            out_sink.flush_barge_in();
            if let Ok(mut h) = horizon.lock() {
                h.revision.cancel_uncommitted_on_barge_in();
                mcp_store.sync_revision_controller(session_id, h.revision.clone());
            }
            cancel_flag.store(false, Ordering::SeqCst);
            InTurnOutcome::Supersede(WorkerInput::SpokenUtterance { text: trimmed })
        }
        direct_utt @ (WorkerInput::DirectTextUtterance { .. }
        | WorkerInput::SpokenUtterance { .. }) => {
            let now_ms = unix_now_ms();
            let _ = spec_tracker.on_interrupted(now_ms, "superseded_by_utterance");
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            if let Ok(mut b) = bridge.lock() {
                b.clear_on_barge_in();
            }
            out_sink.flush_barge_in();
            if let Ok(mut h) = horizon.lock() {
                h.revision.cancel_uncommitted_on_barge_in();
                mcp_store.sync_revision_controller(session_id, h.revision.clone());
            }
            cancel_flag.store(false, Ordering::SeqCst);
            InTurnOutcome::Supersede(direct_utt)
        }
        WorkerInput::ConfigureSpeculation { patch } => {
            if let Ok(next) = session_spec_cfg.with_overrides(&patch) {
                *session_spec_cfg = next;
            }
            let _ = spec_tracker.apply_turn_patch(&patch);
            mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
            InTurnOutcome::Continue
        }
        WorkerInput::McpCommand(cmd) => {
            if let McpEngineCommand::SpeculationConfigured {
                session_id: sid,
                turn_id: tid_opt,
                patch,
            } = &cmd
                && sid == session_id
            {
                if tid_opt.is_none()
                    && let Ok(next) = session_spec_cfg.with_overrides(patch)
                {
                    *session_spec_cfg = next;
                }
                if tid_opt.as_deref().is_none_or(|t| t == turn_id) {
                    let _ = spec_tracker.apply_turn_patch(patch);
                }
            }
            if let McpEngineCommand::ProactiveSay { request } = &cmd
                && request.session_id == session_id
            {
                cancel_flag.store(false, Ordering::SeqCst);
                if request.turn_id.as_deref().is_none_or(|t| t == turn_id)
                    && let Some(extra_ms) = request.extend_hard_timeout_ms
                    && extra_ms > 0
                {
                    let cur_hard = spec_tracker.config().hard_timeout_ms;
                    let _ = spec_tracker.apply_turn_patch(&SpeculationTimeoutPatch {
                        hard_timeout_ms: Some(cur_hard.saturating_add(extra_ms)),
                        ..Default::default()
                    });
                    mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
                }
                if request.interrupt_if_speaking {
                    if let Ok(mut b) = bridge.lock() {
                        b.discard_uncommitted_for_revision();
                    }
                    if let Ok(mut h) = horizon.lock() {
                        h.revision.cancel_uncommitted_on_barge_in();
                    }
                }
                let clauses = {
                    let split = qv_llm::split_into_spoken_clauses(&request.text);
                    if split.is_empty() {
                        vec![request.text.clone()]
                    } else {
                        split
                    }
                };
                if let Ok(mut h) = horizon.lock() {
                    for c in clauses {
                        h.revision.push_planned_clause(c);
                    }
                    mcp_store.sync_revision_controller(session_id, h.revision.clone());
                    out_sink.send_json(json!({
                        "type": "proactive_speech",
                        "turn_id": turn_id,
                        "text": request.text,
                        "plan": h.revision.snapshot()
                    }));
                }
                // Synthesize immediately so a queued `ContextInjected` in `rx` cannot wipe this
                // `speech_say` message out of `Planned` before it reaches the audio bridge!
                while let Some(clause) =
                    pop_next_planned_for_synthesis(session_id, horizon, mcp_store, out_sink)
                {
                    if cancel_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    stream_clause_to_bridge(exec, &clause, bridge, horizon, cancel_flag);
                }
                return InTurnOutcome::Continue;
            }
            if let McpEngineCommand::ContextInjected { injection, .. } = &cmd
                && injection.session_id == session_id
                && injection.turn_id == turn_id
            {
                let now_ms = unix_now_ms();
                if spec_tracker.on_agent_response(now_ms).is_ok() {
                    mcp_store.sync_speculation_tracker(session_id, spec_tracker.clone());
                    out_sink.send_json(json!({
                        "type": "speculation_state",
                        "turn_id": turn_id,
                        "state": SpeculationState::Hydrated,
                        "elapsed_ms": spec_tracker.elapsed_since_dispatch_ms(now_ms),
                        "soft_timeout_ms": spec_tracker.config().soft_timeout_ms,
                        "hard_timeout_ms": spec_tracker.config().hard_timeout_ms,
                    }));
                }
            }
            handle_mcp_command(
                cmd,
                exec,
                session_id,
                proactive_counter,
                user_text,
                steering_goal,
                bridge,
                horizon,
                mcp_store,
                cancel_flag,
                out_sink,
            );
            if cancel_flag.load(Ordering::SeqCst) {
                InTurnOutcome::ExitTurn
            } else {
                InTurnOutcome::Continue
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_mcp_command(
    cmd: McpEngineCommand,
    exec: &mut SessionExecutors,
    session_id: &str,
    proactive_counter: &mut u64,
    user_text: &str,
    steering_goal: &mut Option<String>,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    cancel_flag: &Arc<AtomicBool>,
    out_sink: &SessionOutSink,
) {
    match cmd {
        McpEngineCommand::ScenarioConfigured {
            session_id: target_opt,
            scenario,
        } if target_opt.as_deref().is_none_or(|s| s == session_id) => {
            out_sink.send_json(json!({
                "type": "scenario_configured",
                "agent_name": scenario.agent_name,
                "routing_mode": scenario.routing_mode,
                "pinned_facts_count": scenario.pinned_facts.len(),
            }));
            if let Err(e) = exec.set_scenario(scenario) {
                warn!(error = %e, "Failed to update session scenario");
            }
        }
        McpEngineCommand::VoiceConfigured {
            session_id: target_opt,
            voice_config,
        } if target_opt.as_deref().is_none_or(|s| s == session_id) => {
            if let Err(e) = exec.apply_voice_config(&voice_config) {
                warn!(error = %e, "Failed to apply session voice config");
            }
            out_sink.send_json(json!({
                "type": "voice_configured",
                "voice_id": voice_config.voice_id,
                "voice_label": voice_config.voice_label,
                "voice_ref_source": voice_config.voice_ref_source,
                "pronunciations_count": voice_config.pronunciations.len(),
            }));
        }
        McpEngineCommand::ProactiveSay { request } if request.session_id == session_id => {
            speak_proactive_utterance(
                exec,
                session_id,
                proactive_counter,
                &request.text,
                request.interrupt_if_speaking,
                bridge,
                horizon,
                mcp_store,
                cancel_flag,
                out_sink,
            );
        }
        McpEngineCommand::DialogueSteered {
            session_id: sid,
            guidance,
        } if sid == session_id => {
            *steering_goal = Some(guidance);
        }
        McpEngineCommand::SpeechInterrupted {
            session_id: sid, ..
        } if sid == session_id => {
            cancel_flag.store(true, Ordering::SeqCst);
            if let Ok(mut b) = bridge.lock() {
                b.clear_on_barge_in();
            }
            out_sink.flush_barge_in();
            if let Ok(mut h) = horizon.lock() {
                h.revision.cancel_uncommitted_on_barge_in();
                mcp_store.sync_revision_controller(session_id, h.revision.clone());
            }
        }
        McpEngineCommand::ContextInjected {
            injection,
            outcome: _,
        } if injection.session_id == session_id => {
            apply_live_context_revision(
                injection,
                exec,
                session_id,
                user_text,
                bridge,
                horizon,
                mcp_store,
                cancel_flag,
                out_sink,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_live_context_revision(
    injection: ContextInjection,
    exec: &mut SessionExecutors,
    session_id: &str,
    user_text: &str,
    bridge: &Arc<Mutex<FullDuplexAudioBridge>>,
    horizon: &Arc<Mutex<SharedTurnHorizon>>,
    mcp_store: &Arc<McpSessionStore>,
    _cancel_flag: &Arc<AtomicBool>,
    out_sink: &SessionOutSink,
) {
    if let Ok(mut b) = bridge.lock() {
        b.discard_uncommitted_for_revision();
    }

    let is_silent = injection.is_silent_dismissal();

    let rev_inputs = {
        let Ok(mut h) = horizon.lock() else {
            return;
        };
        match h.revision.apply_context_injection(injection.clone(), unix_now_ms()) {
            Ok(InjectionOutcome::Accepted {
                committed_prefix, ..
            }) => Some((committed_prefix, h.revision.active_facts().to_vec())),
            Ok(InjectionOutcome::DuplicateIgnored) => Some((
                h.revision.committed_transcript(),
                h.revision.active_facts().to_vec(),
            )),
            _ => None,
        }
    };

    let Some((committed_prefix, facts)) = rev_inputs else {
        return;
    };

    // Explicit silent dismissal (e.g. ambient side-speech to someone else in the room):
    // NEVER invoke `exec.plan_revised` with empty facts (which previously blurted
    // `"No verified update arrived yet."` aloud)! Complete the turn in 0 ms silence.
    if is_silent {
        if let Ok(h) = horizon.lock() {
            mcp_store.sync_revision_controller(session_id, h.revision.clone());
            out_sink.send_json(json!({
                "type": "mcp_injection",
                "revision_id": injection.revision_id,
                "silent": true,
                "facts": [],
                "response_text": "",
                "plan": h.revision.snapshot()
            }));
        }
        mcp_store.publish_event(
            session_id,
            "context.applied",
            json!({
                "turn_id": injection.turn_id,
                "revision_id": injection.revision_id,
                "silent": true
            }),
        );
        return;
    }

    let hold_ended_cleanly = {
        let p = committed_prefix.trim();
        p.is_empty() || p.ends_with(['.', '!', '?'])
    };
    let revised_clauses = if let Some(resp_text) = injection
        .response_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && (hold_ended_cleanly || injection.facts.is_empty()))
    {
        let direct = qv_llm::split_into_spoken_clauses(resp_text);
        if direct.is_empty() {
            vec![resp_text.to_string()]
        } else {
            direct
        }
    } else {
        let guidance = injection
            .guidance
            .as_deref()
            .or(Some("Continue naturally right after the already spoken words."));
        match exec.plan_revised(user_text, &committed_prefix, &facts, guidance) {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, "Gemma revised continuation failed");
                return;
            }
        }
    };

    if let Ok(mut h) = horizon.lock() {
        for c in revised_clauses {
            h.revision.push_planned_clause(c);
        }
        mcp_store.sync_revision_controller(session_id, h.revision.clone());
        out_sink.send_json(json!({
            "type": "mcp_injection",
            "revision_id": injection.revision_id,
            "facts": injection.facts,
            "response_text": injection.response_text,
            "plan": h.revision.snapshot()
        }));
    }
    mcp_store.publish_event(
        session_id,
        "context.applied",
        json!({
            "turn_id": injection.turn_id,
            "revision_id": injection.revision_id
        }),
    );
}
