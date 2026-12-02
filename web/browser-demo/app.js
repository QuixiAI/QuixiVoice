const els = {
  badge: document.getElementById("conn-badge"),
  specBadge: document.getElementById("spec-badge"),
  mode: document.getElementById("transport-mode"),
  livekitFields: document.getElementById("livekit-fields"),
  url: document.getElementById("lk-url"),
  room: document.getElementById("lk-room"),
  token: document.getElementById("lk-token"),
  connect: document.getElementById("btn-connect"),
  mute: document.getElementById("btn-mute"),
  barge: document.getElementById("btn-barge"),
  disconnect: document.getElementById("btn-disconnect"),
  softSec: document.getElementById("num-soft-sec"),
  hardSec: document.getElementById("num-hard-sec"),
  mcpDelay: document.getElementById("num-mcp-delay"),
  applyPolicy: document.getElementById("btn-apply-policy"),
  utterance: document.getElementById("txt-utterance"),
  mcpResponse: document.getElementById("txt-mcp-response"),
  sendText: document.getElementById("btn-send-text"),
  injectMcp: document.getElementById("btn-inject-mcp"),
  engineMode: document.getElementById("engine-mode"),
  micStatus: document.getElementById("mic-status"),
  ttfaReadout: document.getElementById("ttfa-readout"),
  specReadout: document.getElementById("spec-readout"),
  asrTranscript: document.getElementById("asr-transcript"),
  zoneCommitted: document.getElementById("zone-committed-text"),
  zoneBuffered: document.getElementById("zone-buffered-text"),
  zonePlanned: document.getElementById("zone-planned-text"),
  audioMount: document.getElementById("remote-audio-mount"),
  log: document.getElementById("event-log"),
};

// Inline lock-free 48 kHz AudioWorkletProcessor for Direct WebSocket mode (capture + ring-buffer playback)
const DUPLEX_WORKLET_CODE = `
class QuixiVoiceDuplexProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capCapacity = 960; // 20 ms @ 48 kHz
    this.capBuf = new Int16Array(this.capCapacity);
    this.capIdx = 0;

    this.ringSize = 48000 * 12; // 12 seconds @ 48 kHz
    this.ring = new Float32Array(this.ringSize);
    this.readPos = 0;
    this.writePos = 0;
    this.count = 0;
    this.muted = false;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "pcm16" && msg.buffer) {
        const s16 = new Int16Array(msg.buffer);
        for (let i = 0; i < s16.length; i++) {
          if (this.count < this.ringSize) {
            this.ring[this.writePos] = s16[i] / 32768.0;
            this.writePos = (this.writePos + 1) % this.ringSize;
            this.count++;
          }
        }
      } else if (msg.type === "flush") {
        this.readPos = 0;
        this.writePos = 0;
        this.count = 0;
      } else if (msg.type === "mute") {
        this.muted = Boolean(msg.muted);
      }
    };
  }

  process(inputs, outputs) {
    const input = inputs[0];
    if (!this.muted && input && input[0] && input[0].length > 0) {
      const ch = input[0];
      for (let i = 0; i < ch.length; i++) {
        const clamped = Math.max(-1, Math.min(1, ch[i]));
        this.capBuf[this.capIdx++] = Math.round(clamped * 32767);
        if (this.capIdx >= this.capCapacity) {
          const chunk = this.capBuf.slice(0);
          this.port.postMessage({ type: "mic_pcm16", buffer: chunk.buffer }, [chunk.buffer]);
          this.capIdx = 0;
        }
      }
    }

    const output = outputs[0];
    if (output && output[0]) {
      const outCh = output[0];
      for (let i = 0; i < outCh.length; i++) {
        if (this.count > 0) {
          outCh[i] = this.ring[this.readPos];
          this.readPos = (this.readPos + 1) % this.ringSize;
          this.count--;
        } else {
          outCh[i] = 0.0;
        }
      }
    }
    return true;
  }
}
registerProcessor("quixivoice-duplex-processor", QuixiVoiceDuplexProcessor);
`;

let activeWs = null;
let activePc = null;
let activeDc = null;
let activeRoom = null;
let audioCtx = null;
let workletNode = null;
let workletUrl = null;
let mediaStream = null;
let micMuted = false;
let activeSessionId = "session_001";
let userDesiredConnected = false;
let userCustomizedPolicy = false;
let reconnectTimer = null;
let reconnectInFlight = false;

function logLine(msg) {
  const ts = new Date().toISOString().slice(11, 23);
  els.log.textContent += `[${ts}] ${msg}\n`;
  els.log.scrollTop = els.log.scrollHeight;
}

function getPolicyMs() {
  const softSec = Math.max(0.5, Number(els.softSec.value) || 8);
  const hardSec = Math.max(softSec + 0.5, Number(els.hardSec.value) || 15);
  return {
    soft_timeout_ms: Math.round(softSec * 1000),
    hard_timeout_ms: Math.round(hardSec * 1000),
  };
}

function updateSpeculationUi(stateRaw, softMs, hardMs, elapsedMs) {
  const state = String(stateRaw || "IDLE").toUpperCase();
  els.specBadge.textContent = `SPEC: ${state}`;
  let cls = "badge ";
  if (state === "SPECULATING") cls += "badge-speculating";
  else if (state === "WINDING_DOWN") cls += "badge-winding";
  else if (state === "HYDRATED" || state === "COMPLETE") cls += "badge-live";
  else if (state === "TIMED_OUT" || state === "INTERRUPTED") cls += "badge-warn";
  else cls += "badge-idle";
  els.specBadge.className = cls;

  const sSec = ((softMs || getPolicyMs().soft_timeout_ms) / 1000).toFixed(1);
  const hSec = ((hardMs || getPolicyMs().hard_timeout_ms) / 1000).toFixed(1);
  const elPart = typeof elapsedMs === "number" ? ` · t=${(elapsedMs / 1000).toFixed(2)}s` : "";
  els.specReadout.textContent = `${state} (soft=${sSec}s, hard=${hSec}s${elPart})`;
}

function updateHorizonUi(plan) {
  if (!plan) return;
  const fmt = (arr) => (arr && arr.length ? arr.map((c) => c.text).join(" ") : "—");
  els.zoneCommitted.textContent = fmt(plan.committed);
  els.zoneBuffered.textContent = fmt(plan.buffered);
  els.zonePlanned.textContent = fmt(plan.planned);
}

function flushBrowserPlayback() {
  if (workletNode) {
    workletNode.port.postMessage({ type: "flush" });
  }
}

function sendControlJson(payload) {
  const raw = JSON.stringify(payload);
  if (activeDc && activeDc.readyState === "open") {
    activeDc.send(raw);
    return true;
  }
  if (activeWs && activeWs.readyState === WebSocket.OPEN) {
    activeWs.send(raw);
    return true;
  }
  return false;
}

function handleServerTelemetry(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "session_ready") {
    activeSessionId = msg.session_id;
    els.engineMode.textContent = msg.mode;
    if (!userCustomizedPolicy) {
      if (msg.soft_timeout_ms) els.softSec.value = (msg.soft_timeout_ms / 1000).toString();
      if (msg.hard_timeout_ms) els.hardSec.value = (msg.hard_timeout_ms / 1000).toString();
    }
    updateSpeculationUi("IDLE", msg.soft_timeout_ms, msg.hard_timeout_ms);
    logLine(
      `Session "${msg.session_id}" active (${msg.mode}, agent="${msg.agent_name || "QuixiVoice"}", route=${msg.routing_mode || "auto"}, soft=${(msg.soft_timeout_ms || 10000) / 1000}s, hard=${(msg.hard_timeout_ms || 45000) / 1000}s)`
    );
  } else if (msg.type === "turn_routed") {
    const routeTag = String(msg.route || "hold").toUpperCase();
    const spoken = (msg.clauses || []).join(" ");
    if (msg.route === "silent_hold") {
      logLine(`Route [${routeTag}] (${msg.turn_id}): passed silently straight to MCP agent`);
    } else {
      logLine(`Gemma Route [${routeTag}] (${msg.turn_id}): "${spoken}"`);
    }
  } else if (msg.type === "scenario_configured") {
    logLine(
      `MCP scenario.configure -> agent="${msg.agent_name}", routing=${msg.routing_mode}, pinned_facts=${msg.pinned_facts_count || 0}`
    );
  } else if (msg.type === "voice_configured") {
    const label = msg.voice_label || msg.voice_id || "custom";
    const srcPart = msg.voice_ref_source ? ` [ref=${msg.voice_ref_source}]` : "";
    logLine(
      `MCP voice.configure -> voice="${label}"${srcPart}, pronunciations=${msg.pronunciations_count || 0}`
    );
  } else if (msg.type === "turn_taking_configured") {
    const tt = msg.turn_taking || {};
    logLine(
      `MCP turn_taking.configure -> silence=${tt.turn_end_silence_ms}ms, barge_in=${tt.barge_in_mode}`
    );
  } else if (msg.type === "proactive_speech") {
    if (msg.plan) updateHorizonUi(msg.plan);
    logLine(`MCP speech.say -> "${msg.text}"`);
  } else if (msg.type === "vad") {
    logLine(`VAD: ${msg.event}${msg.floor ? ` [floor=${msg.floor}]` : ""}`);
  } else if (msg.type === "asr_partial") {
    els.asrTranscript.textContent = msg.text;
  } else if (msg.type === "asr_final") {
    els.asrTranscript.textContent = msg.text;
    logLine(`User (${msg.turn_id}): "${msg.text}"`);
  } else if (msg.type === "ttfa_telemetry") {
    els.ttfaReadout.textContent = `${msg.ttfa_ms.toFixed(1)} ms (${msg.turn_id})`;
    logLine(`Sub-500ms TTFA (${msg.turn_id}): first audio chunk queued in ${msg.ttfa_ms.toFixed(1)} ms`);
  } else if (msg.type === "speculation_state") {
    const uiState = msg.turn_id ? msg.state : "IDLE";
    updateSpeculationUi(uiState, msg.soft_timeout_ms, msg.hard_timeout_ms, msg.elapsed_ms);
    if (msg.turn_id) {
      logLine(
        `Speculation -> ${msg.state}${typeof msg.elapsed_ms === "number" ? ` @ ${msg.elapsed_ms} ms` : ""}${msg.reason ? ` (${msg.reason})` : ""}`
      );
    }
  } else if (msg.type === "speech_plan") {
    updateHorizonUi(msg.plan);
  } else if (msg.type === "mcp_injection") {
    updateHorizonUi(msg.plan);
    if (msg.silent) {
      logLine(`MCP context.inject (rev #${msg.revision_id}): dismissed turn silently`);
    } else {
      const summary =
        msg.response_text || (msg.facts || []).map((f) => f.text).join("; ");
      logLine(`MCP context.inject bridged (rev #${msg.revision_id}): "${summary}"`);
    }
  } else if (msg.type === "barge_in") {
    flushBrowserPlayback();
    logLine(`Barge-in yield (${msg.source}) — flushed speaker queue`);
  } else if (msg.type === "error") {
    logLine(`Engine error: ${msg.message}`);
  }
}

function setConnectedUi(connected) {
  els.connect.disabled = connected;
  els.mute.disabled = !connected;
  els.barge.disabled = !connected;
  els.disconnect.disabled = !connected;
  els.applyPolicy.disabled = !connected;
  els.sendText.disabled = !connected;
  els.injectMcp.disabled = !connected;
  els.badge.textContent = connected ? "Connected" : "Disconnected";
  els.badge.className = `badge ${connected ? "badge-live" : "badge-idle"}`;
  if (!connected) {
    els.micStatus.textContent = "Inactive";
    updateSpeculationUi("IDLE");
    els.audioMount.replaceChildren();
  }
}

function syncTransportFields() {
  const isLk = els.mode.value === "livekit";
  els.livekitFields.classList.toggle("hidden", !isLk);
}

els.mode.addEventListener("change", syncTransportFields);

async function hydrateConfig() {
  try {
    const res = await fetch("/api/client-config");
    if (!res.ok) return;
    const cfg = await res.json();
    if (cfg.livekit_url) els.url.value = cfg.livekit_url;
    if (cfg.room_name) els.room.value = cfg.room_name;
    if (cfg.engine_mode) els.engineMode.textContent = cfg.engine_mode;
    if (cfg.soft_timeout_ms) els.softSec.value = (cfg.soft_timeout_ms / 1000).toString();
    if (cfg.hard_timeout_ms) els.hardSec.value = (cfg.hard_timeout_ms / 1000).toString();
    updateSpeculationUi("IDLE", cfg.soft_timeout_ms, cfg.hard_timeout_ms);
    logLine(
      `Server ready (engine=${cfg.engine_mode || "ready"}, MCP=${cfg.mcp_endpoint || "127.0.0.1:17887"})`
    );
  } catch (err) {
    logLine(`Config fetch skipped: ${err.message}`);
  }
}

async function acquireMicrophone48k() {
  if (
    mediaStream &&
    mediaStream.getAudioTracks().some((t) => t.readyState === "live")
  ) {
    return true;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: true,
        channelCount: 1,
        sampleRate: 48000,
      },
    });
    return true;
  } catch (micErr) {
    logLine(`Mic permission unavailable (${micErr.message}); connected in text-utterance + speaker mode.`);
    mediaStream = null;
    return false;
  }
}

function waitForIceGatheringComplete(pc, timeoutMs = 1200) {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pc.removeEventListener("icegatheringstatechange", onState);
      resolve();
    }, timeoutMs);
    function onState() {
      if (pc.iceGatheringState === "complete") {
        clearTimeout(timer);
        pc.removeEventListener("icegatheringstatechange", onState);
        resolve();
      }
    }
    pc.addEventListener("icegatheringstatechange", onState);
  });
}

async function connectDirectWebRtc() {
  const hasMic = await acquireMicrophone48k();
  const pc = new RTCPeerConnection({ iceServers: [] });
  activePc = pc;

  if (hasMic && mediaStream) {
    // Upmix mono AEC mic (`ch0`) to identical 2-channel (`L = R = ch0`) WebAudio track so
    // Chromium's WebRTC `AudioEncoderOpusImpl` uses `ApplicationMode::kAudio` (48 kHz Fullband
    // CELT `TOC = 0xFC`, 1.000x unity gain) instead of `kVoip` SILK/Hybrid (`TOC = 0x78`).
    audioCtx = new AudioContext({ sampleRate: 48000 });
    await audioCtx.resume();
    const micSrc = audioCtx.createMediaStreamSource(mediaStream);
    const merger = audioCtx.createChannelMerger(2);
    const stereoDest = audioCtx.createMediaStreamDestination();
    micSrc.connect(merger, 0, 0);
    micSrc.connect(merger, 0, 1);
    merger.connect(stereoDest);
    for (const track of stereoDest.stream.getAudioTracks()) {
      const sender = pc.addTrack(track, stereoDest.stream);
      try {
        const params = sender.getParameters();
        if (params.encodings && params.encodings.length > 0) {
          params.encodings[0].maxBitrate = 128000;
          await sender.setParameters(params);
        }
      } catch (_e) {
        // Browser may defer setParameters until negotiation completes; SDP fmtp also sets 128k
      }
    }
    els.micStatus.textContent = "WebRTC CELT 48 kHz (AEC)";
  } else {
    pc.addTransceiver("audio", { direction: "sendrecv" });
    els.micStatus.textContent = "WebRTC Opus Speaker-Only";
  }

  pc.ontrack = (ev) => {
    const audioEl = document.createElement("audio");
    audioEl.autoplay = true;
    audioEl.playsInline = true;
    audioEl.srcObject = ev.streams[0] || new MediaStream([ev.track]);
    els.audioMount.replaceChildren(audioEl);
    logLine("Subscribed to pure-Rust str0m + mousiki 48 kHz Opus audio track.");
  };

  const dc = pc.createDataChannel("quixivoice-events");
  activeDc = dc;
  dc.onopen = () => {
    if (userCustomizedPolicy) {
      const policy = getPolicyMs();
      dc.send(JSON.stringify({ type: "configure_speculation", ...policy }));
    }
  };
  dc.onmessage = (ev) => {
    try {
      handleServerTelemetry(JSON.parse(ev.data));
    } catch (_e) {
      // Ignore malformed DataChannel text
    }
  };

  dc.onclose = () => {
    if (activePc === pc && userDesiredConnected) {
      logLine("WebRTC DataChannel closed (server restarting?) — auto-reconnecting...");
      cleanupSession(false);
      setConnectedUi(false);
      scheduleAutoReconnect(450);
    }
  };

  pc.onconnectionstatechange = () => {
    if (
      pc.connectionState === "disconnected" ||
      pc.connectionState === "failed" ||
      pc.connectionState === "closed"
    ) {
      logLine(`Direct WebRTC peer ${pc.connectionState}.`);
      const shouldRetry = userDesiredConnected;
      cleanupSession(!shouldRetry);
      setConnectedUi(false);
      if (shouldRetry) {
        scheduleAutoReconnect(500);
      }
    }
  };

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  await waitForIceGatheringComplete(pc);

  const sessionName = els.room.value.trim() || "session_001";
  const res = await fetch("/api/webrtc/offer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionName,
      sdp: pc.localDescription.sdp,
    }),
  });
  const ansJson = await res.json();
  if (!res.ok) {
    throw new Error(ansJson.error || `HTTP ${res.status}`);
  }
  activeSessionId = ansJson.session_id || sessionName;
  await pc.setRemoteDescription({ type: "answer", sdp: ansJson.sdp });

  micMuted = false;
  els.mute.textContent = "Mute Mic";
  setConnectedUi(true);
  logLine(`Direct WebRTC DTLS-SRTP established (UDP ${ansJson.udp_port})`);
}

async function connectDirectWebSocketWorklet() {
  audioCtx = new AudioContext({ sampleRate: 48000 });
  await audioCtx.resume();

  const blob = new Blob([DUPLEX_WORKLET_CODE], { type: "application/javascript" });
  workletUrl = URL.createObjectURL(blob);
  await audioCtx.audioWorklet.addModule(workletUrl);

  workletNode = new AudioWorkletNode(audioCtx, "quixivoice-duplex-processor", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
  });
  workletNode.connect(audioCtx.destination);

  const hasMic = await acquireMicrophone48k();
  if (hasMic && mediaStream) {
    const src = audioCtx.createMediaStreamSource(mediaStream);
    src.connect(workletNode);
    els.micStatus.textContent = `AudioWorklet (${audioCtx.sampleRate} Hz, AEC + NS)`;
  } else {
    els.micStatus.textContent = "AudioWorklet Speaker-Only";
  }

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const sessionName = encodeURIComponent(els.room.value.trim() || "session_001");
  const ws = new WebSocket(`${proto}//${location.host}/ws/audio?session_id=${sessionName}`);
  ws.binaryType = "arraybuffer";

  workletNode.port.onmessage = (ev) => {
    if (
      ev.data &&
      ev.data.type === "mic_pcm16" &&
      activeWs &&
      activeWs.readyState === WebSocket.OPEN &&
      !micMuted
    ) {
      activeWs.send(ev.data.buffer);
    }
  };

  ws.onopen = () => {
    activeWs = ws;
    micMuted = false;
    els.mute.textContent = "Mute Mic";
    setConnectedUi(true);
    ws.send(JSON.stringify({ type: "config", sample_rate: audioCtx.sampleRate }));
    if (userCustomizedPolicy) {
      ws.send(JSON.stringify({ type: "configure_speculation", ...getPolicyMs() }));
    }
  };

  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      if (workletNode) {
        workletNode.port.postMessage({ type: "pcm16", buffer: ev.data }, [ev.data]);
      }
      return;
    }
    try {
      handleServerTelemetry(JSON.parse(ev.data));
    } catch (_e) {
      // Ignore malformed JSON frame
    }
  };

  ws.onclose = () => {
    logLine("Disconnected from QuixiVoice AudioWorklet socket.");
    const shouldRetry = userDesiredConnected;
    cleanupSession(!shouldRetry);
    setConnectedUi(false);
    if (shouldRetry) {
      scheduleAutoReconnect(500);
    }
  };
}

async function connectLiveKit() {
  const { Room, RoomEvent, Track } = await import("livekit-client");
  const wsUrl = els.url.value.trim();
  let token = els.token.value.trim();
  if (!token) {
    const tokRes = await fetch("/api/dev-token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ room_name: els.room.value.trim() || "quixivoice-demo" }),
    });
    const tokJson = await tokRes.json();
    token = tokJson.token;
    logLine(`Minted dev JWT for identity "${tokJson.identity}"`);
  }

  const room = new Room({
    adaptiveStream: false,
    dynacast: false,
    audioCaptureDefaults: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });

  room.on(RoomEvent.TrackSubscribed, (track, _pub, participant) => {
    if (track.kind === Track.Kind.Audio) {
      const el = track.attach();
      els.audioMount.appendChild(el);
      logLine(`Subscribed to LiveKit audio track from ${participant.identity}`);
    }
  });

  room.on(RoomEvent.Disconnected, () => {
    logLine("Disconnected from LiveKit room.");
    activeRoom = null;
    setConnectedUi(false);
  });

  await room.connect(wsUrl, token);
  await room.localParticipant.setMicrophoneEnabled(true);
  activeRoom = room;
  activeSessionId = room.name || els.room.value.trim() || "quixivoice-demo";
  micMuted = false;
  els.micStatus.textContent = "LiveKit WebRTC SFU (AEC + NS)";
  setConnectedUi(true);
  logLine(`Joined LiveKit room "${room.name}"`);
}

function cleanupSession(stopMic = true) {
  flushBrowserPlayback();
  if (workletNode) {
    workletNode.disconnect();
    workletNode = null;
  }
  if (workletUrl) {
    URL.revokeObjectURL(workletUrl);
    workletUrl = null;
  }
  if (activeDc) {
    activeDc.onclose = null;
    try {
      activeDc.close();
    } catch (_e) {}
    activeDc = null;
  }
  if (activePc) {
    activePc.onconnectionstatechange = null;
    try {
      activePc.close();
    } catch (_e) {}
    activePc = null;
  }
  if (stopMic && mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }
  activeWs = null;
}

async function connectSelectedTransport() {
  if (els.mode.value === "livekit") {
    try {
      await connectLiveKit();
    } catch (lkErr) {
      logLine(
        `External LiveKit SFU unavailable at ${els.url.value.trim()} (${lkErr.message}) — auto-switching to built-in Direct WebRTC Opus...`
      );
      els.mode.value = "direct-webrtc";
      syncTransportFields();
      await connectDirectWebRtc();
    }
  } else if (els.mode.value === "direct-ws") {
    await connectDirectWebSocketWorklet();
  } else {
    await connectDirectWebRtc();
  }
  if (mediaStream && micMuted) {
    mediaStream.getAudioTracks().forEach((t) => {
      t.enabled = false;
    });
    els.mute.textContent = "Unmute Mic";
    els.micStatus.textContent = "Muted";
  }
}

function scheduleAutoReconnect(delayMs = 500) {
  if (!userDesiredConnected || reconnectTimer) return;
  els.badge.textContent = "Reconnecting...";
  els.badge.className = "badge badge-idle";
  reconnectTimer = setTimeout(async () => {
    reconnectTimer = null;
    if (!userDesiredConnected || reconnectInFlight || activePc || activeWs || activeRoom) {
      return;
    }
    reconnectInFlight = true;
    try {
      await connectSelectedTransport();
      logLine("Auto-reconnected voice session after server restart.");
    } catch (_err) {
      cleanupSession(false);
      if (userDesiredConnected) {
        scheduleAutoReconnect(Math.min(1500, delayMs + 250));
      }
    } finally {
      reconnectInFlight = false;
    }
  }, delayMs);
}

els.connect.addEventListener("click", async () => {
  userDesiredConnected = true;
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  try {
    await connectSelectedTransport();
  } catch (err) {
    logLine(`Connection error: ${err.message}`);
    cleanupSession(false);
    setConnectedUi(false);
    scheduleAutoReconnect(800);
  }
});

els.mute.addEventListener("click", async () => {
  micMuted = !micMuted;
  if (activeRoom) {
    await activeRoom.localParticipant.setMicrophoneEnabled(!micMuted);
  }
  if (mediaStream) {
    mediaStream.getAudioTracks().forEach((t) => {
      t.enabled = !micMuted;
    });
  }
  if (workletNode) {
    workletNode.port.postMessage({ type: "mute", muted: micMuted });
  }
  els.mute.textContent = micMuted ? "Unmute Mic" : "Mute Mic";
  els.micStatus.textContent = micMuted ? "Muted" : "Streaming (48 kHz AEC + NS)";
});

els.barge.addEventListener("click", () => {
  flushBrowserPlayback();
  sendControlJson({ type: "barge_in" });
});

els.applyPolicy.addEventListener("click", () => {
  userCustomizedPolicy = true;
  const policy = getPolicyMs();
  if (sendControlJson({ type: "configure_speculation", ...policy })) {
    logLine(
      `Updated session speculation policy: soft=${(policy.soft_timeout_ms / 1000).toFixed(1)}s, hard=${(policy.hard_timeout_ms / 1000).toFixed(1)}s`
    );
  }
});

els.sendText.addEventListener("click", () => {
  const text = els.utterance.value.trim();
  if (!text) return;
  flushBrowserPlayback();
  const policy = getPolicyMs();
  sendControlJson({ type: "text_utterance", text, ...policy });
  logLine(`Dispatched utterance without MCP lookup (testing Gemma time-filling -> ${policy.soft_timeout_ms / 1000}s / ${policy.hard_timeout_ms / 1000}s)...`);
});

els.injectMcp.addEventListener("click", async () => {
  const text = els.utterance.value.trim();
  const policy = getPolicyMs();
  if (text) {
    flushBrowserPlayback();
    sendControlJson({ type: "text_utterance", text, ...policy });
  }
  const delayMs = Math.max(50, Number(els.mcpDelay.value) || 650);
  const mcpText = els.mcpResponse.value.trim();
  const res = await fetch("/api/simulate-mcp-inject", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: activeSessionId,
      delay_ms: delayMs,
      fact: mcpText || undefined,
      response_text: mcpText || undefined,
    }),
  });
  const data = await res.json();
  logLine(`Scheduled delayed MCP context.inject in ${data.delay_ms} ms...`);
});

els.disconnect.addEventListener("click", async () => {
  userDesiredConnected = false;
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (activeWs) {
    activeWs.onclose = null;
    activeWs.close();
  }
  if (activePc) {
    cleanupSession(true);
    setConnectedUi(false);
  } else {
    cleanupSession(true);
    setConnectedUi(false);
  }
  if (activeRoom) {
    await activeRoom.disconnect();
  }
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.getRegistrations().then((regs) => {
    for (const r of regs) {
      r.unregister();
    }
  });
}

syncTransportFields();
hydrateConfig();
