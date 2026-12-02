pub mod livekit_worker;
pub mod opus_codec;
pub mod webrtc_direct;

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

pub use livekit_worker::{
    LiveKitSignalEvent, LiveKitWorkerHandle, build_livekit_rtc_ws_url, spawn_livekit_room_worker,
};
pub use opus_codec::OpusCodec48k;
pub use webrtc_direct::{
    WebRtcAnswerResponse, WebRtcEgressCmd, WebRtcOfferRequest, WebRtcPeerEvent, WebRtcPeerHandle,
    accept_webrtc_offer,
};

use qv_audio::{AsrChunkPreset, StreamingResampler, crossfade_clauses};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

pub const WEBRTC_SAMPLE_RATE_HZ: u32 = 48_000;
pub const WEBRTC_FRAME_SAMPLES_20MS: usize = 960; // 20 ms @ 48 kHz
pub const REVISION_CROSSFADE_SAMPLES_48K: usize = 864; // 18 ms @ 48 kHz

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveKitTransportConfig {
    pub url: String,
    pub room_name: String,
    pub participant_identity: String,
    /// LiveKit API key (`devkey` by default for `livekit-server --dev`).
    pub api_key: String,
    /// LiveKit API secret (`secret` by default for `livekit-server --dev`).
    pub api_secret: String,
    pub token_ttl_secs: u64,
}

impl Default for LiveKitTransportConfig {
    fn default() -> Self {
        Self {
            url: "ws://127.0.0.1:7880".to_string(),
            room_name: "quixivoice-demo".to_string(),
            participant_identity: "quixivoice-engine".to_string(),
            api_key: "devkey".to_string(),
            api_secret: "secret".to_string(),
            token_ttl_secs: 86_400,
        }
    }
}

impl LiveKitTransportConfig {
    pub fn mint_participant_token(&self, identity: &str) -> String {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        mint_livekit_jwt_at(
            &self.api_key,
            &self.api_secret,
            identity,
            &self.room_name,
            now_secs,
            self.token_ttl_secs,
        )
    }
}

/// Pure-Rust HS256 JWT minter compatible with LiveKit Server room grants (`video.roomJoin`).
pub fn mint_livekit_jwt_at(
    api_key: &str,
    api_secret: &str,
    identity: &str,
    room_name: &str,
    now_secs: u64,
    ttl_secs: u64,
) -> String {
    let header = json!({
        "alg": "HS256",
        "typ": "JWT"
    });
    let claims = json!({
        "iss": api_key,
        "sub": identity,
        "name": identity,
        "nbf": now_secs,
        "iat": now_secs,
        "exp": now_secs.saturating_add(ttl_secs),
        "video": {
            "roomJoin": true,
            "room": room_name,
            "canPublish": true,
            "canSubscribe": true,
            "canPublishData": true
        }
    });

    let h_b64 = base64url_encode(header.to_string().as_bytes());
    let c_b64 = base64url_encode(claims.to_string().as_bytes());
    let signing_input = format!("{h_b64}.{c_b64}");
    let sig = hmac_sha256(api_secret.as_bytes(), signing_input.as_bytes());
    let s_b64 = base64url_encode(&sig);
    format!("{signing_input}.{s_b64}")
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = Sha256::digest(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

fn base64url_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let b0 = data[i] as u32;
        let b1 = data[i + 1] as u32;
        let b2 = data[i + 2] as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(triple & 0x3f) as usize] as char);
        i += 3;
    }
    match data.len() - i {
        1 => {
            let b0 = data[i] as u32;
            out.push(TABLE[((b0 >> 2) & 0x3f) as usize] as char);
            out.push(TABLE[((b0 << 4) & 0x3f) as usize] as char);
        }
        2 => {
            let b0 = data[i] as u32;
            let b1 = data[i + 1] as u32;
            let pair = (b0 << 8) | b1;
            out.push(TABLE[((pair >> 10) & 0x3f) as usize] as char);
            out.push(TABLE[((pair >> 4) & 0x3f) as usize] as char);
            out.push(TABLE[((pair << 2) & 0x3f) as usize] as char);
        }
        _ => {}
    }
    out
}

#[derive(Debug)]
struct QueuedClauseAudio {
    clause_id: u64,
    samples_48k: Vec<f32>,
    cursor: usize,
    announced_commit: bool,
}

#[derive(Debug, Clone)]
pub struct EmittedFrame48k {
    /// Set on the first 20 ms frame of a clause crossing the playback emission frontier (`Committed`).
    pub newly_committed_clause_id: Option<u64>,
    pub samples: Vec<f32>, // length == 960 (20 ms @ 48 kHz)
}

/// Bidirectional WebRTC / browser audio bridge managing:
/// - `48 kHz -> 16 kHz` ingress resampling + exact `80/160/320 ms` chunk framing for VAD & ASR
/// - `44.1 kHz -> 48 kHz` egress resampling + `20 ms` (`960`-sample) frame pacing
/// - 18 ms (`864`-sample) equal-power crossfade across mid-utterance revision splices
/// - Sub-frame (`< 20 ms`) barge-in & MCP interrupt cancellation
pub struct FullDuplexAudioBridge {
    chunk_preset: AsrChunkPreset,
    ingress_resampler: StreamingResampler,
    ingress_sr: u32,
    ingress_16k_fifo: VecDeque<f32>,
    egress_resampler: StreamingResampler,
    egress_queue: VecDeque<QueuedClauseAudio>,
    last_emitted_tail_48k: Vec<f32>,
    pending_revision_crossfade: bool,
    emitted_samples_48k: u64,
    last_announced_clause_id: Option<u64>,
}

impl FullDuplexAudioBridge {
    pub fn new(chunk_preset: AsrChunkPreset) -> Self {
        Self {
            chunk_preset,
            ingress_resampler: StreamingResampler::webrtc_to_asr(),
            ingress_sr: WEBRTC_SAMPLE_RATE_HZ,
            ingress_16k_fifo: VecDeque::with_capacity(chunk_preset.samples_at_16khz() * 4),
            egress_resampler: StreamingResampler::ming_to_webrtc(),
            egress_queue: VecDeque::new(),
            last_emitted_tail_48k: Vec::with_capacity(REVISION_CROSSFADE_SAMPLES_48K),
            pending_revision_crossfade: false,
            emitted_samples_48k: 0,
            last_announced_clause_id: None,
        }
    }

    /// Pushes captured user PCM (`sample_rate_hz`, typically `48_000`) and drains any complete
    /// `16 kHz` ASR chunks (`80`, `160`, or `320 ms`).
    pub fn push_ingress_pcm(&mut self, sample_rate_hz: u32, pcm: &[f32]) -> Vec<Vec<f32>> {
        if pcm.is_empty() {
            return Vec::new();
        }
        if sample_rate_hz == 16_000 {
            self.ingress_16k_fifo.extend(pcm.iter().copied());
        } else {
            if self.ingress_sr != sample_rate_hz {
                self.ingress_resampler = StreamingResampler::new(sample_rate_hz, 16_000);
                self.ingress_sr = sample_rate_hz;
            }
            let resampled = self.ingress_resampler.process(pcm);
            self.ingress_16k_fifo.extend(resampled);
        }

        let target = self.chunk_preset.samples_at_16khz();
        let mut out = Vec::new();
        while self.ingress_16k_fifo.len() >= target {
            let chunk: Vec<f32> = self.ingress_16k_fifo.drain(..target).collect();
            out.push(chunk);
        }
        out
    }

    /// Enqueues a newly synthesized `44.1 kHz` Ming 3.0 TTS clause into the `48 kHz` egress queue.
    /// If `pending_revision_crossfade` was armed by [`Self::discard_uncommitted_for_revision`],
    /// applies an 18 ms equal-power crossfade with the tail of the previously emitted audio.
    pub fn enqueue_clause_44k(&mut self, clause_id: u64, pcm_44k: &[f32]) {
        if pcm_44k.is_empty() {
            return;
        }
        let mut pcm_48k = self.egress_resampler.process(pcm_44k);
        if self.pending_revision_crossfade && !self.last_emitted_tail_48k.is_empty() {
            let overlap = REVISION_CROSSFADE_SAMPLES_48K
                .min(self.last_emitted_tail_48k.len())
                .min(pcm_48k.len());
            if overlap > 0 {
                let tail_start = self.last_emitted_tail_48k.len() - overlap;
                let tail = &self.last_emitted_tail_48k[tail_start..];
                // Blend `tail` (already fading out at boundary) into `pcm_48k[..overlap]`
                let blended = crossfade_clauses(tail, &pcm_48k, overlap);
                pcm_48k = blended;
            }
            self.pending_revision_crossfade = false;
        }

        if let Some(back) = self.egress_queue.back_mut()
            && back.clause_id == clause_id
        {
            back.samples_48k.extend_from_slice(&pcm_48k);
            return;
        }

        let already_announced = self.last_announced_clause_id == Some(clause_id);
        self.egress_queue.push_back(QueuedClauseAudio {
            clause_id,
            samples_48k: pcm_48k,
            cursor: 0,
            announced_commit: already_announced,
        });
    }

    /// Discards all unstarted `Buffered` clauses in the egress queue while allowing any currently
    /// mid-emission `Committed` clause to finish cleanly up to its clause boundary, arming an
    /// 18 ms equal-power crossfade only if splicing directly onto an just-finished boundary.
    pub fn discard_uncommitted_for_revision(&mut self) -> usize {
        self.egress_resampler = StreamingResampler::ming_to_webrtc();
        if let Some(front) = self.egress_queue.front()
            && front.announced_commit
        {
            // Active clause will finish naturally to its own clause boundary; do NOT splice
            // stale mid-clause `last_emitted_tail_48k` onto the head of the next clause!
            self.pending_revision_crossfade = false;
            let dropped = self.egress_queue.len().saturating_sub(1);
            self.egress_queue.truncate(1);
            return dropped;
        }
        self.pending_revision_crossfade = !self.last_emitted_tail_48k.is_empty();
        let dropped = self.egress_queue.len();
        self.egress_queue.clear();
        dropped
    }

    /// Immediately halts all playback (including the active clause) on confirmed barge-in or
    /// MCP `speech.interrupt`, achieving `< 20 ms` server-side output yield.
    pub fn clear_on_barge_in(&mut self) -> usize {
        let dropped = self.egress_queue.len();
        self.egress_queue.clear();
        self.last_emitted_tail_48k.clear();
        self.pending_revision_crossfade = false;
        self.last_announced_clause_id = None;
        self.egress_resampler = StreamingResampler::ming_to_webrtc();
        dropped
    }

    pub fn reset_turn_commit_tracking(&mut self) {
        self.last_announced_clause_id = None;
    }

    pub fn is_speaking(&self) -> bool {
        !self.egress_queue.is_empty()
    }

    pub fn emitted_samples_48k(&self) -> u64 {
        self.emitted_samples_48k
    }

    /// Pops the next `20 ms` (`960`-sample `48 kHz`) outbound audio frame if assistant speech is queued.
    pub fn pop_20ms_frame_48k(&mut self) -> Option<EmittedFrame48k> {
        if self.egress_queue.is_empty() {
            self.last_emitted_tail_48k.clear();
            self.pending_revision_crossfade = false;
            return None;
        }

        let mut frame = Vec::with_capacity(WEBRTC_FRAME_SAMPLES_20MS);
        let mut newly_committed_clause_id = None;

        while frame.len() < WEBRTC_FRAME_SAMPLES_20MS {
            let Some(front) = self.egress_queue.front_mut() else {
                // Zero-pad the final <20ms tail of the utterance cleanly
                frame.resize(WEBRTC_FRAME_SAMPLES_20MS, 0.0);
                break;
            };

            if !front.announced_commit {
                front.announced_commit = true;
                self.last_announced_clause_id = Some(front.clause_id);
                if newly_committed_clause_id.is_none() {
                    newly_committed_clause_id = Some(front.clause_id);
                }
            }

            let avail = front.samples_48k.len().saturating_sub(front.cursor);
            let need = WEBRTC_FRAME_SAMPLES_20MS - frame.len();
            let take = avail.min(need);
            if take > 0 {
                frame.extend_from_slice(&front.samples_48k[front.cursor..front.cursor + take]);
                front.cursor += take;
            }
            if front.cursor >= front.samples_48k.len() {
                self.egress_queue.pop_front();
            }
        }

        // Retain trailing 864 samples for potential equal-power splice
        self.last_emitted_tail_48k.extend_from_slice(&frame);
        if self.last_emitted_tail_48k.len() > REVISION_CROSSFADE_SAMPLES_48K {
            let excess = self.last_emitted_tail_48k.len() - REVISION_CROSSFADE_SAMPLES_48K;
            self.last_emitted_tail_48k.drain(..excess);
        }
        self.emitted_samples_48k += frame.len() as u64;

        Some(EmittedFrame48k {
            newly_committed_clause_id,
            samples: frame,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn livekit_jwt_has_three_base64url_segments() {
        let jwt = mint_livekit_jwt_at("devkey", "secret", "browser-user", "quixivoice-demo", 1_700_000_000, 3_600);
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|p| !p.is_empty() && !p.contains('=')));
    }

    #[test]
    fn full_duplex_bridge_frames_ingress_and_cancels_egress_on_barge_in() {
        let mut bridge = FullDuplexAudioBridge::new(AsrChunkPreset::Ms160);

        // 160 ms @ 48 kHz = 7680 samples -> produces 1 chunk of 2560 samples @ 16 kHz
        let mic_48k = vec![0.1f32; 7_800];
        let chunks = bridge.push_ingress_pcm(48_000, &mic_48k);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 2_560);

        // Enqueue 2 clauses of 44.1 kHz audio (100 ms each = 4410 samples)
        bridge.enqueue_clause_44k(1, &vec![0.25f32; 4_410]);
        bridge.enqueue_clause_44k(2, &vec![-0.25f32; 4_410]);
        assert!(bridge.is_speaking());

        // First 20 ms frame announces commit of clause #1
        let f0 = bridge.pop_20ms_frame_48k().expect("frame 0");
        assert_eq!(f0.newly_committed_clause_id, Some(1));
        assert_eq!(f0.samples.len(), 960);

        // Revision discards unstarted clause #2 while keeping active clause #1 finishing its boundary
        let dropped = bridge.discard_uncommitted_for_revision();
        assert_eq!(dropped, 1);
        assert!(bridge.is_speaking());

        // Barge-in immediately clears everything
        let cleared = bridge.clear_on_barge_in();
        assert_eq!(cleared, 1);
        assert!(!bridge.is_speaking());
        assert!(bridge.pop_20ms_frame_48k().is_none());
    }
}
