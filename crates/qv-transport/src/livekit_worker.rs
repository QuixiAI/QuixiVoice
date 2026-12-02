use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use futures_util::{SinkExt, StreamExt};
use str0m::change::{SdpAnswer, SdpOffer};
use str0m::format::Codec;
use str0m::media::{Direction, Frequency, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, RtcConfig};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};

use crate::opus_codec::OpusCodec48k;
use crate::webrtc_direct::WebRtcEgressCmd;
use crate::{LiveKitTransportConfig, WEBRTC_FRAME_SAMPLES_20MS};

/// LiveKit SFU Room Worker handle connecting `QuixiVoice` directly into a LiveKit room
/// as an audio subscriber & publisher using 100% pure-Rust `tokio-tungstenite` + `str0m` + `mousiki`.
pub struct LiveKitWorkerHandle {
    pub room_name: String,
    pub participant_identity: String,
    pub ingress_48k_rx: mpsc::UnboundedReceiver<Vec<f32>>,
    pub egress_tx: mpsc::UnboundedSender<WebRtcEgressCmd>,
}

/// Builds the canonical LiveKit `/rtc` signaling WebSocket URL with a freshly minted HS256 room JWT.
pub fn build_livekit_rtc_ws_url(cfg: &LiveKitTransportConfig) -> String {
    let token = cfg.mint_participant_token(&cfg.participant_identity);
    let base = cfg.url.trim_end_matches('/');
    format!(
        "{base}/rtc?access_token={token}&auto_subscribe=1&sdk=rust&version=0.1.0&protocol=9"
    )
}

// ============================================================================
// Compact Pure-Rust Protobuf Wire Helpers for `livekit_rtc.proto`
// (Eliminates any external C++ `protoc` compiler build dependency!)
// ============================================================================
//
// `livekit.SignalResponse` oneof message:
//   1 => JoinResponse join
//   2 => SessionDescription answer  { 1: string type, 2: string sdp }
//   3 => SessionDescription offer   { 1: string type, 2: string sdp }
//   4 => TrickleRequest trickle     { 1: string candidateInit, 2: SignalTarget target }
//
// `livekit.SignalRequest` oneof message:
//   1 => SessionDescription offer   { 1: string type, 2: string sdp }
//   2 => SessionDescription answer  { 1: string type, 2: string sdp }
//   3 => TrickleRequest trickle     { 1: string candidateInit, 2: SignalTarget target }
//   4 => AddTrackRequest add_track  { 1: string cid, 2: string name, 3: TrackType(0=AUDIO), 9: AudioTrackFeature }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveKitSignalEvent {
    Join,
    SubscriberOffer { sdp: String },
    PublisherAnswer { sdp: String },
    TrickleIce { candidate_json: String, target: u64 },
}

fn push_varint(buf: &mut Vec<u8>, mut val: u64) {
    while val >= 0x80 {
        buf.push(((val as u8) & 0x7f) | 0x80);
        val >>= 7;
    }
    buf.push(val as u8);
}

fn push_bytes_field(buf: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    push_varint(buf, ((field_num as u64) << 3) | 2);
    push_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn push_varint_field(buf: &mut Vec<u8>, field_num: u32, val: u64) {
    push_varint(buf, (field_num as u64) << 3);
    push_varint(buf, val);
}

fn read_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < data.len() && shift < 64 {
        let byte = data[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

fn encode_session_description(sdp_type: &str, sdp: &str) -> Vec<u8> {
    let mut inner = Vec::with_capacity(sdp.len() + 16);
    push_bytes_field(&mut inner, 1, sdp_type.as_bytes());
    push_bytes_field(&mut inner, 2, sdp.as_bytes());
    inner
}

pub fn encode_signal_publisher_offer(sdp: &str) -> Vec<u8> {
    let desc = encode_session_description("offer", sdp);
    let mut out = Vec::with_capacity(desc.len() + 8);
    push_bytes_field(&mut out, 1, &desc);
    out
}

pub fn encode_signal_subscriber_answer(sdp: &str) -> Vec<u8> {
    let desc = encode_session_description("answer", sdp);
    let mut out = Vec::with_capacity(desc.len() + 8);
    push_bytes_field(&mut out, 2, &desc);
    out
}

pub fn encode_signal_add_audio_track(cid: &str, name: &str) -> Vec<u8> {
    let mut inner = Vec::new();
    push_bytes_field(&mut inner, 1, cid.as_bytes());
    push_bytes_field(&mut inner, 2, name.as_bytes());
    push_varint_field(&mut inner, 3, 0); // TrackType::AUDIO == 0 (explicit for clarity)
    push_varint_field(&mut inner, 8, 2); // TrackSource::MICROPHONE == 2
    let mut out = Vec::new();
    push_bytes_field(&mut out, 4, &inner);
    out
}

fn decode_session_description_sdp(data: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    let mut sdp = None;
    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let field_num = (tag >> 3) as u32;
        let wire_type = (tag & 0x7) as u8;
        match wire_type {
            0 => {
                let _ = read_varint(data, &mut pos)?;
            }
            2 => {
                let len = read_varint(data, &mut pos)? as usize;
                if pos + len > data.len() {
                    return None;
                }
                let slice = &data[pos..pos + len];
                pos += len;
                if field_num == 2 {
                    sdp = std::str::from_utf8(slice).ok().map(ToOwned::to_owned);
                }
            }
            _ => return None,
        }
    }
    sdp
}

pub fn decode_livekit_signal_response(data: &[u8]) -> Option<LiveKitSignalEvent> {
    let mut pos = 0usize;
    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let field_num = (tag >> 3) as u32;
        let wire_type = (tag & 0x7) as u8;
        match wire_type {
            0 => {
                let _ = read_varint(data, &mut pos)?;
            }
            2 => {
                let len = read_varint(data, &mut pos)? as usize;
                if pos + len > data.len() {
                    return None;
                }
                let payload = &data[pos..pos + len];
                pos += len;
                match field_num {
                    1 => return Some(LiveKitSignalEvent::Join),
                    2 => {
                        let sdp = decode_session_description_sdp(payload)?;
                        return Some(LiveKitSignalEvent::PublisherAnswer { sdp });
                    }
                    3 => {
                        let sdp = decode_session_description_sdp(payload)?;
                        return Some(LiveKitSignalEvent::SubscriberOffer { sdp });
                    }
                    4 => {
                        // TrickleRequest: 1 = candidateInit (string), 2 = target (enum varint)
                        let mut tpos = 0usize;
                        let mut cand = String::new();
                        let mut target = 0u64;
                        while tpos < payload.len() {
                            let ttag = read_varint(payload, &mut tpos)?;
                            let fnum = (ttag >> 3) as u32;
                            let wtype = (ttag & 0x7) as u8;
                            if wtype == 0 {
                                let v = read_varint(payload, &mut tpos)?;
                                if fnum == 2 {
                                    target = v;
                                }
                            } else if wtype == 2 {
                                let clen = read_varint(payload, &mut tpos)? as usize;
                                if tpos + clen <= payload.len() {
                                    if fnum == 1
                                        && let Ok(s) = std::str::from_utf8(&payload[tpos..tpos + clen])
                                    {
                                        cand = s.to_owned();
                                    }
                                    tpos += clen;
                                }
                            } else {
                                break;
                            }
                        }
                        if !cand.is_empty() {
                            return Some(LiveKitSignalEvent::TrickleIce {
                                candidate_json: cand,
                                target,
                            });
                        }
                    }
                    _ => {}
                }
            }
            _ => return None,
        }
    }
    None
}

/// Spawns a background LiveKit SFU room worker task with automatic reconnect backoff when `livekit-server`
/// is reachable. Never blocks QuixiVoice's embedded HTTP/WebRTC/MCP loop if LiveKit is offline.
pub fn spawn_livekit_room_worker(cfg: LiveKitTransportConfig) -> LiveKitWorkerHandle {
    let (ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let (egress_tx, egress_rx) = mpsc::unbounded_channel();
    let room_name = cfg.room_name.clone();
    let participant_identity = cfg.participant_identity.clone();

    tokio::spawn(async move {
        run_livekit_worker_supervisor(cfg, ingress_tx, egress_rx).await;
    });

    LiveKitWorkerHandle {
        room_name,
        participant_identity,
        ingress_48k_rx: ingress_rx,
        egress_tx,
    }
}

async fn run_livekit_worker_supervisor(
    cfg: LiveKitTransportConfig,
    ingress_tx: mpsc::UnboundedSender<Vec<f32>>,
    mut egress_rx: mpsc::UnboundedReceiver<WebRtcEgressCmd>,
) {
    loop {
        let ws_url = build_livekit_rtc_ws_url(&cfg);
        match connect_livekit_once(&cfg, &ws_url, &ingress_tx, &mut egress_rx).await {
            Ok(true) => {
                info!("LiveKit room worker closed cleanly");
                return;
            }
            Ok(false) => {
                debug!("LiveKit signaling session ended; retrying in 3s");
            }
            Err(err) => {
                warn!(
                    url = %cfg.url,
                    room = %cfg.room_name,
                    "LiveKit SFU connection attempt failed ({err}); retrying in 5s"
                );
            }
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
}

async fn connect_livekit_once(
    cfg: &LiveKitTransportConfig,
    ws_url: &str,
    ingress_tx: &mpsc::UnboundedSender<Vec<f32>>,
    egress_rx: &mut mpsc::UnboundedReceiver<WebRtcEgressCmd>,
) -> Result<bool> {
    let (mut ws, _) = connect_async(ws_url)
        .await
        .with_context(|| format!("WebSocket connect failed to {}", cfg.url))?;
    info!(
        room = %cfg.room_name,
        identity = %cfg.participant_identity,
        "Connected to LiveKit SFU /rtc signaling endpoint"
    );

    let sub_sock = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
    let pub_sock = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
    let sub_port = sub_sock.local_addr()?.port();
    let pub_port = pub_sock.local_addr()?.port();
    let sub_local = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), sub_port);
    let pub_local = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), pub_port);

    let mut sub_rtc = RtcConfig::new().build(Instant::now());
    sub_rtc.add_local_candidate(Candidate::host(sub_local, "udp").map_err(|e| anyhow!("{e}"))?);

    let mut pub_rtc = RtcConfig::new().build(Instant::now());
    pub_rtc.add_local_candidate(Candidate::host(pub_local, "udp").map_err(|e| anyhow!("{e}"))?);
    let mut pub_pending = None;
    let mut pub_audio_mid: Option<Mid> = None;
    let mut pub_connected = false;

    let mut opus = OpusCodec48k::new()?;
    let mut pending_frames: VecDeque<Vec<f32>> = VecDeque::new();
    let mut rtp_ts_48k = 0u64;

    let mut sub_buf = vec![0u8; 65_536];
    let mut pub_buf = vec![0u8; 65_536];

    loop {
        // Drain subscriber Rtc
        let sub_timeout = loop {
            match sub_rtc.poll_output()? {
                Output::Timeout(t) => break t,
                Output::Transmit(tx) => {
                    let _ = sub_sock.send_to(&tx.contents, tx.destination).await;
                }
                Output::Event(Event::MediaData(md)) if md.params.spec().codec == Codec::Opus => {
                    if let Ok(pcm) = opus.decode_packet(&md.data)
                        && !pcm.is_empty()
                        && ingress_tx.send(pcm).is_err()
                    {
                        return Ok(true);
                    }
                }
                Output::Event(_) => {}
            }
        };

        // Drain publisher Rtc
        let pub_timeout = loop {
            match pub_rtc.poll_output()? {
                Output::Timeout(t) => break t,
                Output::Transmit(tx) => {
                    let _ = pub_sock.send_to(&tx.contents, tx.destination).await;
                }
                Output::Event(Event::Connected) => {
                    pub_connected = true;
                    info!(room = %cfg.room_name, "LiveKit publisher PeerConnection connected");
                }
                Output::Event(_) => {}
            }
        };

        if pub_connected
            && let Some(mid) = pub_audio_mid
            && let Some(mut frame) = pending_frames.pop_front()
        {
            if frame.len() != WEBRTC_FRAME_SAMPLES_20MS {
                frame.resize(WEBRTC_FRAME_SAMPLES_20MS, 0.0);
            }
            if let Ok(pkt) = opus.encode_20ms(&frame)
                && let Some(writer) = pub_rtc.writer(mid)
            {
                let opus_pt = writer
                    .payload_params()
                    .find(|p| p.spec().codec == Codec::Opus)
                    .map(|p| p.pt());
                if let Some(pt) = opus_pt {
                    let mtime = MediaTime::new(rtp_ts_48k, Frequency::FORTY_EIGHT_KHZ);
                    rtp_ts_48k += WEBRTC_FRAME_SAMPLES_20MS as u64;
                    let _ = writer.write(pt, Instant::now(), mtime, pkt);
                }
            }
            continue;
        }

        let next_deadline = sub_timeout.min(pub_timeout);
        let sleep_dur = next_deadline.saturating_duration_since(Instant::now());

        tokio::select! {
            ws_msg = ws.next() => {
                match ws_msg {
                    Some(Ok(Message::Binary(bytes))) => {
                        if let Some(sig) = decode_livekit_signal_response(&bytes) {
                            match sig {
                                LiveKitSignalEvent::Join => {
                                    // Announce our outbound QuixiVoice microphone track + publisher offer
                                    let add_track = encode_signal_add_audio_track("qv-audio-cid", "quixivoice-voice");
                                    ws.send(Message::Binary(add_track.into())).await?;

                                    let mut change = pub_rtc.sdp_api();
                                    let mid = change.add_media(MediaKind::Audio, Direction::SendOnly, None, None, None);
                                    pub_audio_mid = Some(mid);
                                    if let Some((offer, pending)) = change.apply() {
                                        pub_pending = Some(pending);
                                        let req = encode_signal_publisher_offer(&offer.to_sdp_string());
                                        ws.send(Message::Binary(req.into())).await?;
                                    }
                                }
                                LiveKitSignalEvent::SubscriberOffer { sdp } => {
                                    if let Ok(offer) = SdpOffer::from_sdp_string(&sdp)
                                        && let Ok(ans) = sub_rtc.sdp_api().accept_offer(offer)
                                    {
                                        let payload = encode_signal_subscriber_answer(&ans.to_sdp_string());
                                        ws.send(Message::Binary(payload.into())).await?;
                                    }
                                }
                                LiveKitSignalEvent::PublisherAnswer { sdp } => {
                                    if let Some(pending) = pub_pending.take()
                                        && let Ok(ans) = SdpAnswer::from_sdp_string(&sdp)
                                    {
                                        let _ = pub_rtc.sdp_api().accept_answer(pending, ans);
                                    }
                                }
                                LiveKitSignalEvent::TrickleIce { candidate_json, target } => {
                                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&candidate_json)
                                        && let Some(cand_str) = val.get("candidate").and_then(|c| c.as_str())
                                        && let Ok(cand) = Candidate::from_sdp_string(cand_str)
                                    {
                                        if target == 1 {
                                            sub_rtc.add_remote_candidate(cand);
                                        } else {
                                            pub_rtc.add_remote_candidate(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => return Ok(false),
                    Some(Ok(_)) => {}
                    Some(Err(e)) => return Err(e.into()),
                }
            }

            Ok((n, src)) = sub_sock.recv_from(&mut sub_buf) => {
                if n > 0 && let Ok(contents) = sub_buf[..n].try_into() {
                    sub_rtc.handle_input(Input::Receive(
                        Instant::now(),
                        Receive { proto: Protocol::Udp, source: src, destination: sub_local, contents },
                    ))?;
                }
            }

            Ok((n, src)) = pub_sock.recv_from(&mut pub_buf) => {
                if n > 0 && let Ok(contents) = pub_buf[..n].try_into() {
                    pub_rtc.handle_input(Input::Receive(
                        Instant::now(),
                        Receive { proto: Protocol::Udp, source: src, destination: pub_local, contents },
                    ))?;
                }
            }

            cmd = egress_rx.recv() => {
                match cmd {
                    Some(WebRtcEgressCmd::PushFrame48k(f)) => {
                        if pub_connected && pub_audio_mid.is_some() {
                            if pending_frames.len() >= 12 {
                                pending_frames.pop_front();
                            }
                            pending_frames.push_back(f);
                        }
                    }
                    Some(WebRtcEgressCmd::FlushBargeIn) => pending_frames.clear(),
                    Some(WebRtcEgressCmd::SendDataJson(_)) => {}
                    Some(WebRtcEgressCmd::Close) | None => return Ok(true),
                }
            }

            _ = tokio::time::sleep(sleep_dur) => {
                let now = Instant::now();
                sub_rtc.handle_input(Input::Timeout(now))?;
                pub_rtc.handle_input(Input::Timeout(now))?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn livekit_protobuf_wire_signaling_roundtrip() {
        // Simulate a LiveKit SFU `SignalResponse { offer: SessionDescription { type: "offer", sdp: "v=0..." } }`
        let desc = encode_session_description("offer", "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n");
        let mut resp = Vec::new();
        push_bytes_field(&mut resp, 3, &desc);

        let decoded = decode_livekit_signal_response(&resp).expect("decode subscriber offer");
        assert_eq!(
            decoded,
            LiveKitSignalEvent::SubscriberOffer {
                sdp: "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n".to_string()
            }
        );

        let ans_wire = encode_signal_subscriber_answer("v=0\r\na=sendrecv\r\n");
        assert!(!ans_wire.is_empty());
        let ws_url = build_livekit_rtc_ws_url(&LiveKitTransportConfig::default());
        assert!(ws_url.starts_with("ws://127.0.0.1:7880/rtc?access_token="));
    }
}
