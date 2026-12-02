use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use str0m::change::SdpOffer;
use str0m::channel::ChannelId;
use str0m::format::Codec;
use str0m::media::{Frequency, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, IceConnectionState, Input, Output, RtcConfig};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::WEBRTC_FRAME_SAMPLES_20MS;
use crate::opus_codec::OpusCodec48k;

static NEXT_WEBRTC_SESSION_NUM: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebRtcOfferRequest {
    pub sdp: String,
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebRtcAnswerResponse {
    pub session_id: String,
    #[serde(rename = "type")]
    pub sdp_type: String,
    pub sdp: String,
    pub udp_port: u16,
}

#[derive(Debug)]
pub enum WebRtcEgressCmd {
    /// Enqueues a 20 ms (`960`-sample) 48 kHz mono PCM frame for Opus RTP transmission.
    PushFrame48k(Vec<f32>),
    /// Immediately drops any queued unsent 20 ms frames on confirmed user barge-in.
    FlushBargeIn,
    /// Sends a UTF-8 JSON telemetry/control frame over the WebRTC SCTP `RTCDataChannel`.
    SendDataJson(String),
    /// Terminates the WebRTC session cleanly.
    Close,
}

#[derive(Debug, Clone)]
pub enum WebRtcPeerEvent {
    Connected,
    DataChannelOpen { label: String },
    DataChannelJson(String),
    Disconnected,
}

pub struct WebRtcPeerHandle {
    pub session_id: String,
    pub udp_local_addr: SocketAddr,
    pub ingress_48k_rx: mpsc::UnboundedReceiver<Vec<f32>>,
    pub egress_tx: mpsc::UnboundedSender<WebRtcEgressCmd>,
    pub events_rx: mpsc::UnboundedReceiver<WebRtcPeerEvent>,
}

/// Discovers a non-loopback local IPv4 interface address if available (so LAN browsers can also connect).
fn detect_lan_ipv4() -> Option<IpAddr> {
    let sock = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

/// Accepts a browser WebRTC SDP offer (`audio` + optional `RTCDataChannel`), binds a dedicated
/// UDP DTLS-SRTP media socket, returns the SDP answer immediately, and spawns the pure-Rust
/// `str0m` + `mousiki` Opus 48 kHz Sans-IO run loop.
pub async fn accept_webrtc_offer(
    req: WebRtcOfferRequest,
    advertise_ip: IpAddr,
) -> Result<(WebRtcAnswerResponse, WebRtcPeerHandle)> {
    let bind_ip = if advertise_ip.is_loopback() {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        IpAddr::V4(Ipv4Addr::UNSPECIFIED)
    };

    let socket = UdpSocket::bind((bind_ip, 0))
        .await
        .context("failed to bind UDP socket for WebRTC peer")?;
    let local_bound = socket.local_addr()?;
    let udp_port = local_bound.port();

    let session_id = req.session_id.unwrap_or_else(|| {
        let n = NEXT_WEBRTC_SESSION_NUM.fetch_add(1, Ordering::Relaxed);
        format!("webrtc_{n:03}")
    });

    let now = Instant::now();
    // Use ICE-Lite on the server so browser mDNS (.local) candidate obfuscation never blocks ICE:
    // the browser initiates STUN checks directly to our advertised 127.0.0.1:<udp_port> candidate.
    let mut rtc = RtcConfig::new().set_ice_lite(true).build(now);

    // Always advertise 127.0.0.1 for local browser testing, plus advertise_ip / LAN IP when non-loopback
    let loopback_cand = Candidate::host(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), udp_port),
        "udp",
    )
    .map_err(|e| anyhow!("invalid loopback ICE candidate: {e}"))?;
    let primary_local_addr = if advertise_ip.is_loopback() || advertise_ip.is_unspecified() {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), udp_port)
    } else {
        SocketAddr::new(advertise_ip, udp_port)
    };
    rtc.add_local_candidate(loopback_cand);

    if !advertise_ip.is_loopback() && !advertise_ip.is_unspecified() {
        if let Ok(c) = Candidate::host(SocketAddr::new(advertise_ip, udp_port), "udp") {
            rtc.add_local_candidate(c);
        }
    } else if bind_ip.is_unspecified()
        && let Some(lan_ip) = detect_lan_ipv4()
        && let Ok(c) = Candidate::host(SocketAddr::new(lan_ip, udp_port), "udp")
    {
        rtc.add_local_candidate(c);
    }

    let offer = SdpOffer::from_sdp_string(&req.sdp)
        .map_err(|e| anyhow!("invalid WebRTC SDP offer: {e}"))?;
    let answer = rtc
        .sdp_api()
        .accept_offer(offer)
        .map_err(|e| anyhow!("str0m failed to accept SDP offer: {e}"))?;
    let answer_sdp = promote_opus_celt_fmtp(&answer.to_sdp_string());

    let (ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let (egress_tx, egress_rx) = mpsc::unbounded_channel();
    let (events_tx, events_rx) = mpsc::unbounded_channel();

    let sid_clone = session_id.clone();
    tokio::spawn(async move {
        if let Err(err) = run_webrtc_peer_loop(
            sid_clone.clone(),
            rtc,
            socket,
            primary_local_addr,
            ingress_tx,
            egress_rx,
            events_tx,
        )
        .await
        {
            debug!(session_id = %sid_clone, "WebRTC peer loop ended: {err:#}");
        }
    });

    let resp = WebRtcAnswerResponse {
        session_id: session_id.clone(),
        sdp_type: "answer".to_string(),
        sdp: answer_sdp,
        udp_port,
    };
    let handle = WebRtcPeerHandle {
        session_id,
        udp_local_addr: primary_local_addr,
        ingress_48k_rx: ingress_rx,
        egress_tx,
        events_rx,
    };
    Ok((resp, handle))
}

/// Configures RFC 7587 Opus `a=fmtp` parameters in the SDP Answer so browser WebRTC (`Chromium` / `Edge`)
/// switches its outbound microphone encoder from `OPUS_APPLICATION_VOIP` (SILK/Hybrid) to
/// `OPUS_APPLICATION_AUDIO` (`stereo=1;maxaveragebitrate=128000`, pure 48 kHz Fullband CELT).
fn promote_opus_celt_fmtp(sdp: &str) -> String {
    let mut opus_pt: Option<String> = None;
    for line in sdp.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("a=rtpmap:")
            && let Some((pt, codec)) = rest.split_once(' ')
            && codec.to_ascii_lowercase().starts_with("opus/48000")
        {
            opus_pt = Some(pt.to_string());
            break;
        }
    }
    let Some(pt) = opus_pt else {
        return sdp.to_string();
    };

    let fmtp_prefix = format!("a=fmtp:{pt} ");
    let desired = format!(
        "a=fmtp:{pt} minptime=10;stereo=1;sprop-stereo=1;maxaveragebitrate=128000;cbr=1;usedtx=0;useinbandfec=0"
    );
    let rtpmap_prefix = format!("a=rtpmap:{pt} ");
    let mut out = String::with_capacity(sdp.len() + 128);
    let mut replaced = false;

    for line in sdp.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.starts_with(&fmtp_prefix) {
            out.push_str(&desired);
            out.push_str("\r\n");
            replaced = true;
        } else {
            out.push_str(trimmed);
            out.push_str("\r\n");
            if !replaced && trimmed.starts_with(&rtpmap_prefix) && !sdp.contains(&fmtp_prefix) {
                out.push_str(&desired);
                out.push_str("\r\n");
                replaced = true;
            }
        }
    }
    out
}

async fn run_webrtc_peer_loop(
    session_id: String,
    mut rtc: str0m::Rtc,
    socket: UdpSocket,
    local_addr: SocketAddr,
    ingress_tx: mpsc::UnboundedSender<Vec<f32>>,
    mut egress_rx: mpsc::UnboundedReceiver<WebRtcEgressCmd>,
    events_tx: mpsc::UnboundedSender<WebRtcPeerEvent>,
) -> Result<()> {
    let mut opus = OpusCodec48k::new()?;
    let mut audio_mid: Option<Mid> = None;
    let mut data_channel_id: Option<ChannelId> = None;
    let mut connected = false;
    let mut logged_inbound_toc = false;

    let mut pending_pcm_frames: VecDeque<Vec<f32>> = VecDeque::new();
    let mut pending_dc_msgs: VecDeque<String> = VecDeque::new();
    let mut rtp_timestamp_48k: u64 = 0;

    // Loopback interfaces (e.g. macOS `lo0` MTU 16384) carry unfragmented post-quantum DTLS
    // ClientHello packets > 2 KiB, so allocate a full 64 KiB UDP receive buffer.
    let mut udp_buf = vec![0u8; 65_536];

    loop {
        // === Steps 3–5 of str0m's Single-Mutation Invariant: drain poll_output until Timeout ===
        let next_timeout = loop {
            match rtc.poll_output()? {
                Output::Timeout(t) => break t,
                Output::Transmit(tx) => {
                    let _ = socket.send_to(&tx.contents, tx.destination).await;
                }
                Output::Event(ev) => match ev {
                    Event::Connected => {
                        connected = true;
                        info!(session_id = %session_id, "Direct WebRTC DTLS-SRTP connected");
                        let _ = events_tx.send(WebRtcPeerEvent::Connected);
                    }
                    Event::IceConnectionStateChange(IceConnectionState::Disconnected) => {
                        let _ = events_tx.send(WebRtcPeerEvent::Disconnected);
                        return Ok(());
                    }
                    Event::MediaAdded(ma) => {
                        if ma.kind == MediaKind::Audio {
                            audio_mid = Some(ma.mid);
                            debug!(session_id = %session_id, mid = ?ma.mid, "WebRTC audio media negotiated");
                        }
                    }
                    Event::MediaData(md) => {
                        if md.params.spec().codec == Codec::Opus {
                            if !logged_inbound_toc && let Some(&toc) = md.data.first() {
                                logged_inbound_toc = true;
                                let mode = if toc >= 0x80 {
                                    "CELT"
                                } else if toc >= 0x60 {
                                    "Hybrid"
                                } else {
                                    "SILK"
                                };
                                info!(
                                    session_id = %session_id,
                                    toc = format!("0x{toc:02x}"),
                                    mode,
                                    stereo = (toc & 0x04) != 0,
                                    pkt_bytes = md.data.len(),
                                    "First inbound WebRTC Opus RTP packet received"
                                );
                            }
                            match opus.decode_packet(&md.data) {
                                Ok(pcm_48k) if !pcm_48k.is_empty() => {
                                    if ingress_tx.send(pcm_48k).is_err() {
                                        return Ok(());
                                    }
                                }
                                Ok(_) => {}
                                Err(e) => {
                                    warn!(session_id = %session_id, "Opus decode warning: {e}");
                                }
                            }
                        }
                    }
                    Event::ChannelOpen(cid, label) => {
                        data_channel_id = Some(cid);
                        let _ = events_tx.send(WebRtcPeerEvent::DataChannelOpen { label });
                    }
                    Event::ChannelData(cd) => {
                        if let Ok(txt) = String::from_utf8(cd.data) {
                            let _ = events_tx.send(WebRtcPeerEvent::DataChannelJson(txt));
                        }
                    }
                    Event::ChannelClose(cid) if data_channel_id == Some(cid) => {
                        data_channel_id = None;
                    }
                    _ => {}
                },
            }
        };

        if !rtc.is_alive() {
            let _ = events_tx.send(WebRtcPeerEvent::Disconnected);
            return Ok(());
        }

        // Single mutation A: flush queued DataChannel telemetry immediately once open
        if connected
            && let Some(cid) = data_channel_id
            && let Some(msg) = pending_dc_msgs.pop_front()
        {
            if let Some(mut ch) = rtc.channel(cid) {
                let _ = ch.write(false, msg.as_bytes());
            }
            continue;
        }

        // Single mutation B: transmit paced 20 ms outbound Opus RTP frame immediately upon arrival
        // (paced at exact 20 ms intervals by the session's single authoritative pacer)
        if connected
            && let Some(mid) = audio_mid
            && let Some(mut frame_48k) = pending_pcm_frames.pop_front()
        {
            if frame_48k.len() != WEBRTC_FRAME_SAMPLES_20MS {
                frame_48k.resize(WEBRTC_FRAME_SAMPLES_20MS, 0.0);
            }
            if let Ok(opus_pkt) = opus.encode_20ms(&frame_48k)
                && let Some(writer) = rtc.writer(mid)
            {
                let opus_pt = writer
                    .payload_params()
                    .find(|p| p.spec().codec == Codec::Opus)
                    .map(|p| p.pt());
                if let Some(pt) = opus_pt {
                    let mtime = MediaTime::new(rtp_timestamp_48k, Frequency::FORTY_EIGHT_KHZ);
                    rtp_timestamp_48k += WEBRTC_FRAME_SAMPLES_20MS as u64;
                    let _ = writer.write(pt, Instant::now(), mtime, opus_pkt);
                }
            }
            continue;
        }

        // === Step 1–2: Wait for ONE event and perform at most ONE mutation on `rtc` ===
        let now = Instant::now();
        let sleep_dur = next_timeout.saturating_duration_since(now);

        tokio::select! {
            biased;

            recv_res = socket.recv_from(&mut udp_buf) => {
                match recv_res {
                    Ok((n, source)) if n > 0 => {
                        let dst = if source.ip().is_loopback() {
                            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), local_addr.port())
                        } else {
                            local_addr
                        };
                        if let Ok(contents) = udp_buf[..n].try_into() {
                            rtc.handle_input(Input::Receive(
                                Instant::now(),
                                Receive {
                                    proto: Protocol::Udp,
                                    source,
                                    destination: dst,
                                    contents,
                                },
                            ))?;
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        warn!(session_id = %session_id, "WebRTC UDP recv error: {e}");
                        rtc.handle_input(Input::Timeout(Instant::now()))?;
                    }
                }
            }

            cmd_opt = egress_rx.recv() => {
                match cmd_opt {
                    Some(WebRtcEgressCmd::PushFrame48k(frame)) => {
                        if connected && audio_mid.is_some() {
                            if pending_pcm_frames.len() >= 12 {
                                pending_pcm_frames.pop_front();
                            }
                            pending_pcm_frames.push_back(frame);
                        }
                    }
                    Some(WebRtcEgressCmd::FlushBargeIn) => {
                        pending_pcm_frames.clear();
                    }
                    Some(WebRtcEgressCmd::SendDataJson(json_str)) => {
                        if connected && let Some(cid) = data_channel_id {
                            if let Some(mut ch) = rtc.channel(cid) {
                                let _ = ch.write(false, json_str.as_bytes());
                            }
                        } else if pending_dc_msgs.len() < 64 {
                            pending_dc_msgs.push_back(json_str);
                        }
                    }
                    Some(WebRtcEgressCmd::Close) | None => {
                        rtc.disconnect();
                        let _ = events_tx.send(WebRtcPeerEvent::Disconnected);
                        return Ok(());
                    }
                }
            }

            _ = tokio::time::sleep(sleep_dur) => {
                rtc.handle_input(Input::Timeout(Instant::now()))?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::time::Duration;

    use str0m::change::SdpAnswer;
    use str0m::media::Direction;

    use super::*;

    #[tokio::test]
    async fn webrtc_direct_str0m_opus_audio_and_datachannel_roundtrip() {
        // Build an active simulated browser WebRTC peer using `str0m` + `OpusCodec48k`
        let client_sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let client_addr = client_sock.local_addr().unwrap();

        let mut client_rtc = RtcConfig::new().build(Instant::now());
        client_rtc.add_local_candidate(Candidate::host(client_addr, "udp").unwrap());

        let mut change = client_rtc.sdp_api();
        let client_audio_mid =
            change.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
        let client_dc_id = change.add_channel("quixivoice-events".to_string());
        let (offer, pending) = change.apply().unwrap();

        // Accept offer in `accept_webrtc_offer` (QuixiVoice server side)
        let (answer_resp, mut server_peer) = accept_webrtc_offer(
            WebRtcOfferRequest {
                sdp: offer.to_sdp_string(),
                session_id: Some("session_webrtc_test".to_string()),
            },
            IpAddr::V4(Ipv4Addr::LOCALHOST),
        )
        .await
        .expect("accept_webrtc_offer");

        let answer = SdpAnswer::from_sdp_string(&answer_resp.sdp).expect("parse answer SDP");
        client_rtc
            .sdp_api()
            .accept_answer(pending, answer)
            .expect("client accept_answer");

        // Drive client_rtc over UDP until ICE+DTLS connects, send 5 Opus frames + 1 DataChannel msg,
        // and verify server decodes audio AND sends Opus audio back to client!
        let mut client_opus = OpusCodec48k::new().unwrap();
        let mut client_connected = false;
        let mut client_dc_open = false;
        let mut sent_frames = 0usize;
        let mut client_rx_opus_packets = 0usize;
        let mut buf = vec![0u8; 2_048];

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            let next_t = loop {
                match client_rtc.poll_output().unwrap() {
                    Output::Timeout(t) => break t,
                    Output::Transmit(tx) => {
                        let _ = client_sock.send_to(&tx.contents, tx.destination).await;
                    }
                    Output::Event(ev) => match ev {
                        Event::Connected => client_connected = true,
                        Event::ChannelOpen(cid, _) if cid == client_dc_id => client_dc_open = true,
                        Event::MediaData(md) if md.params.spec().codec == Codec::Opus => {
                            let pcm = client_opus.decode_packet(&md.data).unwrap();
                            if pcm.len() == WEBRTC_FRAME_SAMPLES_20MS {
                                client_rx_opus_packets += 1;
                            }
                        }
                        _ => {}
                    },
                }
            };

            if client_connected && sent_frames < 5 {
                let sine: Vec<f32> = (0..WEBRTC_FRAME_SAMPLES_20MS)
                    .map(|i| 0.4 * (TAU * 440.0 * (i as f32 / 48_000.0)).sin())
                    .collect();
                let pkt = client_opus.encode_20ms(&sine).unwrap();
                if let Some(writer) = client_rtc.writer(client_audio_mid) {
                    let pt = writer
                        .payload_params()
                        .find(|p| p.spec().codec == Codec::Opus)
                        .unwrap()
                        .pt();
                    writer
                        .write(
                            pt,
                            Instant::now(),
                            MediaTime::new((sent_frames * 960) as u64, Frequency::FORTY_EIGHT_KHZ),
                            pkt,
                        )
                        .unwrap();
                }
                // Also enqueue a return 20ms frame from server -> client!
                let _ = server_peer
                    .egress_tx
                    .send(WebRtcEgressCmd::PushFrame48k(sine));
                sent_frames += 1;
                continue;
            }

            if client_dc_open {
                if let Some(mut ch) = client_rtc.channel(client_dc_id) {
                    let _ = ch.write(false, br#"{"type":"ping"}"#);
                }
                client_dc_open = false;
                continue;
            }

            if sent_frames >= 5 && client_rx_opus_packets >= 4 {
                break;
            }

            let wait = next_t
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(15));
            tokio::select! {
                Ok((n, src)) = client_sock.recv_from(&mut buf) => {
                    if let Ok(contents) = buf[..n].try_into() {
                        client_rtc.handle_input(Input::Receive(
                            Instant::now(),
                            Receive {
                                proto: Protocol::Udp,
                                source: src,
                                destination: client_addr,
                                contents,
                            },
                        )).unwrap();
                    }
                }
                _ = tokio::time::sleep(wait) => {
                    client_rtc.handle_input(Input::Timeout(Instant::now())).unwrap();
                }
            }
        }

        tokio::time::sleep(Duration::from_millis(20)).await;

        assert!(client_connected, "expected DTLS-SRTP connection");
        assert!(
            client_rx_opus_packets >= 2,
            "expected client to receive >= 2 Opus RTP packets from server, got {client_rx_opus_packets}"
        );

        let mut server_rx_samples = 0usize;
        while let Ok(pcm) = server_peer.ingress_48k_rx.try_recv() {
            server_rx_samples += pcm.len();
        }
        assert!(
            server_rx_samples >= WEBRTC_FRAME_SAMPLES_20MS * 3,
            "expected server to decode >= 3 Opus frames from client, got {server_rx_samples} samples"
        );

        let _ = server_peer.egress_tx.send(WebRtcEgressCmd::Close);
    }
}
