use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use qv_asr::{NemotronAsrSession, NemotronConfig, NemotronModel};
use qv_audio::{
    AsrChunkPreset, PreRollBuffer, SileroVadModel, StreamingResampler, VadEvent, VadGate,
    VadGateConfig,
};
use qv_core::{AsrSession, AudioObservation, TtsSynthesizer};
use qv_kernels::backends::metal::MetalBackend;
use qv_llm::{Gemma4Model, GemmaDialoguePlanner};
use qv_models::{ensure_mvp_models, resolve_models_cache_dir};
use qv_transport::{FullDuplexAudioBridge, OpusCodec48k, WEBRTC_FRAME_SAMPLES_20MS};
use qv_tts::{Ming3TtsModel, Ming3TtsSynthesizer, MingTtsConfig};

fn write_wav_i16(path: &Path, sr: u32, samples: &[f32]) {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out).expect("write wav");
}

fn write_ogg_opus_48k_mono(path: &Path, packets: &[Vec<u8>]) {
    fn ogg_crc(data: &[u8]) -> u32 {
        let mut crc: u32 = 0;
        for &b in data {
            crc ^= (b as u32) << 24;
            for _ in 0..8 {
                if (crc & 0x8000_0000) != 0 {
                    crc = (crc << 1) ^ 0x04C1_1DB7;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    }

    fn write_page(
        out: &mut Vec<u8>,
        header_type: u8,
        granule_pos: u64,
        serial: u32,
        seq: u32,
        payload: &[u8],
    ) {
        let mut segs = Vec::new();
        let mut rem = payload.len();
        while rem >= 255 {
            segs.push(255u8);
            rem -= 255;
        }
        segs.push(rem as u8);

        let page_start = out.len();
        out.extend_from_slice(b"OggS");
        out.push(0);
        out.push(header_type);
        out.extend_from_slice(&granule_pos.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(segs.len() as u8);
        out.extend_from_slice(&segs);
        out.extend_from_slice(payload);

        let crc = ogg_crc(&out[page_start..]);
        out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());
    }

    let serial = 0x5156_4F50u32;
    let mut ogg = Vec::new();

    let mut head = Vec::new();
    head.extend_from_slice(b"OpusHead");
    head.push(1);
    head.push(1);
    head.extend_from_slice(&312u16.to_le_bytes());
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(0);
    write_page(&mut ogg, 0x02, 0, serial, 0, &head);

    let mut tags = Vec::new();
    tags.extend_from_slice(b"OpusTags");
    let vendor = b"mousiki-probe";
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes());
    write_page(&mut ogg, 0x00, 0, serial, 1, &tags);

    let mut granule = 0u64;
    for (idx, pkt) in packets.iter().enumerate() {
        granule += 960;
        let hdr = if idx + 1 == packets.len() { 0x04 } else { 0x00 };
        write_page(&mut ogg, hdr, granule, serial, (idx + 2) as u32, pkt);
    }

    fs::write(path, ogg).expect("write ogg opus");
}

fn extract_ogg_opus_packets(path: &Path) -> Vec<Vec<u8>> {
    let data = fs::read(path).expect("read ogg");
    let mut pos = 0usize;
    let mut page_idx = 0usize;
    let mut packets = Vec::new();
    while pos + 27 <= data.len() {
        assert_eq!(&data[pos..pos + 4], b"OggS");
        let n_segs = data[pos + 26] as usize;
        let seg_table = &data[pos + 27..pos + 27 + n_segs];
        pos += 27 + n_segs;
        let mut cur_pkt = Vec::new();
        for &l in seg_table {
            cur_pkt.extend_from_slice(&data[pos..pos + l as usize]);
            pos += l as usize;
            if l < 255 {
                if page_idx >= 2 && !cur_pkt.is_empty() {
                    packets.push(std::mem::take(&mut cur_pkt));
                } else {
                    cur_pkt.clear();
                }
            }
        }
        page_idx += 1;
    }
    packets
}

fn read_wav_f32(path: &Path) -> (u32, Vec<f32>) {
    let bytes = fs::read(path).expect("read wav");
    let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"data" {
            let end = (pos + len).min(bytes.len());
            let samples: Vec<f32> = bytes[pos..end]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0)
                .collect();
            return (sr, samples);
        }
        pos += len + (len & 1);
    }
    panic!("no data chunk in {}", path.display());
}

#[tokio::test]
async fn probe_end_to_end_audio_and_opus_fidelity() {
    let cache_dir = resolve_models_cache_dir(None).expect("cache dir");
    let models = ensure_mvp_models(&cache_dir, false).await.expect("cached models");
    let backend = MetalBackend::new().expect("metal");

    let asr_model = NemotronModel::load(backend.clone(), &models.asr_model).expect("asr model");
    let gemma_model = Gemma4Model::load(backend.clone(), &models.dialogue_model).expect("gemma");
    let tts_model = std::sync::Arc::new(
        Ming3TtsModel::load_with_backend(backend.clone(), &models.tts_model).expect("tts model"),
    );

    // Measure per-session executor initialization latency!
    let t_init = Instant::now();
    let t_asr = Instant::now();
    let mut asr = NemotronAsrSession::new(
        asr_model,
        NemotronConfig {
            chunk_preset: AsrChunkPreset::Ms160,
            language: "en-US".to_string(),
        },
    )
    .expect("asr session");
    let asr_ms = t_asr.elapsed().as_millis();

    let t_gem = Instant::now();
    let _planner = GemmaDialoguePlanner::from_model(gemma_model).expect("planner");
    let gem_ms = t_gem.elapsed().as_millis();

    let t_tts = Instant::now();
    let mut tts = Ming3TtsSynthesizer::new(tts_model, MingTtsConfig::default()).expect("tts");
    let tts_ms = t_tts.elapsed().as_millis();
    println!(
        "[PROBE Init Latency] TOTAL = {} ms (ASR={} ms, Gemma={} ms, TTS={} ms)",
        t_init.elapsed().as_millis(),
        asr_ms,
        gem_ms,
        tts_ms
    );

    let build_dir = Path::new("/Users/eric/QuixiVoice/build");
    fs::create_dir_all(build_dir).unwrap();

    // 1. Streaming Ming 3.0 TTS -> FullDuplexAudioBridge (44.1 kHz -> 48 kHz 20 ms frames)
    let phrase = "Sure, let me check on your order right away. Your package arrives tomorrow by two PM.";
    let mut bridge = FullDuplexAudioBridge::new(AsrChunkPreset::Ms160);
    let mut chunk_count = 0usize;
    tts.synthesize_clause_streaming(phrase, &mut |chunk_44k| {
        chunk_count += 1;
        bridge.enqueue_clause_44k(1, chunk_44k);
        Ok(true)
    })
    .expect("streaming tts");

    let mut frames_48k = Vec::new();
    while let Some(f) = bridge.pop_20ms_frame_48k() {
        frames_48k.push(f.samples);
    }
    let flat_48k: Vec<f32> = frames_48k.iter().flatten().copied().collect();
    let wav_streaming = build_dir.join("probe_1_streaming_48k.wav");
    write_wav_i16(&wav_streaming, 48_000, &flat_48k);

    asr.reset_cache();
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 0,
        sample_rate_hz: 48_000,
        pcm_f32: flat_48k.clone(),
    });
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 5000,
        sample_rate_hz: 16_000,
        pcm_f32: vec![0.0; 8_000],
    });
    let hyp1 = asr.flush_utterance(5500).unwrap().map(|h| h.text).unwrap_or_default();
    println!(
        "[PROBE Stage 1 - Streaming TTS + Resampler 48k ({chunk_count} chunks, {} frames)] ASR = {:?}",
        frames_48k.len(),
        hyp1
    );

    // 2. Encode with mousiki OpusCodec48k -> Decode with BOTH mousiki AND C libopus (ffmpeg)!
    let mut opus = OpusCodec48k::new().expect("opus codec");
    let mut opus_packets = Vec::with_capacity(frames_48k.len());
    let mut mousiki_decoded = Vec::with_capacity(flat_48k.len());
    let mut toc_counts = std::collections::BTreeMap::<u8, usize>::new();

    for frame in &frames_48k {
        let pkt = opus.encode_20ms(frame).expect("encode 20ms");
        *toc_counts.entry(pkt[0]).or_insert(0) += 1;
        let dec = opus.decode_packet(&pkt).expect("mousiki decode");
        mousiki_decoded.extend_from_slice(&dec);
        opus_packets.push(pkt);
    }
    println!("[PROBE Stage 2 - mousiki TOC bytes]: {toc_counts:02x?}");

    let wav_mousiki = build_dir.join("probe_2_mousiki_decoded.wav");
    write_wav_i16(&wav_mousiki, 48_000, &mousiki_decoded);

    asr.reset_cache();
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 0,
        sample_rate_hz: 48_000,
        pcm_f32: mousiki_decoded.clone(),
    });
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 5000,
        sample_rate_hz: 16_000,
        pcm_f32: vec![0.0; 8_000],
    });
    let hyp2 = asr.flush_utterance(5500).unwrap().map(|h| h.text).unwrap_or_default();
    println!("[PROBE Stage 2a - mousiki -> mousiki decode] ASR = {:?}", hyp2);

    let ogg_path = build_dir.join("probe_2b_mousiki.opus");
    let wav_libopus = build_dir.join("probe_2b_libopus_decoded.wav");
    write_ogg_opus_48k_mono(&ogg_path, &opus_packets);
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "warning",
            "-c:a",
            "libopus",
            "-i",
            ogg_path.to_str().unwrap(),
            "-ar",
            "48000",
            "-ac",
            "1",
            wav_libopus.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg libopus decode");
    assert!(status.success(), "ffmpeg libopus failed to decode mousiki stream!");
    let (_, libopus_pcm) = read_wav_f32(&wav_libopus);

    asr.reset_cache();
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 0,
        sample_rate_hz: 48_000,
        pcm_f32: libopus_pcm.clone(),
    });
    let _ = asr.accept_audio(&AudioObservation {
        session_id: "probe".into(),
        source_track_id: None,
        timestamp_ms: 5000,
        sample_rate_hz: 16_000,
        pcm_f32: vec![0.0; 8_000],
    });
    let hyp2b = asr.flush_utterance(5500).unwrap().map(|h| h.text).unwrap_or_default();
    println!("[PROBE Stage 2b - mousiki -> C libopus (Browser) decode] ASR = {:?}", hyp2b);

    let rms = |s: &[f32]| (s.iter().map(|x| x * x).sum::<f32>() / s.len().max(1) as f32).sqrt();
    let peak = |s: &[f32]| s.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let orig_r = rms(&flat_48k);
    let libopus_r = rms(&libopus_pcm);
    let libopus_clipped = libopus_pcm.iter().filter(|x| x.abs() >= 0.999).count();
    println!(
        "[PROBE Levels] orig_rms={:.4} (peak={:.4}) | mousiki_rms={:.4} (peak={:.4}) | libopus_rms={:.4} (peak={:.4}, clipped={libopus_clipped})",
        orig_r,
        peak(&flat_48k),
        rms(&mousiki_decoded),
        peak(&mousiki_decoded),
        libopus_r,
        peak(&libopus_pcm),
    );
    let gain_ratio = libopus_r / orig_r;
    assert!(
        (0.95..=1.05).contains(&gain_ratio),
        "expected unity gain when browser C libopus decodes mousiki CELT stream, got {gain_ratio:.3}x"
    );
    assert_eq!(
        libopus_clipped, 0,
        "expected zero clipped samples when browser C libopus decodes mousiki CELT stream"
    );

    // 3. Test LIVE MIC path using C libopus (ffmpeg) stereo WebRTC packets -> mousiki decode -> VAD -> Nemotron!
    let vad_model = SileroVadModel::from_file(&models.vad_model).expect("vad model");
    let mut vad_sess = vad_model.new_session();
    let mut vad_gate = VadGate::new(VadGateConfig::default());
    let mut preroll = PreRollBuffer::default_16khz();
    let mut ingress_rs = StreamingResampler::webrtc_to_asr();

    let short_wav = build_dir.join("probe_3_short_user.wav");
    let short_pcm_44k = tts.synthesize_clause("Hello, when is my order arriving?").expect("short tts");
    let mut rs_44_48 = StreamingResampler::ming_to_webrtc();
    let mut mic_48k = vec![0.0f32; 24_000];
    mic_48k.extend_from_slice(&rs_44_48.process(&short_pcm_44k));
    mic_48k.extend_from_slice(&vec![0.0f32; 48_000]);
    write_wav_i16(&short_wav, 48_000, &mic_48k);

    let chrome_opus_path = build_dir.join("probe_3_chrome_mic.opus");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "warning",
            "-i",
            short_wav.to_str().unwrap(),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-application",
            "audio",
            "-frame_duration",
            "20",
            "-b:a",
            "128k",
            chrome_opus_path.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg encode chrome opus");
    assert!(status.success());

    let chrome_pkts = extract_ogg_opus_packets(&chrome_opus_path);
    let mut mic_dec = OpusCodec48k::new().unwrap();
    let mut fifo_16k = Vec::new();
    let mut speech_active = false;
    asr.reset_cache();
    let mut live_hyp = String::new();
    let mut live_partials = Vec::new();

    for (f_idx, pkt) in chrome_pkts.iter().enumerate() {
        let dec_mono = mic_dec.decode_packet(pkt).unwrap();
        assert_eq!(dec_mono.len(), WEBRTC_FRAME_SAMPLES_20MS);
        fifo_16k.extend_from_slice(&ingress_rs.process(&dec_mono));

        while fifo_16k.len() >= 2560 {
            let chunk: Vec<f32> = fifo_16k.drain(..2560).collect();
            let now_ms = (f_idx * 20) as u64;
            for p in vad_sess.push_samples(&chunk) {
                for ev in vad_gate.observe_window(p, false) {
                    match ev {
                        VadEvent::SpeechDetected { .. } => {
                            speech_active = true;
                            let pre = preroll.drain_all();
                            if !pre.is_empty()
                                && let Ok(hyps) = asr.accept_audio(&AudioObservation {
                                    session_id: "live".into(),
                                    source_track_id: None,
                                    timestamp_ms: now_ms.saturating_sub(160),
                                    sample_rate_hz: 16_000,
                                    pcm_f32: pre,
                                })
                            {
                                for h in hyps {
                                    live_partials.push(h.text);
                                }
                            }
                        }
                        VadEvent::TurnSilenceReached { .. } if speech_active => {
                            speech_active = false;
                            if let Ok(Some(h)) = asr.flush_utterance(now_ms) {
                                live_hyp = h.text;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if speech_active {
                if let Ok(hyps) = asr.accept_audio(&AudioObservation {
                    session_id: "live".into(),
                    source_track_id: None,
                    timestamp_ms: now_ms,
                    sample_rate_hz: 16_000,
                    pcm_f32: chunk,
                }) {
                    for h in hyps {
                        live_partials.push(h.text);
                    }
                }
            } else {
                preroll.push(&chunk);
            }
        }
    }
    println!(
        "[PROBE Stage 3 - Chrome C libopus Stereo -> mousiki -> VAD -> Nemotron] partials={:?}, final={:?}",
        live_partials, live_hyp
    );
}

#[tokio::test]
async fn probe_whats_your_name_voip_and_vad() {
    let cache_dir = resolve_models_cache_dir(None).expect("cache dir");
    let models = ensure_mvp_models(&cache_dir, false).await.expect("ensure models");
    let backend = MetalBackend::new().expect("metal");
    let tts_model = std::sync::Arc::new(
        Ming3TtsModel::load_with_backend(backend.clone(), &models.tts_model).expect("tts model"),
    );
    let mut tts = Ming3TtsSynthesizer::new(tts_model, MingTtsConfig::default()).expect("tts");
    let asr_model = NemotronModel::load(backend, &models.asr_model).expect("asr model");
    let mut asr = NemotronAsrSession::new(
        asr_model,
        NemotronConfig {
            chunk_preset: AsrChunkPreset::Ms160,
            language: "en-US".to_string(),
        },
    )
    .expect("asr session");
    let vad_model = SileroVadModel::from_file(&models.vad_model).expect("vad");

    let build_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/audio_probe");
    fs::create_dir_all(&build_dir).unwrap();

    for phrase in [
        "What's your name?",
        "What is your name?",
        "Tell me the weather in Charlotte.",
    ] {
        let pcm_44k = tts.synthesize_clause(phrase).expect("tts phrase");
        let mut rs_44_48 = StreamingResampler::ming_to_webrtc();
        let mut mic_48k = vec![0.0f32; 24_000];
        mic_48k.extend_from_slice(&rs_44_48.process(&pcm_44k));
        mic_48k.extend_from_slice(&vec![0.0f32; 48_000]);

        let wav_path = build_dir.join("probe_phrase.wav");
        write_wav_i16(&wav_path, 48_000, &mic_48k);

        // Test BOTH Chrome WebRTC default (`-ac 1 -application voip -b:a 32k` = SILK/Hybrid!)
        // AND CELT (`-ac 2 -application audio -b:a 128k`) AND raw PCM!
        for (mode_name, ac, app, br) in [
            ("voip_mono_32k", "1", "voip", "32k"),
            ("voip_mono_64k", "1", "voip", "64k"),
            ("audio_stereo_128k", "2", "audio", "128k"),
        ] {
            let opus_path = build_dir.join(format!("probe_{mode_name}.opus"));
            let status = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-loglevel",
                    "warning",
                    "-i",
                    wav_path.to_str().unwrap(),
                    "-ar",
                    "48000",
                    "-ac",
                    ac,
                    "-c:a",
                    "libopus",
                    "-application",
                    app,
                    "-frame_duration",
                    "20",
                    "-b:a",
                    br,
                    opus_path.to_str().unwrap(),
                ])
                .status()
                .unwrap();
            assert!(status.success());

            let pkts = extract_ogg_opus_packets(&opus_path);
            let mut dec = OpusCodec48k::new().unwrap();
            let mut decoded_48k = Vec::new();
            let mut tocs = Vec::new();
            for pkt in &pkts {
                if !pkt.is_empty() && tocs.last() != Some(&pkt[0]) {
                    tocs.push(pkt[0]);
                }
                decoded_48k.extend_from_slice(&dec.decode_packet(pkt).unwrap());
            }
            let orig_rms =
                (mic_48k.iter().map(|x| x * x).sum::<f32>() / mic_48k.len() as f32).sqrt();
            let dec_rms =
                (decoded_48k.iter().map(|x| x * x).sum::<f32>() / decoded_48k.len() as f32).sqrt();

            // Run exact session.rs VAD + ASR loop!
            let mut vad_sess = vad_model.new_session();
            let mut vad_gate = VadGate::new(VadGateConfig::default());
            let mut preroll = PreRollBuffer::default_16khz();
            let mut ingress_rs = StreamingResampler::webrtc_to_asr();
            let mut fifo_16k = Vec::new();
            let mut speech_active = false;
            asr.reset_cache();
            let mut partials = Vec::new();
            let mut final_text = String::new();
            let mut vad_trace = Vec::new();

            for (f_idx, chunk_48k) in decoded_48k.chunks(960).enumerate() {
                fifo_16k.extend_from_slice(&ingress_rs.process(chunk_48k));
                while fifo_16k.len() >= 2560 {
                    let chunk: Vec<f32> = fifo_16k.drain(..2560).collect();
                    let now_ms = (f_idx * 20) as u64;
                    let mut ep_ts = None;
                    for p in vad_sess.push_samples(&chunk) {
                        if p > 0.05 {
                            vad_trace.push(format!("{:.2}", p));
                        }
                        for ev in vad_gate.observe_window(p, false) {
                            match ev {
                                VadEvent::SpeechDetected { .. } => {
                                    speech_active = true;
                                    let pre = preroll.drain_all();
                                    if !pre.is_empty()
                                        && let Ok(hyps) = asr.accept_audio(&AudioObservation {
                                            session_id: "p".into(),
                                            source_track_id: None,
                                            timestamp_ms: now_ms.saturating_sub(160),
                                            sample_rate_hz: 16_000,
                                            pcm_f32: pre,
                                        })
                                    {
                                        for h in hyps {
                                            partials.push(h.text);
                                        }
                                    }
                                }
                                VadEvent::TurnSilenceReached { .. } if speech_active => {
                                    speech_active = false;
                                    ep_ts = Some(now_ms);
                                }
                                _ => {}
                            }
                        }
                    }
                    if speech_active || ep_ts.is_some() {
                        if let Ok(hyps) = asr.accept_audio(&AudioObservation {
                            session_id: "p".into(),
                            source_track_id: None,
                            timestamp_ms: now_ms,
                            sample_rate_hz: 16_000,
                            pcm_f32: chunk,
                        }) {
                            for h in hyps {
                                partials.push(h.text);
                            }
                        }
                    } else {
                        preroll.push(&chunk);
                    }
                    if let Some(ep) = ep_ts {
                        if let Ok(Some(h)) = asr.flush_utterance(ep) {
                            final_text = h.text;
                        }
                        asr.reset_cache();
                    }
                }
            }

            // Also test full un-gated clean ASR on the exact same decoded_48k!
            asr.reset_cache();
            let mut full_rs = StreamingResampler::webrtc_to_asr();
            let full_16k = full_rs.process(&decoded_48k);
            for (ci, c16) in full_16k.chunks(2560).enumerate() {
                let _ = asr.accept_audio(&AudioObservation {
                    session_id: "full".into(),
                    source_track_id: None,
                    timestamp_ms: (ci * 160) as u64,
                    sample_rate_hz: 16_000,
                    pcm_f32: c16.to_vec(),
                });
            }
            let ungated_final = asr
                .flush_utterance(5000)
                .ok()
                .flatten()
                .map(|h| h.text)
                .unwrap_or_default();

            println!(
                "[PHRASE={phrase:?} | MODE={mode_name}] tocs={tocs:02x?} gain={:.3}x | VAD_GATED={final_text:?} (partials={partials:?}) | UNGATED={ungated_final:?} | vad={:?}",
                dec_rms / orig_rms,
                vad_trace
            );
        }
    }
}
