#![allow(clippy::needless_range_loop)]

use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use half::bf16;
use qv_kernels::gguf::GgufFile;

pub const CAMPPLUS_SAMPLE_RATE_HZ: u32 = 16_000;
pub const CAMPPLUS_FEAT_DIM: usize = 80;
pub const CAMPPLUS_EMBED_DIM: usize = 192;
pub const MING_QWEN_HIDDEN: usize = 896;

#[derive(Clone)]
struct Conv2dFused {
    weight: Vec<f32>, // [oc, ic, kh, kw]
    bias: Vec<f32>,   // [oc]
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
}

#[derive(Clone)]
struct BasicResBlock {
    conv1: Conv2dFused,
    conv2: Conv2dFused,
    shortcut: Option<Conv2dFused>,
}

#[derive(Clone)]
struct BatchNorm1dScaleShift {
    scale: Vec<f32>, // [c]
    shift: Vec<f32>, // [c]
}

#[derive(Clone)]
struct Conv1dLayer {
    weight: Vec<f32>, // [oc, ic, k]
    bias: Option<Vec<f32>>,
    oc: usize,
    ic: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

#[derive(Clone)]
struct CamDenseTdnnLayer {
    nonlinear1_bn: BatchNorm1dScaleShift,
    linear1: Conv1dLayer, // [128, in_c, 1] (fused BN2)
    cam_local: Conv1dLayer,
    cam_linear1: Conv1dLayer,
    cam_linear2: Conv1dLayer,
}

#[derive(Clone)]
struct TransitLayer {
    nonlinear_bn: BatchNorm1dScaleShift,
    linear: Conv1dLayer,
}

/// Self-contained zero-shot `CAM++` 192-dim speaker encoder + `spk_head` `[192 -> 896]` projector
/// loaded directly from `ming-3.0-tts-0.5b-q8_0.gguf` (`speaker/speaker_encoder.*` + `spk_head.*`).
///
/// Matches `CampplusEncoderComponent` (`weight_layout = Fused`,
/// `normalize_partial_segment_by_full_length = true`) + `ReferenceAudioFrontend::campplus_fbank_16k`
/// + `MingGenerator::prepare_inputs` in `audio.cpp`.
pub struct CampplusSpeakerEncoder {
    povey_window: [f32; 400],
    mel_bank: Vec<f32>, // [80 * 257]
    head_conv1: Conv2dFused,
    head_layer1: [BasicResBlock; 2],
    head_layer2: [BasicResBlock; 2],
    head_conv2: Conv2dFused,
    tdnn_linear: Conv1dLayer,
    blocks: [Vec<CamDenseTdnnLayer>; 3],
    transits: [TransitLayer; 3],
    dense_folded: Conv1dLayer, // [192, 1024, 1] with affine=false BN folded
    spk_head_w: Vec<f32>,      // [896, 192]
    spk_head_b: Vec<f32>,      // [896]
}

impl CampplusSpeakerEncoder {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let base = "speaker/speaker_encoder";
        let tname = |suffix: &str| format!("{base}.{suffix}");

        let load_conv2d = |prefix: &str,
                           oc: usize,
                           ic: usize,
                           kh: usize,
                           kw: usize,
                           sh: usize,
                           sw: usize,
                           ph: usize,
                           pw: usize|
         -> Result<Conv2dFused> {
            let w_name = format!("{prefix}.weight");
            let b_name = format!("{prefix}.bias");
            let weight = gguf.tensor_to_f32_vec(&w_name)?;
            let expected = oc * ic * kh * kw;
            if weight.len() != expected {
                bail!("CAMPPlus `{w_name}` len mismatch: expected {expected}, got {}", weight.len());
            }
            let bias = gguf.tensor_to_f32_vec(&b_name)?;
            if bias.len() != oc {
                bail!("CAMPPlus `{b_name}` len mismatch: expected {oc}, got {}", bias.len());
            }
            Ok(Conv2dFused {
                weight,
                bias,
                oc,
                ic,
                kh,
                kw,
                sh,
                sw,
                ph,
                pw,
            })
        };

        let load_res_block = |prefix: &str, use_shortcut: bool, stride_h: usize| -> Result<BasicResBlock> {
            let conv1 = load_conv2d(&format!("{prefix}.conv1"), 32, 32, 3, 3, stride_h, 1, 1, 1)?;
            let conv2 = load_conv2d(&format!("{prefix}.conv2"), 32, 32, 3, 3, 1, 1, 1, 1)?;
            let shortcut = if use_shortcut {
                Some(load_conv2d(
                    &format!("{prefix}.shortcut.0"),
                    32,
                    32,
                    1,
                    1,
                    stride_h,
                    1,
                    0,
                    0,
                )?)
            } else {
                None
            };
            Ok(BasicResBlock {
                conv1,
                conv2,
                shortcut,
            })
        };

        let load_bn1d = |prefix: &str, channels: usize, affine: bool| -> Result<BatchNorm1dScaleShift> {
            let mean = gguf.tensor_to_f32_vec(&format!("{prefix}.running_mean"))?;
            let var = gguf.tensor_to_f32_vec(&format!("{prefix}.running_var"))?;
            if mean.len() != channels || var.len() != channels {
                bail!("CAMPPlus BN `{prefix}` running stats len mismatch (expected {channels})");
            }
            let (gamma_vec, beta_vec) = if affine {
                let w = gguf.tensor_to_f32_vec(&format!("{prefix}.weight"))?;
                let b = gguf.tensor_to_f32_vec(&format!("{prefix}.bias"))?;
                if w.len() != channels || b.len() != channels {
                    bail!("CAMPPlus BN `{prefix}` affine weight/bias len mismatch");
                }
                (Some(w), Some(b))
            } else {
                (None, None)
            };

            let mut scale = vec![0.0f32; channels];
            let mut shift = vec![0.0f32; channels];
            for c in 0..channels {
                let gamma = gamma_vec.as_ref().map_or(1.0f32, |v| v[c]);
                let beta = beta_vec.as_ref().map_or(0.0f32, |v| v[c]);
                let inv = 1.0f32 / (var[c] + 1.0e-5f32).sqrt();
                scale[c] = gamma * inv;
                shift[c] = beta - mean[c] * gamma * inv;
            }
            Ok(BatchNorm1dScaleShift { scale, shift })
        };

        let load_conv1d = |prefix: &str,
                           oc: usize,
                           ic: usize,
                           k: usize,
                           stride: usize,
                           pad: usize,
                           dilation: usize,
                           allow_bias: bool|
         -> Result<Conv1dLayer> {
            let w_name = format!("{prefix}.weight");
            let b_name = format!("{prefix}.bias");
            let weight = gguf.tensor_to_f32_vec(&w_name)?;
            let expected = oc * ic * k;
            if weight.len() != expected {
                bail!("CAMPPlus `{w_name}` len mismatch: expected {expected}, got {}", weight.len());
            }
            let bias = if allow_bias && gguf.tensor_info(&b_name).is_some() {
                let b = gguf.tensor_to_f32_vec(&b_name)?;
                if b.len() != oc {
                    bail!("CAMPPlus `{b_name}` len mismatch: expected {oc}, got {}", b.len());
                }
                Some(b)
            } else {
                None
            };
            Ok(Conv1dLayer {
                weight,
                bias,
                oc,
                ic,
                k,
                stride,
                pad,
                dilation,
            })
        };

        let head_conv1 = load_conv2d(&tname("head.conv1"), 32, 1, 3, 3, 1, 1, 1, 1)?;
        let head_conv2 = load_conv2d(&tname("head.conv2"), 32, 32, 3, 3, 2, 1, 1, 1)?;
        let head_layer1 = [
            load_res_block(&tname("head.layer1.0"), true, 2)?,
            load_res_block(&tname("head.layer1.1"), false, 1)?,
        ];
        let head_layer2 = [
            load_res_block(&tname("head.layer2.0"), true, 2)?,
            load_res_block(&tname("head.layer2.1"), false, 1)?,
        ];

        let tdnn_linear = load_conv1d(&tname("xvector.tdnn.linear"), 128, 320, 5, 2, 2, 1, true)?;

        let block_layers = [12usize, 24, 16];
        let block_in_channels = [128usize, 256, 512];
        let mut blocks_vec: Vec<Vec<CamDenseTdnnLayer>> = Vec::with_capacity(3);
        let mut transits_vec: Vec<TransitLayer> = Vec::with_capacity(3);

        for b_idx in 0..3 {
            let mut layers = Vec::with_capacity(block_layers[b_idx]);
            for layer_1idx in 1..=block_layers[b_idx] {
                let in_c = block_in_channels[b_idx] + (layer_1idx - 1) * 32;
                let pfx = tname(&format!("xvector.block{}.tdnnd{layer_1idx}", b_idx + 1));
                let nonlinear1_bn = load_bn1d(&format!("{pfx}.nonlinear1.batchnorm"), in_c, true)?;
                let linear1 = load_conv1d(&format!("{pfx}.linear1"), 128, in_c, 1, 1, 0, 1, true)?;
                let pad_dil = if b_idx == 0 { 1 } else { 2 };
                let cam_local = load_conv1d(
                    &format!("{pfx}.cam_layer.linear_local"),
                    32,
                    128,
                    3,
                    1,
                    pad_dil,
                    pad_dil,
                    false,
                )?;
                let cam_linear1 =
                    load_conv1d(&format!("{pfx}.cam_layer.linear1"), 64, 128, 1, 1, 0, 1, true)?;
                let cam_linear2 =
                    load_conv1d(&format!("{pfx}.cam_layer.linear2"), 32, 64, 1, 1, 0, 1, true)?;
                layers.push(CamDenseTdnnLayer {
                    nonlinear1_bn,
                    linear1,
                    cam_local,
                    cam_linear1,
                    cam_linear2,
                });
            }
            blocks_vec.push(layers);

            let transit_in = block_in_channels[b_idx] + block_layers[b_idx] * 32;
            let transit_out = transit_in / 2;
            let tpfx = tname(&format!("xvector.transit{}", b_idx + 1));
            let nonlinear_bn = load_bn1d(&format!("{tpfx}.nonlinear.batchnorm"), transit_in, true)?;
            let linear = load_conv1d(&format!("{tpfx}.linear"), transit_out, transit_in, 1, 1, 0, 1, true)?;
            transits_vec.push(TransitLayer {
                nonlinear_bn,
                linear,
            });
        }

        // Fold `xvector.dense.nonlinear.batchnorm` (`affine = false` per `campplus_encoder.cpp:875`)
        // into `xvector.dense.linear` (`[192, 1024, 1]`).
        let mut dense_folded =
            load_conv1d(&tname("xvector.dense.linear"), CAMPPLUS_EMBED_DIM, 1024, 1, 1, 0, 1, false)?;
        let dense_bn = load_bn1d(
            &tname("xvector.dense.nonlinear.batchnorm"),
            CAMPPLUS_EMBED_DIM,
            false,
        )?;
        let mut dense_bias = vec![0.0f32; CAMPPLUS_EMBED_DIM];
        for oc in 0..CAMPPLUS_EMBED_DIM {
            let s = dense_bn.scale[oc];
            let row = &mut dense_folded.weight[oc * 1024..(oc + 1) * 1024];
            for w in row {
                *w *= s;
            }
            dense_bias[oc] = dense_bn.shift[oc];
        }
        dense_folded.bias = Some(dense_bias);

        let spk_head_w = gguf.tensor_to_f32_vec("spk_head.weight")?;
        let spk_head_b = gguf.tensor_to_f32_vec("spk_head.bias")?;
        if spk_head_w.len() != MING_QWEN_HIDDEN * CAMPPLUS_EMBED_DIM
            || spk_head_b.len() != MING_QWEN_HIDDEN
        {
            bail!(
                "unexpected `spk_head` dimensions in Ming 3.0 TTS GGUF: w={}, b={}",
                spk_head_w.len(),
                spk_head_b.len()
            );
        }

        let blocks: [Vec<CamDenseTdnnLayer>; 3] = blocks_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 3 CAMPPlus blocks"))?;
        let transits: [TransitLayer; 3] = transits_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 3 CAMPPlus transits"))?;

        Ok(Self {
            povey_window: make_povey_window_400(),
            mel_bank: make_kaldi_float_mel_filterbank(16_000, 512, 80, 20.0, 0.0),
            head_conv1,
            head_layer1,
            head_layer2,
            head_conv2,
            tdnn_linear,
            blocks,
            transits,
            dense_folded,
            spk_head_w,
            spk_head_b,
        })
    }

    /// Computes Kaldi 80-dim Povey fbank features (`[frames, 80]`) from 16 kHz mono float PCM (`[-1, 1]`).
    pub fn compute_fbank_16k(&self, waveform_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        const WIN_SIZE: usize = 400;
        const WIN_SHIFT: usize = 160;
        const FFT_SIZE: usize = 512;
        const FREQ_BINS: usize = FFT_SIZE / 2 + 1; // 257
        const PREEMPH: f32 = 0.97;

        if waveform_16k.len() < WIN_SIZE {
            bail!(
                "reference audio too short for CAMPPlus: need >= 25 ms (400 samples @ 16 kHz), got {}",
                waveform_16k.len()
            );
        }

        let frames = 1 + (waveform_16k.len() - WIN_SIZE) / WIN_SHIFT;
        let mut features = vec![0.0f32; frames * CAMPPLUS_FEAT_DIM];
        let mut frame_buf = [0.0f32; WIN_SIZE];
        let mut fft_re = [0.0f32; FFT_SIZE];
        let mut fft_im = [0.0f32; FFT_SIZE];
        let mut power_spec = [0.0f32; FREQ_BINS];

        for f in 0..frames {
            let start = f * WIN_SHIFT;
            let mut mean = 0.0f32;
            for i in 0..WIN_SIZE {
                let s = waveform_16k[start + i];
                frame_buf[i] = s;
                mean += s;
            }
            mean /= WIN_SIZE as f32;
            for v in &mut frame_buf {
                *v -= mean;
            }
            for i in (1..WIN_SIZE).rev() {
                frame_buf[i] -= PREEMPH * frame_buf[i - 1];
            }
            frame_buf[0] -= PREEMPH * frame_buf[0];

            fft_re.fill(0.0);
            fft_im.fill(0.0);
            for i in 0..WIN_SIZE {
                fft_re[i] = frame_buf[i] * self.povey_window[i];
            }

            fft_512_in_place(&mut fft_re, &mut fft_im);
            for k in 0..FREQ_BINS {
                power_spec[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
            }

            let out_row = &mut features[f * CAMPPLUS_FEAT_DIM..(f + 1) * CAMPPLUS_FEAT_DIM];
            for mel in 0..CAMPPLUS_FEAT_DIM {
                let bank_row = &self.mel_bank[mel * FREQ_BINS..(mel + 1) * FREQ_BINS];
                let mut energy = 0.0f32;
                for k in 0..FREQ_BINS {
                    energy += power_spec[k] * bank_row[k];
                }
                out_row[mel] = energy.max(f32::EPSILON).ln();
            }
        }

        // Cepstral mean normalization across time per mel bin
        let inv_frames = 1.0f32 / (frames as f32);
        for mel in 0..CAMPPLUS_FEAT_DIM {
            let mut sum = 0.0f32;
            for f in 0..frames {
                sum += features[f * CAMPPLUS_FEAT_DIM + mel];
            }
            let mean = sum * inv_frames;
            for f in 0..frames {
                features[f * CAMPPLUS_FEAT_DIM + mel] -= mean;
            }
        }

        Ok((features, frames))
    }

    /// Runs `CAMPPlus` on `[frames, 80]` fbank features, returning `[192]` speaker embedding.
    pub fn embed_from_fbank(&self, features: &[f32], frames: usize) -> Result<[f32; CAMPPLUS_EMBED_DIM]> {
        if frames == 0 || features.len() != frames * CAMPPLUS_FEAT_DIM {
            bail!(
                "CAMPPlus feature shape mismatch: len={}, expected {}",
                features.len(),
                frames * CAMPPLUS_FEAT_DIM
            );
        }

        // Transpose `[frames, 80]` -> `[C=1, H=80, W=frames]`
        let mut x4 = vec![0.0f32; CAMPPLUS_FEAT_DIM * frames];
        for t in 0..frames {
            for d in 0..CAMPPLUS_FEAT_DIM {
                x4[d * frames + t] = features[t * CAMPPLUS_FEAT_DIM + d];
            }
        }

        let mut h_dim = CAMPPLUS_FEAT_DIM;
        let w_dim = frames;
        x4 = conv2d_forward(&x4, h_dim, w_dim, &self.head_conv1, true);
        x4 = res_block_forward(&x4, &mut h_dim, w_dim, &self.head_layer1[0]);
        x4 = res_block_forward(&x4, &mut h_dim, w_dim, &self.head_layer1[1]);
        x4 = res_block_forward(&x4, &mut h_dim, w_dim, &self.head_layer2[0]);
        x4 = res_block_forward(&x4, &mut h_dim, w_dim, &self.head_layer2[1]);
        x4 = conv2d_forward(&x4, h_dim, w_dim, &self.head_conv2, true);
        h_dim = (h_dim + 2 * self.head_conv2.ph - self.head_conv2.kh) / self.head_conv2.sh + 1;

        // Reshape `[32, h_dim=10, w_dim=frames]` -> `[C=320, T=frames]` (contiguous in memory!)
        let mut channels = 32 * h_dim;
        let mut time_steps = w_dim;
        let (mut x, new_t) = conv1d_forward(&x4, channels, time_steps, &self.tdnn_linear, true);
        channels = 128;
        time_steps = new_t;

        for b_idx in 0..3 {
            for layer in &self.blocks[b_idx] {
                let h_bn = bn1d_relu(&x, channels, time_steps, &layer.nonlinear1_bn);
                let (h, _) = conv1d_forward(&h_bn, channels, time_steps, &layer.linear1, true);
                let (local, _) = conv1d_forward(&h, 128, time_steps, &layer.cam_local, false);

                // `context = avg_pool_repeat(h, seg=100, normalize_partial_by_full_len=true) + global_avg(h)`
                let ctx = cam_context_128(&h, time_steps, 100);
                let (gate, _) = conv1d_forward(&ctx, 128, time_steps, &layer.cam_linear1, true);
                let (mut att, _) = conv1d_forward(&gate, 64, time_steps, &layer.cam_linear2, false);
                for (a, &loc) in att.iter_mut().zip(local.iter()) {
                    let sig = 1.0f32 / (1.0f32 + (-*a).exp());
                    *a = loc * sig;
                }

                // Channel concat `[channels, time_steps]` + `[32, time_steps]` -> `[channels + 32, time_steps]`
                x.extend_from_slice(&att);
                channels += 32;
            }

            let tr = &self.transits[b_idx];
            let x_bn = bn1d_relu(&x, channels, time_steps, &tr.nonlinear_bn);
            let (x_next, _) = conv1d_forward(&x_bn, channels, time_steps, &tr.linear, false);
            x = x_next;
            channels /= 2;
        }

        // `fused == true` => `x = relu(x)` (`out_nonlinear.batchnorm` was folded into `transit3.linear`)
        for v in &mut x {
            *v = v.max(0.0);
        }

        // `stats_pool(x, channels=512, time_steps)` -> `[1024]` (`[mean(512), unbiased_std(512)]`)
        let mut pooled = vec![0.0f32; channels * 2];
        let inv_t = 1.0f32 / (time_steps as f32);
        let bessel = if time_steps > 1 {
            (time_steps as f32) / ((time_steps - 1) as f32)
        } else {
            1.0f32
        };
        for c in 0..channels {
            let row = &x[c * time_steps..(c + 1) * time_steps];
            let mean = row.iter().copied().sum::<f32>() * inv_t;
            let mut sq_sum = 0.0f32;
            for &v in row {
                let d = v - mean;
                sq_sum += d * d;
            }
            let var = (sq_sum * inv_t * bessel).max(0.0);
            pooled[c] = mean;
            pooled[channels + c] = var.sqrt();
        }

        let (dense_out, _) = conv1d_forward(&pooled, channels * 2, 1, &self.dense_folded, false);
        let mut emb = [0.0f32; CAMPPLUS_EMBED_DIM];
        emb.copy_from_slice(&dense_out[..CAMPPLUS_EMBED_DIM]);
        Ok(emb)
    }

    /// Projects `[192]` speaker vector through `Bf16Round -> spk_head -> Bf16Round` (`[896]`),
    /// matching `MingGenerator::prepare_inputs` in `audio.cpp/src/models/ming3_tts/generator.cpp:157-180`.
    pub fn project_speaker_to_qwen(&self, spk_192: &[f32; CAMPPLUS_EMBED_DIM]) -> Vec<f32> {
        let mut spk_bf16 = [0.0f32; CAMPPLUS_EMBED_DIM];
        for i in 0..CAMPPLUS_EMBED_DIM {
            spk_bf16[i] = bf16::from_f32(spk_192[i]).to_f32();
        }

        let mut proj = vec![0.0f32; MING_QWEN_HIDDEN];
        for r in 0..MING_QWEN_HIDDEN {
            let w_row = &self.spk_head_w[r * CAMPPLUS_EMBED_DIM..(r + 1) * CAMPPLUS_EMBED_DIM];
            let mut acc = self.spk_head_b[r];
            for c in 0..CAMPPLUS_EMBED_DIM {
                acc += w_row[c] * spk_bf16[c];
            }
            proj[r] = bf16::from_f32(acc).to_f32();
        }
        proj
    }

    /// Full pipeline: `16 kHz mono PCM -> Kaldi Povey fbank -> CAM++ [192] -> spk_head [896]`.
    pub fn encode_waveform_16k(&self, waveform_16k: &[f32]) -> Result<([f32; CAMPPLUS_EMBED_DIM], Vec<f32>)> {
        let (fbank, frames) = self.compute_fbank_16k(waveform_16k)?;
        let spk_192 = self.embed_from_fbank(&fbank, frames)?;
        let proj_896 = self.project_speaker_to_qwen(&spk_192);
        Ok((spk_192, proj_896))
    }

    /// Loads any PCM16/24/32 or Float32 WAV file, mixes to mono, resamples to 16 kHz, and extracts
    /// `(speaker_192, projected_qwen_896)`.
    pub fn encode_wav_file(&self, wav_path: &Path) -> Result<([f32; CAMPPLUS_EMBED_DIM], Vec<f32>)> {
        let pcm_16k = load_wav_mono_16k(wav_path)?;
        self.encode_waveform_16k(&pcm_16k)
    }
}

/// Loads a reference audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`/`.aac` — mono or multi-channel)
/// and returns mono `f32` samples resampled to `16,000 Hz`.
pub fn load_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read reference audio {}", path.display()))?;
    let ext_hint = path.extension().and_then(|e| e.to_str());
    let (mono, sr) = decode_wav_mono(&bytes)
        .or_else(|_| decode_symphonia_mono(&bytes, ext_hint))
        .with_context(|| format!("failed to decode reference audio {}", path.display()))?;
    resample_mono_sinc_hann(&mono, sr, CAMPPLUS_SAMPLE_RATE_HZ)
}

/// Resamples mono `f32` audio from `in_rate` to `out_rate` using a Hann-windowed sinc filter
/// (`lowpass_filter_width = 6, rolloff = 0.99`, matching `torchaudio` `sinc_interp_hann`).
pub fn resample_mono_sinc_hann(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>> {
    if in_rate == 0 || out_rate == 0 {
        bail!("sample rates must be > 0");
    }
    if input.is_empty() || in_rate == out_rate {
        return Ok(input.to_vec());
    }

    let gcd = gcd_u32(in_rate, out_rate);
    let orig_freq = (in_rate / gcd) as isize;
    let new_freq = (out_rate / gcd) as isize;

    let lowpass_filter_width = 6isize;
    let rolloff = 0.99f64;
    let base_freq = (orig_freq.min(new_freq) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64) * (orig_freq as f64) / base_freq).ceil() as isize;

    let out_len = ((input.len() as u64) * (new_freq as u64)).div_ceil(orig_freq as u64) as usize;
    let mut output = vec![0.0f32; out_len];

    // Precompute `[new_freq, 2 * width + 1]` polyphase filter table
    let kernel_len = (2 * width + 1) as usize;
    let mut kernels = vec![0.0f32; (new_freq as usize) * kernel_len];
    let scale = base_freq / (orig_freq as f64);

    for phase in 0..new_freq {
        let row = &mut kernels[(phase as usize) * kernel_len..(phase as usize + 1) * kernel_len];
        for (idx, k) in (-width..=width).enumerate() {
            // Input offset relative to `floor(phase * orig / new)`
            let t_scaled = (-(phase as f64) / (new_freq as f64) + (k as f64)) * base_freq
                / (orig_freq as f64);
            let win_pos = t_scaled / (lowpass_filter_width as f64);
            if win_pos.abs() >= 1.0 {
                row[idx] = 0.0;
            } else {
                let window = 0.5 * (1.0 + (std::f64::consts::PI * win_pos).cos());
                let sinc = if t_scaled.abs() < 1e-12 {
                    1.0
                } else {
                    let x = std::f64::consts::PI * t_scaled;
                    x.sin() / x
                };
                row[idx] = (window * sinc * scale) as f32;
            }
        }
    }

    let n_in = input.len() as isize;
    for (out_idx, out_slot) in output.iter_mut().enumerate() {
        let num = (out_idx as isize) * orig_freq;
        let center = num / new_freq;
        let phase = (num % new_freq) as usize;
        let row = &kernels[phase * kernel_len..(phase + 1) * kernel_len];

        let mut acc = 0.0f32;
        for (idx, k) in (-width..=width).enumerate() {
            let src_i = center + k;
            if src_i >= 0 && src_i < n_in {
                acc += input[src_i as usize] * row[idx];
            }
        }
        *out_slot = acc;
    }

    Ok(output)
}

fn decode_wav_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("not a valid RIFF WAVE file");
    }

    let mut fmt_tag: u16 = 0;
    let mut channels: usize = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_size).min(bytes.len());
        let body = &bytes[body_start..body_end];

        if chunk_id == b"fmt " && body.len() >= 16 {
            let raw_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            fmt_tag = if raw_tag == 0xFFFE && body.len() >= 26 {
                u16::from_le_bytes([body[24], body[25]])
            } else {
                raw_tag
            };
        } else if chunk_id == b"data" {
            data_slice = Some(body);
            break;
        }

        pos = body_end + (chunk_size & 1);
    }

    let data = data_slice.context("WAV file missing `data` chunk")?;
    if channels == 0 || sample_rate == 0 {
        bail!("invalid WAV `fmt ` metadata: channels={channels}, sample_rate={sample_rate}");
    }

    let interleaved: Vec<f32> = match (fmt_tag, bits_per_sample) {
        (1, 8) => data.iter().map(|&u| ((u as f32) - 128.0) / 128.0).collect(),
        (1, 16) => data
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect(),
        (1, 24) => data
            .chunks_exact(3)
            .map(|c| {
                let v = ((c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16)) << 8 >> 8;
                (v as f32) / 8_388_608.0
            })
            .collect(),
        (1, 32) => data
            .chunks_exact(4)
            .map(|c| (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32) / 2_147_483_648.0)
            .collect(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
            .collect(),
        (3, 64) => data
            .chunks_exact(8)
            .map(|c| {
                f64::from_le_bytes(c.try_into().unwrap()).clamp(-1.0, 1.0) as f32
            })
            .collect(),
        (tag, bps) => bail!("unsupported WAV format tag={tag}, bits_per_sample={bps}"),
    };

    if interleaved.is_empty() {
        bail!("reference WAV contains zero audio samples");
    }
    if channels == 1 {
        return Ok((interleaved, sample_rate));
    }

    let frames = interleaved.len() / channels;
    let inv_ch = 1.0f32 / (channels as f32);
    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(channels) {
        mono.push(frame.iter().copied().sum::<f32>() * inv_ch);
    }
    Ok((mono, sample_rate))
}

fn decode_symphonia_mono(bytes: &[u8], ext_hint: Option<&str>) -> Result<(Vec<f32>, u32)> {
    use std::io::Cursor;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("unsupported or corrupt compressed audio container")?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("no decodable audio track found")?;
    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("failed to initialize pure-Rust Symphonia audio decoder")?;

    let mut mono_samples = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => return Err(anyhow::Error::new(err)),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(anyhow::Error::new(err)),
        };
        let spec = *decoded.spec();
        if sample_rate == 0 {
            sample_rate = spec.rate;
        }
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let mut sbuf = SampleBuffer::<f32>::new(frames as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let raw = sbuf.samples();
        if channels == 1 {
            mono_samples.extend_from_slice(raw);
        } else {
            let inv_ch = 1.0f32 / (channels as f32);
            for frame in raw.chunks_exact(channels) {
                mono_samples.push(frame.iter().copied().sum::<f32>() * inv_ch);
            }
        }
    }

    if mono_samples.is_empty() || sample_rate == 0 {
        bail!("decoded zero audio samples from reference audio");
    }
    Ok((mono_samples, sample_rate))
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn make_povey_window_400() -> [f32; 400] {
    let mut win = [0.0f32; 400];
    for (i, w) in win.iter_mut().enumerate() {
        let hann = 0.5f32 - 0.5f32 * (2.0f32 * PI * (i as f32) / 399.0f32).cos();
        *w = hann.max(0.0).powf(0.85f32);
    }
    win
}

/// Exact match to `make_float_mel_filterbank` in `audio.cpp/src/framework/audio/kaldi_fbank.cpp:156-181`.
fn make_kaldi_float_mel_filterbank(
    sample_rate: usize,
    fft_size: usize,
    num_mels: usize,
    low_frequency: f32,
    mut high_frequency: f32,
) -> Vec<f32> {
    let filtered_bins = fft_size / 2;
    let nyquist = 0.5f32 * (sample_rate as f32);
    if high_frequency <= 0.0 {
        high_frequency += nyquist;
    }
    let bin_width = (sample_rate as f32) / (fft_size as f32);
    let mel_low = 1127.0f32 * (1.0f32 + low_frequency / 700.0f32).ln();
    let mel_high = 1127.0f32 * (1.0f32 + high_frequency / 700.0f32).ln();
    let mel_delta = (mel_high - mel_low) / ((num_mels + 1) as f32);
    let stride = filtered_bins + 1;
    let mut bank = vec![0.0f32; num_mels * stride];
    for mel_bin in 0..num_mels {
        let left = mel_low + (mel_bin as f32) * mel_delta;
        let center = mel_low + ((mel_bin + 1) as f32) * mel_delta;
        let right = mel_low + ((mel_bin + 2) as f32) * mel_delta;
        for fft_bin in 0..filtered_bins {
            let freq = bin_width * (fft_bin as f32);
            let mel = 1127.0f32 * (1.0f32 + freq / 700.0f32).ln();
            let rising = (mel - left) / (center - left).max(1.0e-12f32);
            let falling = (right - mel) / (right - center).max(1.0e-12f32);
            bank[mel_bin * stride + fft_bin] = rising.min(falling).max(0.0f32);
        }
    }
    bank
}

fn fft_512_in_place(re: &mut [f32; 512], im: &mut [f32; 512]) {
    // Bit-reversal permutation for N = 512 = 2^9
    let mut j = 0usize;
    for i in 1..512usize {
        let mut bit = 256usize;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= 512 {
        let half = len >> 1;
        let ang = -2.0f64 * std::f64::consts::PI / (len as f64);
        let (wlen_s, wlen_c) = ang.sin_cos();
        for start in (0..512).step_by(len) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let vr = (re[v_idx] as f64) * wr - (im[v_idx] as f64) * wi;
                let vi = (re[v_idx] as f64) * wi + (im[v_idx] as f64) * wr;
                let ur = re[u_idx] as f64;
                let ui = im[u_idx] as f64;
                re[u_idx] = (ur + vr) as f32;
                im[u_idx] = (ui + vi) as f32;
                re[v_idx] = (ur - vr) as f32;
                im[v_idx] = (ui - vi) as f32;
                let next_wr = wr * wlen_c - wi * wlen_s;
                wi = wr * wlen_s + wi * wlen_c;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

fn conv2d_forward(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    conv: &Conv2dFused,
    apply_relu: bool,
) -> Vec<f32> {
    let out_h = (in_h + 2 * conv.ph - conv.kh) / conv.sh + 1;
    let out_w = (in_w + 2 * conv.pw - conv.kw) / conv.sw + 1;
    let mut out = vec![0.0f32; conv.oc * out_h * out_w];
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let k_hw = conv.kh * conv.kw;

    for oc in 0..conv.oc {
        let out_plane = &mut out[oc * out_hw..(oc + 1) * out_hw];
        out_plane.fill(conv.bias[oc]);

        for ic in 0..conv.ic {
            let in_plane = &input[ic * in_hw..(ic + 1) * in_hw];
            let w_kernel = &conv.weight[(oc * conv.ic + ic) * k_hw..(oc * conv.ic + ic + 1) * k_hw];
            for oh in 0..out_h {
                let ih_base = (oh * conv.sh) as isize - (conv.ph as isize);
                for kh in 0..conv.kh {
                    let ih = ih_base + (kh as isize);
                    if ih < 0 || ih >= (in_h as isize) {
                        continue;
                    }
                    let in_row = &in_plane[(ih as usize) * in_w..((ih as usize) + 1) * in_w];
                    let out_row = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                    for kw in 0..conv.kw {
                        let w_val = w_kernel[kh * conv.kw + kw];
                        let kw_isize = kw as isize - (conv.pw as isize);
                        if conv.sw == 1 {
                            let ow_start = (-kw_isize).max(0) as usize;
                            let ow_end = ((in_w as isize) - kw_isize).min(out_w as isize).max(0) as usize;
                            for ow in ow_start..ow_end {
                                let iw = (ow as isize + kw_isize) as usize;
                                out_row[ow] += w_val * in_row[iw];
                            }
                        } else {
                            for (ow, dst) in out_row.iter_mut().enumerate() {
                                let iw = (ow * conv.sw) as isize + kw_isize;
                                if iw >= 0 && iw < (in_w as isize) {
                                    *dst += w_val * in_row[iw as usize];
                                }
                            }
                        }
                    }
                }
            }
        }

        if apply_relu {
            for v in out_plane {
                *v = v.max(0.0);
            }
        }
    }
    out
}

fn res_block_forward(
    input: &[f32],
    h_io: &mut usize,
    w: usize,
    block: &BasicResBlock,
) -> Vec<f32> {
    let in_h = *h_io;
    let out_h = (in_h + 2 * block.conv1.ph - block.conv1.kh) / block.conv1.sh + 1;
    let mid = conv2d_forward(input, in_h, w, &block.conv1, true);
    let mut main = conv2d_forward(&mid, out_h, w, &block.conv2, false);
    if let Some(sc) = &block.shortcut {
        let short = conv2d_forward(input, in_h, w, sc, false);
        for (m, &s) in main.iter_mut().zip(short.iter()) {
            *m = (*m + s).max(0.0);
        }
    } else {
        for (m, &s) in main.iter_mut().zip(input.iter()) {
            *m = (*m + s).max(0.0);
        }
    }
    *h_io = out_h;
    main
}

fn bn1d_relu(
    input: &[f32],
    channels: usize,
    time_steps: usize,
    bn: &BatchNorm1dScaleShift,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * time_steps];
    for c in 0..channels {
        let s = bn.scale[c];
        let b = bn.shift[c];
        let src = &input[c * time_steps..(c + 1) * time_steps];
        let dst = &mut out[c * time_steps..(c + 1) * time_steps];
        for (d, &x) in dst.iter_mut().zip(src.iter()) {
            *d = (x * s + b).max(0.0);
        }
    }
    out
}

fn conv1d_forward(
    input: &[f32],
    in_c: usize,
    time_steps: usize,
    conv: &Conv1dLayer,
    apply_relu: bool,
) -> (Vec<f32>, usize) {
    debug_assert_eq!(in_c, conv.ic);
    let out_t = (time_steps + 2 * conv.pad - conv.dilation * (conv.k - 1) - 1) / conv.stride + 1;
    let mut out = vec![0.0f32; conv.oc * out_t];

    if conv.k == 1 && conv.stride == 1 && conv.pad == 0 && conv.dilation == 1 {
        for oc in 0..conv.oc {
            let init = conv.bias.as_ref().map_or(0.0f32, |b| b[oc]);
            let dst = &mut out[oc * out_t..(oc + 1) * out_t];
            dst.fill(init);
            let w_row = &conv.weight[oc * conv.ic..(oc + 1) * conv.ic];
            for (ic, &w) in w_row.iter().enumerate() {
                let src = &input[ic * time_steps..(ic + 1) * time_steps];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += w * s;
                }
            }
            if apply_relu {
                for d in dst {
                    *d = d.max(0.0);
                }
            }
        }
        return (out, out_t);
    }

    for oc in 0..conv.oc {
        let init = conv.bias.as_ref().map_or(0.0f32, |b| b[oc]);
        let dst = &mut out[oc * out_t..(oc + 1) * out_t];
        dst.fill(init);
        for ic in 0..conv.ic {
            let src = &input[ic * time_steps..(ic + 1) * time_steps];
            let w_k = &conv.weight[(oc * conv.ic + ic) * conv.k..(oc * conv.ic + ic + 1) * conv.k];
            for (k_idx, &w) in w_k.iter().enumerate() {
                let offset = (k_idx * conv.dilation) as isize - (conv.pad as isize);
                for (ot, d) in dst.iter_mut().enumerate() {
                    let it = (ot * conv.stride) as isize + offset;
                    if it >= 0 && it < (time_steps as isize) {
                        *d += w * src[it as usize];
                    }
                }
            }
        }
        if apply_relu {
            for d in dst {
                *d = d.max(0.0);
            }
        }
    }
    (out, out_t)
}

fn cam_context_128(h: &[f32], time_steps: usize, seg_len: usize) -> Vec<f32> {
    let mut ctx = vec![0.0f32; 128 * time_steps];
    let inv_t = 1.0f32 / (time_steps as f32);
    let inv_seg = 1.0f32 / (seg_len as f32);

    for c in 0..128 {
        let src = &h[c * time_steps..(c + 1) * time_steps];
        let dst = &mut ctx[c * time_steps..(c + 1) * time_steps];
        let global_mean = src.iter().copied().sum::<f32>() * inv_t;

        let mut begin = 0usize;
        while begin < time_steps {
            let end = (begin + seg_len).min(time_steps);
            // `normalize_partial_segment_by_full_length = true` divides even the final partial
            // segment sum by `seg_len` (`100.0`), matching `campplus_encoder.cpp:427-440`!
            let seg_avg = src[begin..end].iter().copied().sum::<f32>() * inv_seg;
            let val = seg_avg + global_mean;
            dst[begin..end].fill(val);
            begin = end;
        }
    }
    ctx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_decoder_and_resampler_preserve_sine_tone() {
        // Synthesize a 0.25s 440 Hz PCM16 stereo WAV @ 48 kHz in memory and verify decode + 16 kHz resample
        let sr = 48_000u32;
        let frames = 12_000usize;
        let mut wav = Vec::new();
        let data_bytes = (frames * 2 * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());

        for i in 0..frames {
            let t = (i as f32) / (sr as f32);
            let s = ((2.0 * PI * 440.0 * t).sin() * 16_000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let (mono_48k, parsed_sr) = decode_wav_mono(&wav).unwrap();
        assert_eq!(parsed_sr, 48_000);
        assert_eq!(mono_48k.len(), frames);

        let mono_16k = resample_mono_sinc_hann(&mono_48k, 48_000, 16_000).unwrap();
        assert_eq!(mono_16k.len(), 4_000);
        let rms = (mono_16k.iter().map(|x| x * x).sum::<f32>() / (mono_16k.len() as f32)).sqrt();
        assert!((rms - 0.3535).abs() < 0.02, "unexpected resampled sine RMS {rms}");
    }
}
