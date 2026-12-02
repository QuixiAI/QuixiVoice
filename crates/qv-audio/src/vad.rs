use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use qv_core::{BargeInMode, TurnTakingSessionConfig};
use serde::Deserialize;

use crate::{
    SILERO_VAD_CONTEXT_SAMPLES, SILERO_VAD_END_THRESHOLD, SILERO_VAD_START_THRESHOLD,
    SILERO_VAD_WINDOW_SAMPLES,
};

#[derive(Debug, Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Immutable BN-fused Silero VAD v5 weights loaded from `silero-vad-v5.safetensors`.
/// Shareable across sessions via `Arc<SileroVadModel>`.
#[derive(Debug, Clone)]
pub struct SileroVadModel {
    stft_weight: Vec<f32>, // [258, 1, 256]
    enc0_w: Vec<f32>,      // [128, 129, 3]
    enc0_b: Vec<f32>,      // [128]
    enc1_w: Vec<f32>,      // [64, 128, 3]
    enc1_b: Vec<f32>,      // [64]
    enc2_w: Vec<f32>,      // [64, 64, 3]
    enc2_b: Vec<f32>,      // [64]
    enc3_w: Vec<f32>,      // [128, 64, 3]
    enc3_b: Vec<f32>,      // [128]
    lstm_w_ih: Vec<f32>,   // [512, 128]
    lstm_b_ih: Vec<f32>,   // [512]
    lstm_w_hh: Vec<f32>,   // [512, 128]
    lstm_b_hh: Vec<f32>,   // [512]
    out_w: Vec<f32>,       // [1, 128, 1]
    out_b: f32,            // [1]
}

impl SileroVadModel {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read Silero VAD safetensors at {}", path.display()))?;
        Self::from_safetensors_bytes(&bytes)
    }

    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            bail!("safetensors buffer too small ({} bytes)", bytes.len());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let header_end = 8usize
            .checked_add(header_len)
            .context("safetensors header length overflow")?;
        if header_end > bytes.len() {
            bail!("safetensors header exceeds file length");
        }

        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..header_end])
                .context("invalid JSON header in safetensors")?;
        let data_section = &bytes[header_end..];

        let extract = |name: &str, expected_shape: &[usize]| -> Result<Vec<f32>> {
            let val = raw_map
                .get(name)
                .with_context(|| format!("missing tensor `{name}` in Silero safetensors"))?;
            let info: TensorHeader = serde_json::from_value(val.clone())
                .with_context(|| format!("invalid header for tensor `{name}`"))?;
            if info.dtype != "F32" {
                bail!("expected F32 for `{name}`, got {}", info.dtype);
            }
            if info.shape != expected_shape {
                bail!(
                    "shape mismatch for `{name}`: expected {expected_shape:?}, got {:?}",
                    info.shape
                );
            }
            let [start, end] = info.data_offsets;
            if end > data_section.len() || start > end || (end - start) % 4 != 0 {
                bail!("invalid data_offsets {start}..{end} for `{name}`");
            }
            let floats: Vec<f32> = data_section[start..end]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let expected_elems: usize = expected_shape.iter().product();
            if floats.len() != expected_elems {
                bail!(
                    "element count mismatch for `{name}`: expected {expected_elems}, got {}",
                    floats.len()
                );
            }
            Ok(floats)
        };

        let out_b_vec = extract("decoder.output.bias", &[1])?;

        Ok(Self {
            stft_weight: extract("stft.conv.weight", &[258, 1, 256])?,
            enc0_w: extract("encoder.0.conv.weight", &[128, 129, 3])?,
            enc0_b: extract("encoder.0.conv.bias", &[128])?,
            enc1_w: extract("encoder.1.conv.weight", &[64, 128, 3])?,
            enc1_b: extract("encoder.1.conv.bias", &[64])?,
            enc2_w: extract("encoder.2.conv.weight", &[64, 64, 3])?,
            enc2_b: extract("encoder.2.conv.bias", &[64])?,
            enc3_w: extract("encoder.3.conv.weight", &[128, 64, 3])?,
            enc3_b: extract("encoder.3.conv.bias", &[128])?,
            lstm_w_ih: extract("decoder.lstm.weight_ih_l0", &[512, 128])?,
            lstm_b_ih: extract("decoder.lstm.bias_ih_l0", &[512])?,
            lstm_w_hh: extract("decoder.lstm.weight_hh_l0", &[512, 128])?,
            lstm_b_hh: extract("decoder.lstm.bias_hh_l0", &[512])?,
            out_w: extract("decoder.output.weight", &[1, 128, 1])?,
            out_b: out_b_vec[0],
        })
    }

    pub fn new_session(&self) -> SileroVadSession<'_> {
        SileroVadSession::new(self)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-50.0, 50.0);
    1.0 / (1.0 + (-clamped).exp())
}

#[allow(clippy::too_many_arguments)]
fn conv1d_k3_pad1_relu(
    input: &[f32],
    c_in: usize,
    l_in: usize,
    weights: &[f32],
    biases: &[f32],
    c_out: usize,
    stride: usize,
    out: &mut [f32],
) -> usize {
    let l_out = (l_in + 2 - 3) / stride + 1;
    for (co, &bias) in biases.iter().enumerate().take(c_out) {
        let w_co = co * c_in * 3;
        for t in 0..l_out {
            let mut acc = bias;
            let in_base = (t * stride) as isize - 1;
            for ci in 0..c_in {
                let w_ci = w_co + ci * 3;
                let x_ci = ci * l_in;
                for k in 0..3isize {
                    let idx = in_base + k;
                    if idx >= 0 && (idx as usize) < l_in {
                        acc += weights[w_ci + k as usize] * input[x_ci + idx as usize];
                    }
                }
            }
            out[co * l_out + t] = acc.max(0.0);
        }
    }
    l_out
}

/// Per-session stateful Silero VAD v5 stream (retains 64-sample STFT context + 128-d LSTM state).
#[derive(Debug, Clone)]
pub struct SileroVadSession<'a> {
    model: &'a SileroVadModel,
    context: [f32; SILERO_VAD_CONTEXT_SAMPLES],
    lstm_h: [f32; 128],
    lstm_c: [f32; 128],
    pending_pcm: Vec<f32>,
}

impl<'a> SileroVadSession<'a> {
    pub fn new(model: &'a SileroVadModel) -> Self {
        Self {
            model,
            context: [0.0; SILERO_VAD_CONTEXT_SAMPLES],
            lstm_h: [0.0; 128],
            lstm_c: [0.0; 128],
            pending_pcm: Vec::with_capacity(SILERO_VAD_WINDOW_SAMPLES * 2),
        }
    }

    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.lstm_h.fill(0.0);
        self.lstm_c.fill(0.0);
        self.pending_pcm.clear();
    }

    /// Evaluates one exact 512-sample (32 ms @ 16 kHz) frame and returns speech probability in `[0, 1]`.
    pub fn step_window(&mut self, window_512: &[f32; SILERO_VAD_WINDOW_SAMPLES]) -> f32 {
        // 1. Prepend 64-sample context + 512 samples = 576, then right-reflect-pad 64 -> 640
        let mut padded = [0.0f32; 640];
        padded[0..64].copy_from_slice(&self.context);
        padded[64..576].copy_from_slice(window_512);
        self.context.copy_from_slice(&window_512[512 - 64..512]);
        for i in 0..64 {
            padded[576 + i] = padded[576 - 2 - i];
        }

        // 2. Forward STFT Conv1d(1, 258, k=256, stride=128) -> magnitude [129, 4]
        let mut mag = [0.0f32; 129 * 4];
        for bin in 0..129 {
            let real_w = &self.model.stft_weight[bin * 256..(bin + 1) * 256];
            let imag_w = &self.model.stft_weight[(129 + bin) * 256..(130 + bin) * 256];
            for t in 0..4 {
                let slice = &padded[t * 128..t * 128 + 256];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for i in 0..256 {
                    let s = slice[i];
                    re += real_w[i] * s;
                    im += imag_w[i] * s;
                }
                mag[bin * 4 + t] = re.hypot(im);
            }
        }

        // 3. Four BN-fused encoder Conv1d + ReLU blocks: [129,4] -> [128,4] -> [64,2] -> [64,1] -> [128,1]
        let mut buf_a = [0.0f32; 128 * 4];
        let mut buf_b = [0.0f32; 64 * 2];
        let l0 = conv1d_k3_pad1_relu(
            &mag,
            129,
            4,
            &self.model.enc0_w,
            &self.model.enc0_b,
            128,
            1,
            &mut buf_a,
        );
        let l1 = conv1d_k3_pad1_relu(
            &buf_a[..128 * l0],
            128,
            l0,
            &self.model.enc1_w,
            &self.model.enc1_b,
            64,
            2,
            &mut buf_b,
        );
        let mut buf_c = [0.0f32; 64];
        let l2 = conv1d_k3_pad1_relu(
            &buf_b[..64 * l1],
            64,
            l1,
            &self.model.enc2_w,
            &self.model.enc2_b,
            64,
            2,
            &mut buf_c,
        );
        let mut enc_out = [0.0f32; 128];
        let _l3 = conv1d_k3_pad1_relu(
            &buf_c[..64 * l2],
            64,
            l2,
            &self.model.enc3_w,
            &self.model.enc3_b,
            128,
            1,
            &mut enc_out,
        );

        // 4. LSTM(128, 128) step (PyTorch gate layout: i, f, g, o)
        let mut gates = [0.0f32; 512];
        for (g, gate_val) in gates.iter_mut().enumerate() {
            let row = g * 128;
            let w_ih = &self.model.lstm_w_ih[row..row + 128];
            let w_hh = &self.model.lstm_w_hh[row..row + 128];
            let mut sum = self.model.lstm_b_ih[g] + self.model.lstm_b_hh[g];
            for j in 0..128 {
                sum += w_ih[j] * enc_out[j] + w_hh[j] * self.lstm_h[j];
            }
            *gate_val = sum;
        }

        let mut logit = self.model.out_b;
        for j in 0..128 {
            let i_gate = sigmoid(gates[j]);
            let f_gate = sigmoid(gates[128 + j]);
            let g_gate = gates[256 + j].tanh();
            let o_gate = sigmoid(gates[384 + j]);
            let c_new = f_gate * self.lstm_c[j] + i_gate * g_gate;
            let h_new = o_gate * c_new.tanh();
            self.lstm_c[j] = c_new;
            self.lstm_h[j] = h_new;
            // ReLU(h_new) -> Conv1d(128, 1, k=1)
            logit += self.model.out_w[j] * h_new.max(0.0);
        }

        sigmoid(logit)
    }

    /// Accepts arbitrary-length 16 kHz mono PCM samples and returns probabilities for every
    /// completed 32 ms (`512`-sample) window.
    pub fn push_samples(&mut self, samples_16k: &[f32]) -> Vec<f32> {
        self.pending_pcm.extend_from_slice(samples_16k);
        let full_windows = self.pending_pcm.len() / SILERO_VAD_WINDOW_SAMPLES;
        let mut probs = Vec::with_capacity(full_windows);
        for idx in 0..full_windows {
            let start = idx * SILERO_VAD_WINDOW_SAMPLES;
            let mut win = [0.0f32; SILERO_VAD_WINDOW_SAMPLES];
            win.copy_from_slice(&self.pending_pcm[start..start + SILERO_VAD_WINDOW_SAMPLES]);
            probs.push(self.step_window(&win));
        }
        if full_windows > 0 {
            self.pending_pcm
                .drain(0..full_windows * SILERO_VAD_WINDOW_SAMPLES);
        }
        probs
    }
}

/// High-level turn & barge-in events emitted by `VadGate` (§5.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEvent {
    SpeechDetected { probability: f32 },
    BargeInConfirmed { probability: f32 },
    TurnSilenceReached { silence_ms: u64 },
}

#[derive(Debug, Clone)]
pub struct VadGateConfig {
    pub start_threshold: f32,
    pub end_threshold: f32,
    pub barge_in_threshold: f32,
    /// Consecutive 32ms windows required to confirm barge-in while assistant is speaking (e.g. 3 = 96ms).
    pub barge_in_confirm_windows: u32,
    /// Silence duration after active speech required to signal baseline end-of-turn (e.g. 480ms = 15 windows).
    pub turn_end_silence_ms: u64,
}

impl Default for VadGateConfig {
    fn default() -> Self {
        Self {
            start_threshold: SILERO_VAD_START_THRESHOLD,
            end_threshold: SILERO_VAD_END_THRESHOLD,
            barge_in_threshold: 0.60,
            barge_in_confirm_windows: 3,
            turn_end_silence_ms: 928,
        }
    }
}

impl VadGateConfig {
    pub fn from_turn_taking(tt: &TurnTakingSessionConfig) -> Self {
        let (barge_in_threshold, barge_in_confirm_windows) = match tt.barge_in_mode {
            BargeInMode::Enabled => (0.60, 3),
            BargeInMode::Strict => (0.78, 6),
            BargeInMode::Disabled => (2.0, 999),
        };
        Self {
            start_threshold: tt.vad_start_threshold,
            end_threshold: tt.vad_end_threshold,
            barge_in_threshold,
            barge_in_confirm_windows,
            turn_end_silence_ms: tt.turn_end_silence_ms,
        }
    }
}

/// Stateful hysteresis gate converting raw 32ms Silero VAD probabilities into
/// `SpeechDetected`, `BargeInConfirmed`, and `TurnSilenceReached` decisions.
#[derive(Debug, Clone)]
pub struct VadGate {
    cfg: VadGateConfig,
    in_speech: bool,
    silence_windows: u32,
    barge_in_streak: u32,
    barge_in_emitted_this_burst: bool,
}

impl VadGate {
    pub fn new(cfg: VadGateConfig) -> Self {
        Self {
            cfg,
            in_speech: false,
            silence_windows: 0,
            barge_in_streak: 0,
            barge_in_emitted_this_burst: false,
        }
    }

    pub fn config(&self) -> &VadGateConfig {
        &self.cfg
    }

    pub fn update_config(&mut self, cfg: VadGateConfig) {
        self.cfg = cfg;
    }

    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn observe_window(&mut self, probability: f32, assistant_speaking: bool) -> Vec<VadEvent> {
        let mut events = Vec::new();

        if assistant_speaking {
            if probability >= self.cfg.barge_in_threshold {
                self.barge_in_streak += 1;
                if self.barge_in_streak >= self.cfg.barge_in_confirm_windows
                    && !self.barge_in_emitted_this_burst
                {
                    self.barge_in_emitted_this_burst = true;
                    events.push(VadEvent::BargeInConfirmed { probability });
                }
            } else {
                self.barge_in_streak = 0;
            }
        } else {
            self.barge_in_streak = 0;
            self.barge_in_emitted_this_burst = false;
        }

        if !self.in_speech {
            if probability >= self.cfg.start_threshold {
                self.in_speech = true;
                self.silence_windows = 0;
                events.push(VadEvent::SpeechDetected { probability });
            }
        } else if probability < self.cfg.end_threshold {
            self.silence_windows += 1;
            let silence_ms = u64::from(self.silence_windows) * 32;
            if silence_ms >= self.cfg.turn_end_silence_ms {
                self.in_speech = false;
                self.silence_windows = 0;
                self.barge_in_emitted_this_burst = false;
                events.push(VadEvent::TurnSilenceReached { silence_ms });
            }
        } else {
            self.silence_windows = 0;
        }

        events
    }
}
