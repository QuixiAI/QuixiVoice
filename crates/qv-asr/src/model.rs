use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use qv_kernels::GgmlDType;
use qv_kernels::backends::cpu::CpuBackend;
use qv_kernels::backends::metal::{BufferSlice, MetalBackend, MetalBuffer, MetalGguf};
use qv_kernels::gguf::{GgufFile, GgufValue};

use crate::frontend::{N_FREQ_BINS, N_MELS};

pub const D_MODEL: usize = 1024;
pub const N_LAYERS: usize = 24;
pub const N_HEADS: usize = 8;
pub const HEAD_DIM: usize = D_MODEL / N_HEADS; // 128
pub const D_FF: usize = 4096;
pub const CONV_KERNEL: usize = 9;
pub const CONV_CACHE_LEN: usize = CONV_KERNEL - 1; // 8
pub const LEFT_CTX: usize = 56;
pub const POS_EMB_MAX_LEN: usize = 5000;
pub const SUBSAMPLING_FACTOR: usize = 8;
pub const PRE_ENCODE_CACHE_MELS: usize = 9;
pub const CACHE_DROP_EXTRA: usize = 2;
pub const SUB_CHANNELS: usize = 256;
pub const SUB_FLAT_DIM: usize = SUB_CHANNELS * 17; // 4352
pub const PRED_DIM: usize = 640;
pub const PRED_LAYERS: usize = 2;
pub const JOINT_DIM: usize = 640;
pub const NUM_PROMPTS: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct TensorRef {
    pub byte_offset: usize,
    pub dtype: GgmlDType,
}

#[derive(Debug, Clone)]
pub struct ConformerLayerRefs {
    pub norm_ff1_w: TensorRef,
    pub norm_ff1_b: TensorRef,
    pub ff1_lin1_w: TensorRef,
    pub ff1_lin2_w: TensorRef,

    pub norm_att_w: TensorRef,
    pub norm_att_b: TensorRef,
    pub pos_bias_u: TensorRef,
    pub pos_bias_v: TensorRef,
    pub linear_q_w: TensorRef,
    pub linear_k_w: TensorRef,
    pub linear_v_w: TensorRef,
    pub linear_out_w: TensorRef,
    pub linear_pos_w: TensorRef,

    pub norm_conv_w: TensorRef,
    pub norm_conv_b: TensorRef,
    pub pw_conv1_w: TensorRef,
    /// Byte offset inside `NemotronModelInner::dw_conv_weights_f32` (`[1024, 9]` `f32`).
    pub dw_conv_f32_byte_offset: usize,
    pub conv_bn_w: TensorRef,
    pub conv_bn_b: TensorRef,
    pub pw_conv2_w: TensorRef,

    pub norm_ff2_w: TensorRef,
    pub norm_ff2_b: TensorRef,
    pub ff2_lin1_w: TensorRef,
    pub ff2_lin2_w: TensorRef,

    pub norm_out_w: TensorRef,
    pub norm_out_b: TensorRef,
}

/// Causal 3-stage 8x Conv2D subsampling stem (`encoder.pre_encode.conv.{0,2,3,5,6}`).
pub struct SubsamplingStem {
    w0: Vec<f32>, // [256, 1, 3, 3]
    b0: Vec<f32>, // [256]
    w2: Vec<f32>, // [256, 1, 3, 3] depthwise
    b2: Vec<f32>, // [256]
    w3: Vec<f32>, // [256, 256] pointwise 1x1
    b3: Vec<f32>, // [256]
    w5: Vec<f32>, // [256, 1, 3, 3] depthwise
    b5: Vec<f32>, // [256]
    w6: Vec<f32>, // [256, 256] pointwise 1x1
    b6: Vec<f32>, // [256]
}

impl SubsamplingStem {
    fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        Ok(Self {
            w0: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.0.weight")?,
            b0: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.0.bias")?,
            w2: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.2.weight")?,
            b2: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.2.bias")?,
            w3: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.3.weight")?,
            b3: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.3.bias")?,
            w5: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.5.weight")?,
            b5: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.5.bias")?,
            w6: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.6.weight")?,
            b6: tensor_to_host_f32(gguf, "encoder.pre_encode.conv.6.bias")?,
        })
    }

    /// Runs causal 8x Conv2D subsampling on `n_mel_frames` `[N_MELS=128]` frames, dropping
    /// `drop_leading` subsampled time steps and writing `[t_out, 4352]` (`c * 17 + f`) into `out`.
    pub fn run(
        &self,
        mel_frames: &[f32],
        n_mel_frames: usize,
        drop_leading: usize,
        s0_scratch: &mut Vec<f32>,
        s1_scratch: &mut Vec<f32>,
        out_4352: &mut Vec<f32>,
    ) -> usize {
        debug_assert_eq!(mel_frames.len(), n_mel_frames * N_MELS);
        let t1 = n_mel_frames / 2 + 1;
        let f1 = N_MELS / 2 + 1; // 65
        let t2 = t1 / 2 + 1;
        let f2 = f1 / 2 + 1; // 33
        let t3 = t2 / 2 + 1;
        let f3 = f2 / 2 + 1; // 17
        assert!(
            drop_leading < t3,
            "drop_leading ({drop_leading}) >= subsampled length ({t3})"
        );
        let t_out = t3 - drop_leading;

        // Stage 0: CausalConv2D(1 -> 256, k=3, s=2, pad=(2,1,2,1)) + ReLU -> [t1, f1, 256]
        s0_scratch.resize(t1 * f1 * SUB_CHANNELS, 0.0);
        s0_scratch.fill(0.0);
        for ot in 0..t1 {
            for of in 0..f1 {
                let dst_pos = &mut s0_scratch[(ot * f1 + of) * SUB_CHANNELS..(ot * f1 + of + 1) * SUB_CHANNELS];
                dst_pos.copy_from_slice(&self.b0);
                for kh in 0..3usize {
                    let it = (ot * 2 + kh) as isize - 2;
                    if it < 0 || it >= n_mel_frames as isize {
                        continue;
                    }
                    let mel_row = &mel_frames[(it as usize) * N_MELS..(it as usize + 1) * N_MELS];
                    for kw in 0..3usize {
                        let ifreq = (of * 2 + kw) as isize - 2;
                        if ifreq < 0 || ifreq >= N_MELS as isize {
                            continue;
                        }
                        let x_val = mel_row[ifreq as usize];
                        let k_idx = kh * 3 + kw;
                        for (c, dst_c) in dst_pos.iter_mut().enumerate() {
                            *dst_c = self.w0[c * 9 + k_idx].mul_add(x_val, *dst_c);
                        }
                    }
                }
                for dst_c in dst_pos.iter_mut() {
                    *dst_c = dst_c.max(0.0);
                }
            }
        }

        // Stage 1: DepthwiseCausalConv2D(256, k=3, s=2, pad=(2,1,2,1)) -> Pointwise(256->256) + ReLU
        s1_scratch.resize(t2 * f2 * SUB_CHANNELS, 0.0);
        let mut dw_tmp = [0.0f32; SUB_CHANNELS];
        for ot in 0..t2 {
            for of in 0..f2 {
                dw_tmp.copy_from_slice(&self.b2);
                for kh in 0..3usize {
                    let it = (ot * 2 + kh) as isize - 2;
                    if it < 0 || it >= t1 as isize {
                        continue;
                    }
                    for kw in 0..3usize {
                        let ifreq = (of * 2 + kw) as isize - 2;
                        if ifreq < 0 || ifreq >= f1 as isize {
                            continue;
                        }
                        let src_pos = &s0_scratch[((it as usize) * f1 + (ifreq as usize)) * SUB_CHANNELS
                            ..((it as usize) * f1 + (ifreq as usize) + 1) * SUB_CHANNELS];
                        let k_idx = kh * 3 + kw;
                        for c in 0..SUB_CHANNELS {
                            dw_tmp[c] = self.w2[c * 9 + k_idx].mul_add(src_pos[c], dw_tmp[c]);
                        }
                    }
                }

                let dst_pos = &mut s1_scratch[(ot * f2 + of) * SUB_CHANNELS..(ot * f2 + of + 1) * SUB_CHANNELS];
                for (oc, dst_val) in dst_pos.iter_mut().enumerate() {
                    let w_row = &self.w3[oc * SUB_CHANNELS..(oc + 1) * SUB_CHANNELS];
                    let mut acc = self.b3[oc];
                    for ic in 0..SUB_CHANNELS {
                        acc = w_row[ic].mul_add(dw_tmp[ic], acc);
                    }
                    *dst_val = acc.max(0.0);
                }
            }
        }

        // Stage 2: DepthwiseCausalConv2D(256, k=3, s=2, pad=(2,1,2,1)) -> Pointwise(256->256) + ReLU
        // Only evaluate `ot in drop_leading..t3`, writing `[t_out, 256 * 17]` (`oc * 17 + of`).
        out_4352.resize(t_out * SUB_FLAT_DIM, 0.0);
        for ot_idx in 0..t_out {
            let ot = ot_idx + drop_leading;
            let frame_dst = &mut out_4352[ot_idx * SUB_FLAT_DIM..(ot_idx + 1) * SUB_FLAT_DIM];
            for of in 0..f3 {
                dw_tmp.copy_from_slice(&self.b5);
                for kh in 0..3usize {
                    let it = (ot * 2 + kh) as isize - 2;
                    if it < 0 || it >= t2 as isize {
                        continue;
                    }
                    for kw in 0..3usize {
                        let ifreq = (of * 2 + kw) as isize - 2;
                        if ifreq < 0 || ifreq >= f2 as isize {
                            continue;
                        }
                        let src_pos = &s1_scratch[((it as usize) * f2 + (ifreq as usize)) * SUB_CHANNELS
                            ..((it as usize) * f2 + (ifreq as usize) + 1) * SUB_CHANNELS];
                        let k_idx = kh * 3 + kw;
                        for c in 0..SUB_CHANNELS {
                            dw_tmp[c] = self.w5[c * 9 + k_idx].mul_add(src_pos[c], dw_tmp[c]);
                        }
                    }
                }

                for oc in 0..SUB_CHANNELS {
                    let w_row = &self.w6[oc * SUB_CHANNELS..(oc + 1) * SUB_CHANNELS];
                    let mut acc = self.b6[oc];
                    for ic in 0..SUB_CHANNELS {
                        acc = w_row[ic].mul_add(dw_tmp[ic], acc);
                    }
                    frame_dst[oc * f3 + of] = acc.max(0.0);
                }
            }
        }

        t_out
    }
}

#[derive(Clone)]
pub struct LstmState {
    pub h: [[f32; PRED_DIM]; PRED_LAYERS],
    pub c: [[f32; PRED_DIM]; PRED_LAYERS],
}

impl Default for LstmState {
    fn default() -> Self {
        Self {
            h: [[0.0f32; PRED_DIM]; PRED_LAYERS],
            c: [[0.0f32; PRED_DIM]; PRED_LAYERS],
        }
    }
}

/// 2-layer 640-dim LSTM RNN-T prediction network + `joint.pred` linear projection.
pub struct RnntPredictorWeights {
    embed: Vec<f32>, // [vocab_size, 640]
    ih_w: [Vec<f32>; PRED_LAYERS],
    hh_w: [Vec<f32>; PRED_LAYERS],
    bias_sum: [Vec<f32>; PRED_LAYERS],
    joint_pred_w: Vec<f32>, // [640, 640]
    joint_pred_b: Vec<f32>, // [640]
    vocab_size: usize,
}

impl RnntPredictorWeights {
    fn from_gguf(gguf: &GgufFile, vocab_size: usize) -> Result<Self> {
        let embed = tensor_to_host_f32(gguf, "decoder.prediction.embed.weight")?;
        if embed.len() != vocab_size * PRED_DIM {
            bail!(
                "unexpected predictor embed length {} (expected {})",
                embed.len(),
                vocab_size * PRED_DIM
            );
        }

        let ih0 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.ih_l0.weight")?;
        let hh0 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.hh_l0.weight")?;
        let bih0 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.ih_l0.bias")?;
        let bhh0 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.hh_l0.bias")?;

        let ih1 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.ih_l1.weight")?;
        let hh1 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.hh_l1.weight")?;
        let bih1 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.ih_l1.bias")?;
        let bhh1 = tensor_to_host_f32(gguf, "decoder.prediction.dec_rnn.lstm.hh_l1.bias")?;

        let b0: Vec<f32> = bih0.iter().zip(bhh0.iter()).map(|(a, b)| a + b).collect();
        let b1: Vec<f32> = bih1.iter().zip(bhh1.iter()).map(|(a, b)| a + b).collect();

        let joint_pred_w = tensor_to_host_f32(gguf, "joint.pred.weight")?;
        let joint_pred_b = tensor_to_host_f32(gguf, "joint.pred.bias")?;

        Ok(Self {
            embed,
            ih_w: [ih0, ih1],
            hh_w: [hh0, hh1],
            bias_sum: [b0, b1],
            joint_pred_w,
            joint_pred_b,
            vocab_size,
        })
    }

    /// Advances the 2-layer LSTM from `(token_id, prev_state)` and computes `joint.pred(h_l1)`.
    pub fn step_and_project(&self, token_id: usize, prev: &LstmState) -> (LstmState, [f32; JOINT_DIM]) {
        assert!(token_id < self.vocab_size);
        let mut next = LstmState::default();
        let mut x = [0.0f32; PRED_DIM];
        x.copy_from_slice(&self.embed[token_id * PRED_DIM..(token_id + 1) * PRED_DIM]);

        let mut gates = [0.0f32; 4 * PRED_DIM];
        for l in 0..PRED_LAYERS {
            let ih = &self.ih_w[l];
            let hh = &self.hh_w[l];
            let h_prev = &prev.h[l];
            let c_prev = &prev.c[l];
            gates.copy_from_slice(&self.bias_sum[l]);

            for (g_idx, g_out) in gates.iter_mut().enumerate() {
                let row_ih = &ih[g_idx * PRED_DIM..(g_idx + 1) * PRED_DIM];
                let row_hh = &hh[g_idx * PRED_DIM..(g_idx + 1) * PRED_DIM];
                let mut acc = *g_out;
                for k in 0..PRED_DIM {
                    acc = row_ih[k].mul_add(x[k], row_hh[k].mul_add(h_prev[k], acc));
                }
                *g_out = acc;
            }

            for j in 0..PRED_DIM {
                let i_g = sigmoid(gates[j]);
                let f_g = sigmoid(gates[PRED_DIM + j]);
                let g_g = gates[2 * PRED_DIM + j].tanh();
                let o_g = sigmoid(gates[3 * PRED_DIM + j]);
                let c_new = f_g * c_prev[j] + i_g * g_g;
                let h_new = o_g * c_new.tanh();
                next.c[l][j] = c_new;
                next.h[l][j] = h_new;
            }
            x = next.h[l];
        }

        let mut pred_proj = [0.0f32; JOINT_DIM];
        for (o, dst) in pred_proj.iter_mut().enumerate() {
            let row = &self.joint_pred_w[o * PRED_DIM..(o + 1) * PRED_DIM];
            let mut acc = self.joint_pred_b[o];
            for k in 0..PRED_DIM {
                acc = row[k].mul_add(x[k], acc);
            }
            *dst = acc;
        }

        (next, pred_proj)
    }
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Chunk-geometry-invariant precomputed relative positional projections (`[24, 8, pos_rows, 128]`).
pub struct PositionalCache {
    pub chunk_frames: usize,
    pub kv_len: usize,
    pub pos_rows: usize,
    /// Contiguous `[N_LAYERS]` blocks, each `[HEAD_DIM=128, pos_rows, N_HEADS=8]` (`f32`).
    pub buf: MetalBuffer,
}

impl PositionalCache {
    pub fn layer_slice(&self, layer: usize) -> BufferSlice<'_> {
        let layer_elems = HEAD_DIM * self.pos_rows * N_HEADS;
        BufferSlice::new(&self.buf, layer * layer_elems * 4)
    }
}

pub struct NemotronModelInner {
    pub backend: MetalBackend,
    pub gguf: MetalGguf,
    pub mel_fb: Vec<f32>,
    pub subsampling: SubsamplingStem,
    pub pre_encode_out_w: TensorRef,
    pub pre_encode_out_b: TensorRef,
    pub pos_enc_pe: TensorRef,
    pub layers: Vec<ConformerLayerRefs>,
    /// Upcast `F32` `[N_LAYERS, D_MODEL=1024, CONV_KERNEL=9]` depthwise conv1d weights.
    pub dw_conv_weights_f32: MetalBuffer,
    pub prompt_k0_w: TensorRef,
    pub prompt_k0_b: TensorRef,
    pub prompt_k2_w: TensorRef,
    pub prompt_k2_b: TensorRef,
    pub joint_enc_w: TensorRef,
    pub joint_enc_b: TensorRef,
    pub joint_out_w: TensorRef,
    pub joint_out_b: TensorRef,
    pub predictor: RnntPredictorWeights,
    pub vocab: Vec<String>,
    pub vocab_size: usize,
    pub blank_id: usize,
    pub max_symbols_per_step: usize,
    pub prompt_slots: HashMap<String, usize>,
}

/// Shared zero-copy Metal Nemotron 3.5 ASR Streaming 0.6B (`Q8_0` GGUF) model.
#[derive(Clone)]
pub struct NemotronModel {
    pub(crate) inner: Arc<NemotronModelInner>,
}

impl NemotronModel {
    pub fn load(backend: MetalBackend, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = MetalGguf::open(&backend, path.as_ref())?;
        let file = gguf.gguf();

        let arch = file.get_str("general.architecture").unwrap_or_default();
        if arch != "asr" {
            bail!(
                "expected general.architecture == `asr`, got `{arch}` in {}",
                file.path().display()
            );
        }
        let head = file.get_str("asr.head_type").unwrap_or_default();
        if head != "rnnt" {
            bail!("expected asr.head_type == `rnnt`, got `{head}`");
        }

        let vocab = file
            .metadata()
            .get("asr.tokenizer.vocab")
            .and_then(GgufValue::as_strings)
            .context("missing `asr.tokenizer.vocab` in Nemotron GGUF")?
            .to_vec();
        let vocab_size = file
            .get_usize("asr.rnnt.vocab_size")
            .unwrap_or(vocab.len() + 1);
        let blank_id = file.get_usize("asr.rnnt.blank_id").unwrap_or(vocab.len());
        let max_symbols_per_step = file
            .get_usize("asr.rnnt.max_symbols_per_step")
            .unwrap_or(10);

        let mut prompt_slots = HashMap::new();
        if let Some(entries) = file
            .metadata()
            .get("asr.rnnt.prompt_dictionary")
            .and_then(GgufValue::as_strings)
        {
            for entry in entries {
                if let Some((lang, idx_str)) = entry.rsplit_once(':')
                    && let Ok(slot) = idx_str.parse::<usize>()
                {
                    prompt_slots.insert(lang.to_string(), slot);
                }
            }
        }

        let mel_fb = tensor_to_host_f32(file, "preprocessor.fb")?;
        if mel_fb.len() != N_MELS * N_FREQ_BINS {
            bail!(
                "unexpected preprocessor.fb size {} (expected {})",
                mel_fb.len(),
                N_MELS * N_FREQ_BINS
            );
        }

        let subsampling = SubsamplingStem::from_gguf(file)?;
        let pre_encode_out_w = tensor_ref(file, "encoder.pre_encode.out.weight")?;
        let pre_encode_out_b = tensor_ref(file, "encoder.pre_encode.out.bias")?;
        let pos_enc_pe = tensor_ref(file, "encoder.pos_enc.pe")?;

        let mut dw_all = Vec::with_capacity(N_LAYERS * D_MODEL * CONV_KERNEL);
        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("encoder.layers.{l}");
            let dw_f32 = tensor_to_host_f32(file, &format!("{p}.conv.depthwise_conv.weight"))?;
            if dw_f32.len() != D_MODEL * CONV_KERNEL {
                bail!(
                    "unexpected depthwise conv weight len {} on layer {l}",
                    dw_f32.len()
                );
            }
            let dw_byte_offset = dw_all.len() * 4;
            dw_all.extend_from_slice(&dw_f32);

            layers.push(ConformerLayerRefs {
                norm_ff1_w: tensor_ref(file, &format!("{p}.norm_feed_forward1.weight"))?,
                norm_ff1_b: tensor_ref(file, &format!("{p}.norm_feed_forward1.bias"))?,
                ff1_lin1_w: tensor_ref(file, &format!("{p}.feed_forward1.linear1.weight"))?,
                ff1_lin2_w: tensor_ref(file, &format!("{p}.feed_forward1.linear2.weight"))?,

                norm_att_w: tensor_ref(file, &format!("{p}.norm_self_att.weight"))?,
                norm_att_b: tensor_ref(file, &format!("{p}.norm_self_att.bias"))?,
                pos_bias_u: tensor_ref(file, &format!("{p}.self_attn.pos_bias_u"))?,
                pos_bias_v: tensor_ref(file, &format!("{p}.self_attn.pos_bias_v"))?,
                linear_q_w: tensor_ref(file, &format!("{p}.self_attn.linear_q.weight"))?,
                linear_k_w: tensor_ref(file, &format!("{p}.self_attn.linear_k.weight"))?,
                linear_v_w: tensor_ref(file, &format!("{p}.self_attn.linear_v.weight"))?,
                linear_out_w: tensor_ref(file, &format!("{p}.self_attn.linear_out.weight"))?,
                linear_pos_w: tensor_ref(file, &format!("{p}.self_attn.linear_pos.weight"))?,

                norm_conv_w: tensor_ref(file, &format!("{p}.norm_conv.weight"))?,
                norm_conv_b: tensor_ref(file, &format!("{p}.norm_conv.bias"))?,
                pw_conv1_w: tensor_ref(file, &format!("{p}.conv.pointwise_conv1.weight"))?,
                dw_conv_f32_byte_offset: dw_byte_offset,
                conv_bn_w: tensor_ref(file, &format!("{p}.conv.batch_norm.weight"))?,
                conv_bn_b: tensor_ref(file, &format!("{p}.conv.batch_norm.bias"))?,
                pw_conv2_w: tensor_ref(file, &format!("{p}.conv.pointwise_conv2.weight"))?,

                norm_ff2_w: tensor_ref(file, &format!("{p}.norm_feed_forward2.weight"))?,
                norm_ff2_b: tensor_ref(file, &format!("{p}.norm_feed_forward2.bias"))?,
                ff2_lin1_w: tensor_ref(file, &format!("{p}.feed_forward2.linear1.weight"))?,
                ff2_lin2_w: tensor_ref(file, &format!("{p}.feed_forward2.linear2.weight"))?,

                norm_out_w: tensor_ref(file, &format!("{p}.norm_out.weight"))?,
                norm_out_b: tensor_ref(file, &format!("{p}.norm_out.bias"))?,
            });
        }

        let dw_conv_weights_f32 = backend.buffer_from_f32(&dw_all)?;
        let prompt_k0_w = tensor_ref(file, "prompt_kernel.0.weight")?;
        let prompt_k0_b = tensor_ref(file, "prompt_kernel.0.bias")?;
        let prompt_k2_w = tensor_ref(file, "prompt_kernel.2.weight")?;
        let prompt_k2_b = tensor_ref(file, "prompt_kernel.2.bias")?;
        let joint_enc_w = tensor_ref(file, "joint.enc.weight")?;
        let joint_enc_b = tensor_ref(file, "joint.enc.bias")?;
        let joint_out_w = tensor_ref(file, "joint.joint_net.2.weight")?;
        let joint_out_b = tensor_ref(file, "joint.joint_net.2.bias")?;
        let predictor = RnntPredictorWeights::from_gguf(file, vocab_size)?;

        Ok(Self {
            inner: Arc::new(NemotronModelInner {
                backend,
                gguf,
                mel_fb,
                subsampling,
                pre_encode_out_w,
                pre_encode_out_b,
                pos_enc_pe,
                layers,
                dw_conv_weights_f32,
                prompt_k0_w,
                prompt_k0_b,
                prompt_k2_w,
                prompt_k2_b,
                joint_enc_w,
                joint_enc_b,
                joint_out_w,
                joint_out_b,
                predictor,
                vocab,
                vocab_size,
                blank_id,
                max_symbols_per_step,
                prompt_slots,
            }),
        })
    }

    pub fn backend(&self) -> &MetalBackend {
        &self.inner.backend
    }

    pub fn is_zero_copy(&self) -> bool {
        self.inner.gguf.is_zero_copy()
    }

    pub fn resolve_prompt_slot(&self, lang: &str) -> usize {
        if let Some(&slot) = self.inner.prompt_slots.get(lang) {
            return slot;
        }
        if let Some(&slot) = self.inner.prompt_slots.get("en-US") {
            return slot;
        }
        0
    }

    /// Precomputes the 24 per-layer relative positional projections on Metal GPU for a fixed
    /// `chunk_frames` (`1`, `2`, or `4`).
    pub fn precompute_pos_cache(&self, chunk_frames: usize) -> Result<PositionalCache> {
        let m = &*self.inner;
        let kv_len = LEFT_CTX + chunk_frames;
        let pos_rows = kv_len + chunk_frames - 1;
        let start_pos = POS_EMB_MAX_LEN
            .checked_sub(kv_len)
            .context("kv_len exceeds POS_EMB_MAX_LEN")?;

        let pe_slice = BufferSlice::new(
            m.gguf.slice_at(m.pos_enc_pe.byte_offset).buf,
            m.pos_enc_pe.byte_offset + start_pos * D_MODEL * 4,
        );
        let layer_elems = HEAD_DIM * pos_rows * N_HEADS;
        let out_buf = m.backend.alloc_f32(N_LAYERS * layer_elems)?;
        let tmp_proj = m.backend.alloc_f32(pos_rows * D_MODEL)?;

        m.backend.with_batch(|enc| {
            for (l, layer) in m.layers.iter().enumerate() {
                let wp = m.gguf.slice_at(layer.linear_pos_w.byte_offset);
                enc.mul_mat_2d(
                    wp,
                    layer.linear_pos_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    pe_slice,
                    pos_rows as i32,
                    (&tmp_proj).into(),
                )?;

                // Permute `[d_k=128, n_heads=8, pos_rows]` -> `[d_k=128, pos_rows, n_heads=8]`
                let dst_slice = BufferSlice::new(&out_buf, l * layer_elems * 4);
                enc.cpy_strided(
                    (&tmp_proj).into(),
                    GgmlDType::F32,
                    [HEAD_DIM as i32, pos_rows as i32, N_HEADS as i32],
                    [4, (D_MODEL * 4) as u64, (HEAD_DIM * 4) as u64],
                    dst_slice,
                    GgmlDType::F32,
                    [HEAD_DIM as i32, pos_rows as i32, N_HEADS as i32],
                    [
                        4,
                        (HEAD_DIM * 4) as u64,
                        (pos_rows * HEAD_DIM * 4) as u64,
                    ],
                )?;
            }
            Ok(())
        })?;

        Ok(PositionalCache {
            chunk_frames,
            kv_len,
            pos_rows,
            buf: out_buf,
        })
    }
}

fn tensor_ref(gguf: &GgufFile, name: &str) -> Result<TensorRef> {
    let info = gguf.require_tensor(name)?;
    Ok(TensorRef {
        byte_offset: info.file_offset,
        dtype: info.dtype,
    })
}

fn tensor_to_host_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    match info.dtype {
        GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => gguf.tensor_to_f32_vec(name),
        GgmlDType::Q8_0 => Ok(CpuBackend::dequantize_q8_0(gguf.tensor_bytes(name)?)),
        GgmlDType::Q4_0 => Ok(CpuBackend::dequantize_q4_0(gguf.tensor_bytes(name)?)),
        other => bail!("unsupported tensor dtype {other:?} for host decode on `{name}`"),
    }
}
