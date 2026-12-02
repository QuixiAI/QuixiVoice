#[cfg(target_os = "macos")]
use std::f64::consts::{FRAC_PI_2, PI};
#[cfg(target_os = "macos")]
use std::path::Path;

#[cfg(target_os = "macos")]
use anyhow::{Context, Result, bail};
#[cfg(target_os = "macos")]
use half::f16;
#[cfg(target_os = "macos")]
use qv_kernels::GgmlDType;
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::{BufferSlice, MetalBackend, MetalBuffer, MetalGguf};

use crate::campplus::CampplusSpeakerEncoder;
#[cfg(target_os = "macos")]
use crate::istft::GpuIstft;
#[cfg(target_os = "macos")]
use crate::tokenizer::Ming3Tokenizer;

pub const QWEN_LAYERS: usize = 24;
pub const QWEN_HIDDEN: usize = 896;
pub const QWEN_INTERMEDIATE: usize = 4864;
pub const QWEN_HEADS_Q: usize = 14;
pub const QWEN_HEADS_KV: usize = 2;
pub const QWEN_HEAD_DIM: usize = 64;
pub const QWEN_KV_DIM: usize = QWEN_HEADS_KV * QWEN_HEAD_DIM; // 128
pub const QWEN_VOCAB_SIZE: usize = 151_936;
pub const QWEN_RMS_EPS: f32 = 1e-6;
pub const QWEN_ROPE_THETA: f32 = 1_000_000.0;
pub const QWEN_MAX_CACHE_LEN: usize = 512;

pub const DIT_LAYERS: usize = 8;
pub const DIT_HIDDEN: usize = 1024;
pub const DIT_MLP_DIM: usize = 4096;
pub const DIT_HEADS: usize = 16;
pub const DIT_HEAD_DIM: usize = 64;
pub const DIT_RMS_EPS: f32 = 1e-6;
pub const DIT_ROPE_BASE: f32 = 10_000.0;

pub const LATENT_DIM: usize = 64;
pub const VAE_UPSAMPLE_FACTOR: usize = 4;
pub const VAE_SLIDING_WINDOW: usize = 64;
pub const VAE_HEAD_OUT_DIM: usize = 3530;

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub struct TensorRef {
    pub offset: usize,
    pub dtype: GgmlDType,
    pub k_in: i32,
    pub n_out: i32,
}

#[cfg(target_os = "macos")]
pub struct Qwen2LayerWeights {
    pub in_norm_f32: MetalBuffer, // [896]
    pub q_proj: TensorRef,        // [896 -> 896]
    pub q_bias_f32: MetalBuffer,  // [896]
    pub k_proj: TensorRef,        // [896 -> 128]
    pub k_bias_f32: MetalBuffer,  // [128]
    pub v_proj: TensorRef,        // [896 -> 128]
    pub v_bias_f32: MetalBuffer,  // [128]
    pub o_proj: TensorRef,        // [896 -> 896]
    pub post_norm_f32: MetalBuffer, // [896]
    pub gate_proj: TensorRef,     // [896 -> 4864]
    pub up_proj: TensorRef,       // [896 -> 4864]
    pub down_proj: TensorRef,     // [4864 -> 896]
}

#[cfg(target_os = "macos")]
pub struct DiTBlockWeights {
    pub norm1_f32: MetalBuffer,       // [1024]
    pub to_q: TensorRef,              // [1024 -> 1024]
    pub to_q_bias_f32: MetalBuffer,   // [1024]
    pub to_k: TensorRef,              // [1024 -> 1024]
    pub to_k_bias_f32: MetalBuffer,   // [1024]
    pub to_v: TensorRef,              // [1024 -> 1024]
    pub to_v_bias_f32: MetalBuffer,   // [1024]
    pub to_out: TensorRef,            // [1024 -> 1024]
    pub to_out_bias_f32: MetalBuffer, // [1024]
    pub norm2_f32: MetalBuffer,       // [1024]
    pub ff_in: TensorRef,             // [1024 -> 4096]
    pub ff_in_bias_f32: MetalBuffer,  // [4096]
    pub ff_out: TensorRef,            // [4096 -> 1024]
    pub ff_out_bias_f32: MetalBuffer, // [1024]
}

#[cfg(target_os = "macos")]
pub struct FlowCfmSchedule {
    pub steps: usize,
    pub dt: Vec<f32>,
    /// `[steps, 1024]` precomputed `TimestepEmbedder(t[step])` vectors on GPU!
    pub t_emb_f32: MetalBuffer,
    /// `[steps, 2, 1024]`: row `(step*2 + 1)` pre-populated with `t_emb[step] + cond_embedder(0)`!
    pub uncond_y_f32: MetalBuffer,
}

#[cfg(target_os = "macos")]
pub struct FlowMatchingWeights {
    pub cond_proj: TensorRef,            // [896 -> 1024]
    pub cond_bias_f32: MetalBuffer,      // [1024]
    pub cond_bias_host: Vec<f32>,        // [1024] (equals cond_embedder(zeros))
    pub x_proj: TensorRef,               // [64 -> 1024]
    pub x_bias_f32: MetalBuffer,         // [1024]
    pub time_mlp_0: TensorRef,           // [256 -> 1024]
    pub time_mlp_0_bias_f32: MetalBuffer, // [1024]
    pub time_mlp_2: TensorRef,           // [1024 -> 1024]
    pub time_mlp_2_bias_f32: MetalBuffer, // [1024]
    pub rope_freq_factors_f32: MetalBuffer, // [32]
    pub rope_pos_i32: MetalBuffer,       // [6] = [0, 1, 2, 0, 1, 2]
    pub cfg_mask_f16: MetalBuffer,       // [6 * 32] block-diagonal (0..3 and 3..6)
    pub blocks: Vec<DiTBlockWeights>,    // 8 blocks
    pub norm_final_f32: MetalBuffer,     // [1024]
    pub final_linear: TensorRef,         // [1024 -> 64]
    pub final_bias_f32: MetalBuffer,     // [64]
    pub default_schedule_10: FlowCfmSchedule,
}

#[cfg(target_os = "macos")]
pub struct AggregatorWeights {
    pub cls_embed_f32: MetalBuffer,      // [1024]
    pub x_proj: TensorRef,               // [64 -> 1024]
    pub x_bias_f32: MetalBuffer,         // [1024]
    pub rope_freq_factors_f32: MetalBuffer, // [32]
    pub rope_pos_i32: MetalBuffer,       // [2] = [0, 1]
    pub attn_mask_f16: MetalBuffer,      // [2 * 32] (cols 0..2 valid)
    pub blocks: Vec<DiTBlockWeights>,    // 8 blocks
    pub norm_final_f32: MetalBuffer,     // [1024]
    pub final_linear: TensorRef,         // [1024 -> 896]
    pub final_bias_f32: MetalBuffer,     // [896]
}

#[cfg(target_os = "macos")]
pub struct AudioVaeDecoderWeights {
    pub fc1: TensorRef,               // [64 -> 896]
    pub fc1_bias_f32: MetalBuffer,    // [896]
    pub layers: Vec<Qwen2LayerWeights>, // 24 causal SWA=64 layers
    pub norm_f32: MetalBuffer,        // [896]
    pub head_out: TensorRef,          // [896 -> 3530]
    pub head_out_bias_f32: MetalBuffer, // [3530]
    pub istft: GpuIstft,
}

/// Shared zero-copy Metal model weights for `Ming-3.0-TTS-0.5B-GGUF` (`Q8_0`).
#[cfg(target_os = "macos")]
pub struct Ming3TtsModel {
    pub backend: MetalBackend,
    pub gguf: MetalGguf,
    pub tokenizer: Ming3Tokenizer,
    pub embed_tokens: TensorRef, // [896, 151936] F16
    pub llm_layers: Vec<Qwen2LayerWeights>,
    pub llm_norm_f32: MetalBuffer,
    pub stop_head_w_f32: Vec<f32>, // [2 * 896]
    pub stop_head_b_f32: [f32; 2],
    pub flow: FlowMatchingWeights,
    pub aggregator: AggregatorWeights,
    pub vae: AudioVaeDecoderWeights,
    pub speaker_encoder: CampplusSpeakerEncoder,
}

#[cfg(target_os = "macos")]
impl Ming3TtsModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let backend = MetalBackend::new()?;
        Self::load_with_backend(backend, path)
    }

    pub fn load_with_backend(backend: MetalBackend, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = MetalGguf::open(&backend, path.as_ref())?;
        let raw = gguf.gguf();
        let tokenizer = Ming3Tokenizer::from_gguf(raw)?;

        let tref = |name: &str, expected_k: i32, expected_n: i32| -> Result<TensorRef> {
            let info = raw.require_tensor(name)?;
            let k = info.ne(0);
            let n = info.ne(1);
            if k != expected_k || n != expected_n {
                bail!(
                    "tensor `{name}` shape mismatch: expected [{expected_k}, {expected_n}], got [{k}, {n}]"
                );
            }
            Ok(TensorRef {
                offset: info.file_offset,
                dtype: info.dtype,
                k_in: k,
                n_out: n,
            })
        };

        let vec_buf = |name: &str, expected_len: usize| -> Result<MetalBuffer> {
            let v = raw.tensor_to_f32_vec(name)?;
            if v.len() != expected_len {
                bail!(
                    "1D tensor `{name}` length mismatch: expected {expected_len}, got {}",
                    v.len()
                );
            }
            backend.buffer_from_f32(&v)
        };

        let load_qwen2_layers = |prefix: &str| -> Result<Vec<Qwen2LayerWeights>> {
            let mut layers = Vec::with_capacity(QWEN_LAYERS);
            for l in 0..QWEN_LAYERS {
                let p = format!("{prefix}.{l}");
                layers.push(Qwen2LayerWeights {
                    in_norm_f32: vec_buf(&format!("{p}.input_layernorm.weight"), QWEN_HIDDEN)?,
                    q_proj: tref(
                        &format!("{p}.self_attn.q_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_HIDDEN as i32,
                    )?,
                    q_bias_f32: vec_buf(&format!("{p}.self_attn.q_proj.bias"), QWEN_HIDDEN)?,
                    k_proj: tref(
                        &format!("{p}.self_attn.k_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_KV_DIM as i32,
                    )?,
                    k_bias_f32: vec_buf(&format!("{p}.self_attn.k_proj.bias"), QWEN_KV_DIM)?,
                    v_proj: tref(
                        &format!("{p}.self_attn.v_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_KV_DIM as i32,
                    )?,
                    v_bias_f32: vec_buf(&format!("{p}.self_attn.v_proj.bias"), QWEN_KV_DIM)?,
                    o_proj: tref(
                        &format!("{p}.self_attn.o_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_HIDDEN as i32,
                    )?,
                    post_norm_f32: vec_buf(
                        &format!("{p}.post_attention_layernorm.weight"),
                        QWEN_HIDDEN,
                    )?,
                    gate_proj: tref(
                        &format!("{p}.mlp.gate_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_INTERMEDIATE as i32,
                    )?,
                    up_proj: tref(
                        &format!("{p}.mlp.up_proj.weight"),
                        QWEN_HIDDEN as i32,
                        QWEN_INTERMEDIATE as i32,
                    )?,
                    down_proj: tref(
                        &format!("{p}.mlp.down_proj.weight"),
                        QWEN_INTERMEDIATE as i32,
                        QWEN_HIDDEN as i32,
                    )?,
                });
            }
            Ok(layers)
        };

        let load_dit_blocks = |prefix: &str| -> Result<Vec<DiTBlockWeights>> {
            let mut blocks = Vec::with_capacity(DIT_LAYERS);
            for b in 0..DIT_LAYERS {
                let p = format!("{prefix}.{b}");
                blocks.push(DiTBlockWeights {
                    norm1_f32: vec_buf(&format!("{p}.norm1.weight"), DIT_HIDDEN)?,
                    to_q: tref(
                        &format!("{p}.attn.to_q.weight"),
                        DIT_HIDDEN as i32,
                        DIT_HIDDEN as i32,
                    )?,
                    to_q_bias_f32: vec_buf(&format!("{p}.attn.to_q.bias"), DIT_HIDDEN)?,
                    to_k: tref(
                        &format!("{p}.attn.to_k.weight"),
                        DIT_HIDDEN as i32,
                        DIT_HIDDEN as i32,
                    )?,
                    to_k_bias_f32: vec_buf(&format!("{p}.attn.to_k.bias"), DIT_HIDDEN)?,
                    to_v: tref(
                        &format!("{p}.attn.to_v.weight"),
                        DIT_HIDDEN as i32,
                        DIT_HIDDEN as i32,
                    )?,
                    to_v_bias_f32: vec_buf(&format!("{p}.attn.to_v.bias"), DIT_HIDDEN)?,
                    to_out: tref(
                        &format!("{p}.attn.to_out.0.weight"),
                        DIT_HIDDEN as i32,
                        DIT_HIDDEN as i32,
                    )?,
                    to_out_bias_f32: vec_buf(&format!("{p}.attn.to_out.0.bias"), DIT_HIDDEN)?,
                    norm2_f32: vec_buf(&format!("{p}.norm2.weight"), DIT_HIDDEN)?,
                    ff_in: tref(
                        &format!("{p}.mlp.ff.0.0.weight"),
                        DIT_HIDDEN as i32,
                        DIT_MLP_DIM as i32,
                    )?,
                    ff_in_bias_f32: vec_buf(&format!("{p}.mlp.ff.0.0.bias"), DIT_MLP_DIM)?,
                    ff_out: tref(
                        &format!("{p}.mlp.ff.2.weight"),
                        DIT_MLP_DIM as i32,
                        DIT_HIDDEN as i32,
                    )?,
                    ff_out_bias_f32: vec_buf(&format!("{p}.mlp.ff.2.bias"), DIT_HIDDEN)?,
                });
            }
            Ok(blocks)
        };

        let rope_freq_factors = |inv_freq_name: &str| -> Result<MetalBuffer> {
            let inv_freq = raw.tensor_to_f32_vec(inv_freq_name)?;
            if inv_freq.len() != DIT_HEAD_DIM / 2 {
                bail!("unexpected inv_freq len {} for `{inv_freq_name}`", inv_freq.len());
            }
            let factors: Vec<f32> = inv_freq
                .iter()
                .enumerate()
                .map(|(ic, &inv_f)| {
                    let base_theta = DIT_ROPE_BASE.powf(-((2 * ic) as f32) / (DIT_HEAD_DIM as f32));
                    base_theta / inv_f.max(1e-12)
                })
                .collect();
            backend.buffer_from_f32(&factors)
        };

        // 1. Qwen2.5-0.5B Backbone + StopHead
        let embed_tokens = tref(
            "model.model.embed_tokens.weight",
            QWEN_HIDDEN as i32,
            QWEN_VOCAB_SIZE as i32,
        )?;
        let llm_layers = load_qwen2_layers("model.model.layers")?;
        let llm_norm_f32 = vec_buf("model.model.norm.weight", QWEN_HIDDEN)?;
        let stop_head_w_f32 = raw.tensor_to_f32_vec("stop_head.weight")?;
        let stop_b_vec = raw.tensor_to_f32_vec("stop_head.bias")?;
        if stop_head_w_f32.len() != 2 * QWEN_HIDDEN || stop_b_vec.len() != 2 {
            bail!("unexpected stop_head shapes in Ming 3.0 TTS GGUF");
        }
        let stop_head_b_f32 = [stop_b_vec[0], stop_b_vec[1]];

        // 2. FlowLoss CFM DiT
        let cond_bias_host = raw.tensor_to_f32_vec("flowloss.cfm.model.c_embedder.cond_embedder.bias")?;
        let cond_bias_f32 = backend.buffer_from_f32(&cond_bias_host)?;
        let cond_proj = tref(
            "flowloss.cfm.model.c_embedder.cond_embedder.weight",
            QWEN_HIDDEN as i32,
            DIT_HIDDEN as i32,
        )?;
        let x_proj = tref(
            "flowloss.cfm.model.x_embedder.weight",
            LATENT_DIM as i32,
            DIT_HIDDEN as i32,
        )?;
        let x_bias_f32 = vec_buf("flowloss.cfm.model.x_embedder.bias", DIT_HIDDEN)?;
        let time_mlp_0 = tref(
            "flowloss.cfm.model.t_embedder.time_mlp.0.weight",
            256,
            DIT_HIDDEN as i32,
        )?;
        let time_mlp_0_bias_f32 =
            vec_buf("flowloss.cfm.model.t_embedder.time_mlp.0.bias", DIT_HIDDEN)?;
        let time_mlp_2 = tref(
            "flowloss.cfm.model.t_embedder.time_mlp.2.weight",
            DIT_HIDDEN as i32,
            DIT_HIDDEN as i32,
        )?;
        let time_mlp_2_bias_f32 =
            vec_buf("flowloss.cfm.model.t_embedder.time_mlp.2.bias", DIT_HIDDEN)?;

        // Block-diagonal CFG mask [6, 32]: rows 0..3 attend to 0..3; rows 3..6 attend to 3..6
        let mut cfg_mask = vec![f16::NEG_INFINITY; 6 * 32];
        for r in 0..3 {
            for c in 0..3 {
                cfg_mask[r * 32 + c] = f16::ZERO;
            }
        }
        for r in 3..6 {
            for c in 3..6 {
                cfg_mask[r * 32 + c] = f16::ZERO;
            }
        }

        let default_schedule_10 = build_cfm_schedule(
            &backend,
            &gguf,
            10,
            time_mlp_0,
            &time_mlp_0_bias_f32,
            time_mlp_2,
            &time_mlp_2_bias_f32,
            &cond_bias_host,
        )?;

        let flow = FlowMatchingWeights {
            cond_proj,
            cond_bias_f32,
            cond_bias_host,
            x_proj,
            x_bias_f32,
            time_mlp_0,
            time_mlp_0_bias_f32,
            time_mlp_2,
            time_mlp_2_bias_f32,
            rope_freq_factors_f32: rope_freq_factors("flowloss.cfm.model.rotary_embed.inv_freq")?,
            rope_pos_i32: backend.buffer_from_i32(&[0, 1, 2, 0, 1, 2])?,
            cfg_mask_f16: backend.buffer_from_f16(&cfg_mask)?,
            blocks: load_dit_blocks("flowloss.cfm.model.blocks")?,
            norm_final_f32: vec_buf("flowloss.cfm.model.final_layer.norm_final.weight", DIT_HIDDEN)?,
            final_linear: tref(
                "flowloss.cfm.model.final_layer.linear.weight",
                DIT_HIDDEN as i32,
                LATENT_DIM as i32,
            )?,
            final_bias_f32: vec_buf("flowloss.cfm.model.final_layer.linear.bias", LATENT_DIM)?,
            default_schedule_10,
        };

        // 3. Aggregator (`linear_proj_audio.*`)
        let mut agg_mask = vec![f16::NEG_INFINITY; 2 * 32];
        for r in 0..2 {
            for c in 0..2 {
                agg_mask[r * 32 + c] = f16::ZERO;
            }
        }
        let aggregator = AggregatorWeights {
            cls_embed_f32: vec_buf("linear_proj_audio.word_embedder.weight", DIT_HIDDEN)?,
            x_proj: tref(
                "linear_proj_audio.x_embedder.weight",
                LATENT_DIM as i32,
                DIT_HIDDEN as i32,
            )?,
            x_bias_f32: vec_buf("linear_proj_audio.x_embedder.bias", DIT_HIDDEN)?,
            rope_freq_factors_f32: rope_freq_factors("linear_proj_audio.rotary_embed.inv_freq")?,
            rope_pos_i32: backend.buffer_from_i32(&[0, 1])?,
            attn_mask_f16: backend.buffer_from_f16(&agg_mask)?,
            blocks: load_dit_blocks("linear_proj_audio.blocks")?,
            norm_final_f32: vec_buf("linear_proj_audio.final_layer.norm_final.weight", DIT_HIDDEN)?,
            final_linear: tref(
                "linear_proj_audio.final_layer.linear.weight",
                DIT_HIDDEN as i32,
                QWEN_HIDDEN as i32,
            )?,
            final_bias_f32: vec_buf("linear_proj_audio.final_layer.linear.bias", QWEN_HIDDEN)?,
        };

        // 4. AudioVAE Decoder (`audio.decoder.*`)
        let istft_window = raw
            .tensor_to_f32_vec("audio.decoder.head.istft.window")
            .context("missing `audio.decoder.head.istft.window`")?;
        let istft = GpuIstft::new(&backend, &istft_window)?;
        let vae = AudioVaeDecoderWeights {
            fc1: tref("audio.decoder.fc1.weight", LATENT_DIM as i32, QWEN_HIDDEN as i32)?,
            fc1_bias_f32: vec_buf("audio.decoder.fc1.bias", QWEN_HIDDEN)?,
            layers: load_qwen2_layers("audio.decoder.decoder.layers")?,
            norm_f32: vec_buf("audio.decoder.decoder.norm.weight", QWEN_HIDDEN)?,
            head_out: tref(
                "audio.decoder.head.out.weight",
                QWEN_HIDDEN as i32,
                VAE_HEAD_OUT_DIM as i32,
            )?,
            head_out_bias_f32: vec_buf("audio.decoder.head.out.bias", VAE_HEAD_OUT_DIM)?,
            istft,
        };

        // 5. Zero-shot `CAM++` speaker encoder (`speaker/speaker_encoder.*` + `spk_head.*`)
        let speaker_encoder = CampplusSpeakerEncoder::from_gguf(raw)
            .context("failed to load embedded `CAMPPlus` speaker encoder from Ming 3.0 TTS GGUF")?;

        Ok(Self {
            backend,
            gguf,
            tokenizer,
            embed_tokens,
            llm_layers,
            llm_norm_f32,
            stop_head_w_f32,
            stop_head_b_f32,
            flow,
            aggregator,
            vae,
            speaker_encoder,
        })
    }

    #[inline]
    pub fn slice(&self, r: TensorRef) -> BufferSlice<'_> {
        self.gguf.slice_at(r.offset)
    }

    pub fn build_custom_cfm_schedule(&self, steps: usize) -> Result<FlowCfmSchedule> {
        build_cfm_schedule(
            &self.backend,
            &self.gguf,
            steps,
            self.flow.time_mlp_0,
            &self.flow.time_mlp_0_bias_f32,
            self.flow.time_mlp_2,
            &self.flow.time_mlp_2_bias_f32,
            &self.flow.cond_bias_host,
        )
    }
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn build_cfm_schedule(
    backend: &MetalBackend,
    gguf: &MetalGguf,
    steps: usize,
    time_mlp_0: TensorRef,
    time_mlp_0_bias_f32: &MetalBuffer,
    time_mlp_2: TensorRef,
    time_mlp_2_bias_f32: &MetalBuffer,
    cond_bias_host: &[f32],
) -> Result<FlowCfmSchedule> {
    if steps == 0 {
        bail!("CFM flow steps must be >= 1");
    }
    // Exact `get_epss_timesteps` + `sway_sampling_coef = -1.0` from `fm/CFM.py`
    let raw_grid: Vec<f64> = match steps {
        5 => vec![0.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        6 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 16.0, 32.0],
        7 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 16.0, 24.0, 32.0],
        10 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0],
        12 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0],
        16 => vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0,
            32.0,
        ],
        n => (0..=n).map(|i| (i as f64) * 32.0 / (n as f64)).collect(),
    };

    let t_sway: Vec<f64> = raw_grid
        .iter()
        .map(|&g| {
            let u = g / 32.0;
            // sway_sampling_coef = -1.0 => u - (cos(pi/2 * u) - 1 + u) = 1 - cos(pi/2 * u)
            1.0 - (FRAC_PI_2 * u).cos()
        })
        .collect();

    let dt: Vec<f32> = (0..steps)
        .map(|s| (t_sway[s + 1] - t_sway[s]) as f32)
        .collect();

    // `SinusPositionEmbedding(dim=256, scale=1000.0)` from `fm/dit.py`
    let half_dim = 128usize;
    let freq_step = (10_000.0f64).ln() / ((half_dim - 1) as f64);
    let mut sinus_host = vec![0.0f32; steps * 256];
    for s in 0..steps {
        let t_val = t_sway[s];
        let row = &mut sinus_host[s * 256..(s + 1) * 256];
        for i in 0..half_dim {
            let freq = (-(i as f64) * freq_step).exp();
            let arg = 1000.0 * t_val * freq;
            row[i] = arg.sin() as f32;
            row[half_dim + i] = arg.cos() as f32;
        }
    }

    let sinus_buf = backend.buffer_from_f32(&sinus_host)?;
    let mid_buf = backend.alloc_f32(steps * DIT_HIDDEN)?;
    let t_emb_f32 = backend.alloc_f32(steps * DIT_HIDDEN)?;

    backend.with_batch(|enc| {
        enc.mul_mat_2d(
            gguf.slice_at(time_mlp_0.offset),
            time_mlp_0.dtype,
            256,
            DIT_HIDDEN as i32,
            BufferSlice::from(&sinus_buf),
            steps as i32,
            BufferSlice::from(&mid_buf),
        )?;
        enc.bin_f32(
            qv_kernels::BinOp::Add,
            BufferSlice::from(&mid_buf),
            [DIT_HIDDEN as i32, steps as i32, 1],
            BufferSlice::from(time_mlp_0_bias_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&mid_buf),
        )?;
        enc.unary_f32(
            qv_kernels::UnaryOp::Silu,
            BufferSlice::from(&mid_buf),
            BufferSlice::from(&mid_buf),
            (steps * DIT_HIDDEN) as i32,
        )?;
        enc.mul_mat_2d(
            gguf.slice_at(time_mlp_2.offset),
            time_mlp_2.dtype,
            DIT_HIDDEN as i32,
            DIT_HIDDEN as i32,
            BufferSlice::from(&mid_buf),
            steps as i32,
            BufferSlice::from(&t_emb_f32),
        )?;
        enc.bin_f32(
            qv_kernels::BinOp::Add,
            BufferSlice::from(&t_emb_f32),
            [DIT_HIDDEN as i32, steps as i32, 1],
            BufferSlice::from(time_mlp_2_bias_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&t_emb_f32),
        )
    })?;

    let t_emb_slice = t_emb_f32.as_f32_slice();
    let mut uncond_y_host = vec![0.0f32; steps * DIT_HIDDEN];
    for s in 0..steps {
        for d in 0..DIT_HIDDEN {
            uncond_y_host[s * DIT_HIDDEN + d] = t_emb_slice[s * DIT_HIDDEN + d] + cond_bias_host[d];
        }
    }
    let uncond_y_f32 = backend.buffer_from_f32(&uncond_y_host)?;

    let _ = PI;
    Ok(FlowCfmSchedule {
        steps,
        dt,
        t_emb_f32,
        uncond_y_f32,
    })
}
