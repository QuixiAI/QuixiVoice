use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use half::f16;
use qv_kernels::backends::metal::{BufferSlice, MetalBackend, MetalBuffer, MetalGguf, RopeParams};
use qv_kernels::gguf::GgufValue;
use qv_kernels::{BinOp, GgmlDType, GluOp, UnaryOp};

use crate::tokenizer::{Gemma4Tokenizer, StreamingDetokenizer};

#[derive(Debug, Clone, Copy)]
struct TensorRef {
    byte_offset: usize,
    dtype: GgmlDType,
}

#[derive(Debug, Clone)]
struct LayerWeights {
    is_swa: bool,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    d_ff: usize,
    kv_cache_idx: usize,
    out_scale: f32,

    attn_norm: TensorRef,
    wq: TensorRef,
    wk: Option<TensorRef>,
    wv: Option<TensorRef>,
    wo: TensorRef,
    attn_q_norm: TensorRef,
    attn_k_norm: Option<TensorRef>,
    post_attn_norm: TensorRef,

    ffn_norm: TensorRef,
    ffn_gate: TensorRef,
    ffn_up: TensorRef,
    ffn_down: TensorRef,
    post_ffw_norm: TensorRef,

    ple_inp_gate: TensorRef,
    ple_proj: TensorRef,
    ple_post_norm: TensorRef,
}

#[derive(Debug, Clone)]
pub struct Gemma4HParams {
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_layer_kv_own: usize,
    pub n_embd: usize,
    pub n_embd_per_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim_full: usize,
    pub head_dim_swa: usize,
    pub max_q_dim: usize,
    pub max_kv_dim: usize,
    pub max_d_ff: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub rope_freq_base_full: f32,
    pub rope_freq_base_swa: f32,
    pub final_logit_softcap: f32,
}

/// Immutable, zero-copy unified-memory Gemma 4 E2B GGUF model + BPE tokenizer.
/// Can be shared across sessions (`Arc<Gemma4Model>`) with zero weight duplication.
pub struct Gemma4Model {
    backend: MetalBackend,
    gguf: MetalGguf,
    tokenizer: Gemma4Tokenizer,
    hparams: Gemma4HParams,

    tok_embd: TensorRef,
    output_head: TensorRef,
    output_norm: TensorRef,
    per_layer_tok_embd: TensorRef,
    per_layer_model_proj: TensorRef,
    rope_freqs_full: Option<TensorRef>,
    proj_norm_scaled: MetalBuffer,
    layers: Vec<LayerWeights>,
}

impl Gemma4Model {
    pub fn load(backend: MetalBackend, gguf_path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let gguf = MetalGguf::open(&backend, gguf_path.as_ref()).with_context(|| {
            format!(
                "failed to open Gemma 4 GGUF at {}",
                gguf_path.as_ref().display()
            )
        })?;
        let f = gguf.gguf();
        let arch = f.get_str("general.architecture").unwrap_or("");
        if arch != "gemma4" {
            bail!("expected general.architecture == `gemma4`, got `{arch}`");
        }

        let tokenizer = Gemma4Tokenizer::from_gguf(f)?;
        let n_vocab = tokenizer.vocab_size();
        let n_layer = f
            .get_usize("gemma4.block_count")
            .context("missing gemma4.block_count")?;
        let n_kv_shared = f.get_usize("gemma4.attention.shared_kv_layers").unwrap_or(0);
        if n_kv_shared >= n_layer {
            bail!("invalid shared_kv_layers={n_kv_shared} for n_layer={n_layer}");
        }
        let n_layer_kv_own = n_layer - n_kv_shared;

        let n_embd = f
            .get_usize("gemma4.embedding_length")
            .context("missing gemma4.embedding_length")?;
        let n_embd_per_layer = f
            .get_usize("gemma4.embedding_length_per_layer_input")
            .unwrap_or(256);
        let n_head = f.get_usize("gemma4.attention.head_count").unwrap_or(8);
        let n_head_kv = f.get_usize("gemma4.attention.head_count_kv").unwrap_or(1);
        let head_dim_full = f.get_usize("gemma4.attention.key_length").unwrap_or(512);
        let head_dim_swa = f
            .get_usize("gemma4.attention.key_length_swa")
            .unwrap_or(256);
        let sliding_window = f.get_usize("gemma4.attention.sliding_window").unwrap_or(512);
        let rms_eps = f
            .get_f32("gemma4.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_freq_base_full = f.get_f32("gemma4.rope.freq_base").unwrap_or(1_000_000.0);
        let rope_freq_base_swa = f.get_f32("gemma4.rope.freq_base_swa").unwrap_or(10_000.0);
        let final_logit_softcap = f.get_f32("gemma4.final_logit_softcapping").unwrap_or(30.0);

        let is_swa_vec: Vec<bool> = f
            .metadata()
            .get("gemma4.attention.sliding_window_pattern")
            .and_then(GgufValue::as_bools)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| (0..n_layer).map(|i| (i + 1) % 5 != 0).collect());

        let ffn_lengths: Vec<usize> = match f.metadata().get("gemma4.feed_forward_length") {
            Some(GgufValue::U32s(v)) => v.iter().map(|&x| x as usize).collect(),
            Some(GgufValue::I32s(v)) => v.iter().map(|&x| x as usize).collect(),
            Some(other) => {
                let d = other.as_usize().unwrap_or(6144);
                vec![d; n_layer]
            }
            None => vec![6144; n_layer],
        };

        let tref = |name: &str| -> Result<TensorRef> {
            let info = f.require_tensor(name)?;
            Ok(TensorRef {
                byte_offset: info.file_offset,
                dtype: info.dtype,
            })
        };
        let opt_tref = |name: &str| -> Option<TensorRef> {
            f.tensor_info(name).map(|info| TensorRef {
                byte_offset: info.file_offset,
                dtype: info.dtype,
            })
        };

        let tok_embd = tref("token_embd.weight")?;
        let output_head = opt_tref("output.weight").unwrap_or(tok_embd);
        let output_norm = tref("output_norm.weight")?;
        let per_layer_tok_embd = tref("per_layer_token_embd.weight")?;
        let per_layer_model_proj = tref("per_layer_model_proj.weight")?;
        let rope_freqs_full = opt_tref("rope_freqs.weight");

        // Pre-scale `per_layer_proj_norm.weight` by `1 / sqrt(2.0)` (`gemma4.cpp` line 543)
        let raw_proj_norm = f.tensor_to_f32_vec("per_layer_proj_norm.weight")?;
        let inv_sqrt2 = 1.0f32 / 2.0f32.sqrt();
        let scaled_proj_norm: Vec<f32> = raw_proj_norm.into_iter().map(|v| v * inv_sqrt2).collect();
        let proj_norm_scaled = backend.buffer_from_f32(&scaled_proj_norm)?;

        // Locate last KV-owning SWA layer and last KV-owning Full layer (`gemma4.cpp` lines 16-18)
        let last_kv_swa = (0..n_layer_kv_own)
            .rev()
            .find(|&i| is_swa_vec[i])
            .unwrap_or(n_layer_kv_own.saturating_sub(2));
        let last_kv_full = (0..n_layer_kv_own)
            .rev()
            .find(|&i| !is_swa_vec[i])
            .unwrap_or(n_layer_kv_own.saturating_sub(1));

        let mut layers = Vec::with_capacity(n_layer);
        let mut max_q_dim = 0usize;
        let mut max_kv_dim = 0usize;
        let mut max_d_ff = 0usize;

        for il in 0..n_layer {
            let is_swa = is_swa_vec[il];
            let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;
            let d_ff = ffn_lengths[il];
            max_q_dim = max_q_dim.max(q_dim);
            max_kv_dim = max_kv_dim.max(kv_dim);
            max_d_ff = max_d_ff.max(d_ff);

            let has_kv = il < n_layer_kv_own;
            let kv_cache_idx = if has_kv {
                il
            } else if is_swa {
                last_kv_swa
            } else {
                last_kv_full
            };

            let scale_name = format!("blk.{il}.layer_output_scale.weight");
            let out_scale = if f.tensor_info(&scale_name).is_some() {
                f.tensor_to_f32_vec(&scale_name)?
                    .first()
                    .copied()
                    .unwrap_or(1.0)
            } else {
                1.0
            };

            layers.push(LayerWeights {
                is_swa,
                head_dim,
                q_dim,
                kv_dim,
                d_ff,
                kv_cache_idx,
                out_scale,
                attn_norm: tref(&format!("blk.{il}.attn_norm.weight"))?,
                wq: tref(&format!("blk.{il}.attn_q.weight"))?,
                wk: if has_kv {
                    Some(tref(&format!("blk.{il}.attn_k.weight"))?)
                } else {
                    None
                },
                wv: if has_kv {
                    opt_tref(&format!("blk.{il}.attn_v.weight"))
                } else {
                    None
                },
                wo: tref(&format!("blk.{il}.attn_output.weight"))?,
                attn_q_norm: tref(&format!("blk.{il}.attn_q_norm.weight"))?,
                attn_k_norm: if has_kv {
                    Some(tref(&format!("blk.{il}.attn_k_norm.weight"))?)
                } else {
                    None
                },
                post_attn_norm: tref(&format!("blk.{il}.post_attention_norm.weight"))?,
                ffn_norm: tref(&format!("blk.{il}.ffn_norm.weight"))?,
                ffn_gate: tref(&format!("blk.{il}.ffn_gate.weight"))?,
                ffn_up: tref(&format!("blk.{il}.ffn_up.weight"))?,
                ffn_down: tref(&format!("blk.{il}.ffn_down.weight"))?,
                post_ffw_norm: tref(&format!("blk.{il}.post_ffw_norm.weight"))?,
                ple_inp_gate: tref(&format!("blk.{il}.inp_gate.weight"))?,
                ple_proj: tref(&format!("blk.{il}.proj.weight"))?,
                ple_post_norm: tref(&format!("blk.{il}.post_norm.weight"))?,
            });
        }

        let hparams = Gemma4HParams {
            n_vocab,
            n_layer,
            n_layer_kv_own,
            n_embd,
            n_embd_per_layer,
            n_head,
            n_head_kv,
            head_dim_full,
            head_dim_swa,
            max_q_dim,
            max_kv_dim,
            max_d_ff,
            sliding_window,
            rms_eps,
            rope_freq_base_full,
            rope_freq_base_swa,
            final_logit_softcap,
        };

        Ok(Arc::new(Self {
            backend,
            gguf,
            tokenizer,
            hparams,
            tok_embd,
            output_head,
            output_norm,
            per_layer_tok_embd,
            per_layer_model_proj,
            rope_freqs_full,
            proj_norm_scaled,
            layers,
        }))
    }

    pub fn backend(&self) -> &MetalBackend {
        &self.backend
    }

    pub fn tokenizer(&self) -> &Gemma4Tokenizer {
        &self.tokenizer
    }

    pub fn hparams(&self) -> &Gemma4HParams {
        &self.hparams
    }

    pub fn is_zero_copy(&self) -> bool {
        self.gguf.is_zero_copy()
    }

    fn slice(&self, tr: TensorRef) -> BufferSlice<'_> {
        // Borrow directly from the zero-copy `MTLBuffer` backing `self.gguf`!
        let (base, _) = self
            .gguf
            .tensor_slice("token_embd.weight")
            .expect("verified at load");
        BufferSlice {
            buf: base.buf,
            byte_offset: tr.byte_offset,
        }
    }
}

struct KvLayerCache {
    k_f16: MetalBuffer,
    v_f16: MetalBuffer,
}

struct Gemma4Workspace {
    max_batch: usize,
    tok_ids: MetalBuffer,
    positions: MetalBuffer,
    mask_full: MetalBuffer,
    mask_swa: MetalBuffer,
    mask_host_scratch: Vec<f16>,

    inp_l: MetalBuffer,
    pruned_inp_l: MetalBuffer,
    ple_tok: MetalBuffer,
    ple_proj: MetalBuffer,
    ple_perm: MetalBuffer,

    cur: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    q_rope: MetalBuffer,
    k_rope: MetalBuffer,
    attn_out: MetalBuffer,
    attn_res: MetalBuffer,

    ffn_gate_buf: MetalBuffer,
    ffn_up_buf: MetalBuffer,
    ffn_act: MetalBuffer,
    ffn_res: MetalBuffer,
    ple_gate: MetalBuffer,

    final_norm: MetalBuffer,
    logits: MetalBuffer,
    argmax_i32: MetalBuffer,
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub reused_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 96,
            temperature: 0.0,
            repeat_penalty: 1.08,
            repeat_last_n: 48,
        }
    }
}

/// Stateful Gemma 4 E2B inference session with prefix-reusable KV cache on Apple Metal.
pub struct Gemma4Session {
    model: Arc<Gemma4Model>,
    max_seq_len: usize,
    kv_caches: Vec<KvLayerCache>,
    cached_tokens: Vec<i32>,
    ws: Gemma4Workspace,
}

impl Gemma4Session {
    pub fn new(model: Arc<Gemma4Model>, max_seq_len: usize, max_batch: usize) -> Result<Self> {
        let max_seq_aligned = max_seq_len.max(64).div_ceil(32) * 32;
        let max_batch = max_batch.max(1);
        let b = model.backend();
        let hp = model.hparams();

        let mut kv_caches = Vec::with_capacity(hp.n_layer_kv_own);
        for il in 0..hp.n_layer_kv_own {
            let kv_dim = model.layers[il].kv_dim;
            kv_caches.push(KvLayerCache {
                k_f16: b.alloc_f16(max_seq_aligned * kv_dim)?,
                v_f16: b.alloc_f16(max_seq_aligned * kv_dim)?,
            });
        }

        let ple_total_dim = hp.n_embd_per_layer * hp.n_layer;
        let ws = Gemma4Workspace {
            max_batch,
            tok_ids: b.alloc_buffer(max_batch * 4)?,
            positions: b.alloc_buffer(max_batch * 4)?,
            mask_full: b.alloc_f16(max_batch * max_seq_aligned)?,
            mask_swa: b.alloc_f16(max_batch * max_seq_aligned)?,
            mask_host_scratch: vec![f16::NEG_INFINITY; max_batch * max_seq_aligned],

            inp_l: b.alloc_f32(max_batch * hp.n_embd)?,
            pruned_inp_l: b.alloc_f32(hp.n_embd)?,
            ple_tok: b.alloc_f32(max_batch * ple_total_dim)?,
            ple_proj: b.alloc_f32(max_batch * ple_total_dim)?,
            ple_perm: b.alloc_f32(max_batch * ple_total_dim)?,

            cur: b.alloc_f32(max_batch * hp.n_embd)?,
            q_buf: b.alloc_f32(max_batch * hp.max_q_dim)?,
            k_buf: b.alloc_f32(max_batch * hp.max_kv_dim)?,
            v_buf: b.alloc_f32(max_batch * hp.max_kv_dim)?,
            q_rope: b.alloc_f32(max_batch * hp.max_q_dim)?,
            k_rope: b.alloc_f32(max_batch * hp.max_kv_dim)?,
            attn_out: b.alloc_f32(max_batch * hp.max_q_dim)?,
            attn_res: b.alloc_f32(max_batch * hp.n_embd)?,

            ffn_gate_buf: b.alloc_f32(max_batch * hp.max_d_ff)?,
            ffn_up_buf: b.alloc_f32(max_batch * hp.max_d_ff)?,
            ffn_act: b.alloc_f32(max_batch * hp.max_d_ff)?,
            ffn_res: b.alloc_f32(max_batch * hp.n_embd)?,
            ple_gate: b.alloc_f32(max_batch * hp.n_embd_per_layer)?,

            final_norm: b.alloc_f32(hp.n_embd)?,
            logits: b.alloc_f32(hp.n_vocab)?,
            argmax_i32: b.alloc_buffer(4)?,
        };

        Ok(Self {
            model,
            max_seq_len: max_seq_aligned,
            kv_caches,
            cached_tokens: Vec::with_capacity(max_seq_aligned),
            ws,
        })
    }

    pub fn clear_kv_cache(&mut self) {
        self.cached_tokens.clear();
    }

    pub fn model(&self) -> &Arc<Gemma4Model> {
        &self.model
    }

    /// Generates text from `prompt_tokens`, automatically reusing the longest matching KV prefix
    /// from previous turns or pre-revision speech.
    pub fn generate(
        &mut self,
        prompt_tokens: &[i32],
        cfg: &SamplingConfig,
    ) -> Result<(String, GenerationStats)> {
        self.generate_streaming(prompt_tokens, cfg, |_| Ok(true))
    }

    /// Generates from `prompt_tokens` while streaming each newly decoded UTF-8 token delta to `on_delta`.
    /// Returning `Ok(false)` from `on_delta` halts generation cleanly while leaving the KV cache consistent.
    pub fn generate_streaming(
        &mut self,
        prompt_tokens: &[i32],
        cfg: &SamplingConfig,
        mut on_delta: impl FnMut(&str) -> Result<bool>,
    ) -> Result<(String, GenerationStats)> {
        if prompt_tokens.is_empty() {
            bail!("prompt_tokens must not be empty");
        }
        if prompt_tokens.len() + cfg.max_new_tokens > self.max_seq_len {
            bail!(
                "prompt ({}) + max_new_tokens ({}) exceeds session max_seq_len ({})",
                prompt_tokens.len(),
                cfg.max_new_tokens,
                self.max_seq_len
            );
        }

        let t0 = Instant::now();

        // Find longest common token prefix with current KV cache, keeping >= 1 token to evaluate logits.
        let common = self
            .cached_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let reuse_len = common.min(prompt_tokens.len() - 1);
        self.cached_tokens.truncate(reuse_len);

        let to_prefill = &prompt_tokens[reuse_len..];
        let mut cursor = 0usize;
        while cursor < to_prefill.len() {
            let chunk_len = (to_prefill.len() - cursor).min(self.ws.max_batch);
            let is_last_chunk = cursor + chunk_len == to_prefill.len();
            let start_pos = reuse_len + cursor;
            let chunk = &to_prefill[cursor..cursor + chunk_len];
            self.forward_chunk(chunk, start_pos, is_last_chunk)?;
            self.cached_tokens.extend_from_slice(chunk);
            cursor += chunk_len;
        }

        let mut next_tok = self.sample_next_token(cfg);
        let ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        // Materialize clones / refs needed during decode
        let model = Arc::clone(&self.model);
        let tok_ref = model.tokenizer();
        let mut detok = StreamingDetokenizer::new(tok_ref);
        let mut generated_tokens = 0usize;

        if !tok_ref.is_eog(next_tok) && cfg.max_new_tokens > 0 {
            let delta = detok.push_token(next_tok).to_owned();
            generated_tokens += 1;
            let mut keep_going = if delta.is_empty() {
                true
            } else {
                on_delta(&delta)?
            };

            for _step in 1..cfg.max_new_tokens {
                if !keep_going {
                    break;
                }
                let pos = self.cached_tokens.len();
                let single = [next_tok];
                self.forward_chunk(&single, pos, true)?;
                self.cached_tokens.push(next_tok);

                next_tok = self.sample_next_token(cfg);
                if tok_ref.is_eog(next_tok) {
                    break;
                }
                let delta = detok.push_token(next_tok).to_owned();
                generated_tokens += 1;
                if !delta.is_empty() {
                    keep_going = on_delta(&delta)?;
                }
            }
        }

        let text = detok.finish();
        let total_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        Ok((
            text,
            GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                reused_prefix_tokens: reuse_len,
                generated_tokens,
                ttft_ms,
                total_ms,
            },
        ))
    }

    fn sample_next_token(&self, cfg: &SamplingConfig) -> i32 {
        // Pure greedy without repetition penalty uses the on-GPU argmax directly (4 bytes!).
        if cfg.temperature <= 0.0 && cfg.repeat_penalty <= 1.0 {
            return self.ws.argmax_i32.as_i32_slice()[0];
        }

        // Unified memory zero-copy read of softcapped logits with light repetition penalty.
        let logits = self.ws.logits.as_f32_slice();
        let window_start = self.cached_tokens.len().saturating_sub(cfg.repeat_last_n);
        let recent = &self.cached_tokens[window_start..];

        let mut penalized: Vec<(usize, f32)> = Vec::with_capacity(recent.len());
        if cfg.repeat_penalty > 1.0 {
            for &tid in recent {
                let idx = tid as usize;
                if idx < logits.len() && !penalized.iter().any(|&(i, _)| i == idx) {
                    let raw = logits[idx];
                    let adj = if raw > 0.0 {
                        raw / cfg.repeat_penalty
                    } else {
                        raw * cfg.repeat_penalty
                    };
                    penalized.push((idx, adj));
                }
            }
        }

        // Fast argmax scan over 262k unified-memory floats (~80 µs in release)
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }

        // Check if `best_idx` was penalized downward; if so, re-evaluate accurately
        if penalized.iter().any(|&(i, _)| i == best_idx) {
            best_idx = 0;
            best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                let eff = penalized
                    .iter()
                    .find(|&&(i, _)| i == idx)
                    .map_or(val, |&(_, p)| p);
                if eff > best_val {
                    best_val = eff;
                    best_idx = idx;
                }
            }
        }

        best_idx as i32
    }

    fn forward_chunk(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        compute_logits: bool,
    ) -> Result<()> {
        let n = tokens.len();
        debug_assert!(n >= 1 && n <= self.ws.max_batch);

        let kv_end = start_pos + n;
        let n_kv_aligned = kv_end.div_ceil(32) * 32;
        let hp = self.model.hparams().clone();

        // 1. Write token IDs, positions, and causal / SWA masks into unified-memory buffers
        self.ws.tok_ids.write_i32(0, tokens);
        let pos_vec: Vec<i32> = (0..n).map(|i| (start_pos + i) as i32).collect();
        self.ws.positions.write_i32(0, &pos_vec);

        let mask_len = n * n_kv_aligned;
        {
            let scratch = &mut self.ws.mask_host_scratch[..mask_len];
            for q in 0..n {
                let p = start_pos + q;
                let row = &mut scratch[q * n_kv_aligned..(q + 1) * n_kv_aligned];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = if k <= p {
                        f16::ZERO
                    } else {
                        f16::NEG_INFINITY
                    };
                }
            }
            self.ws.mask_full.write_f16(0, scratch);

            for q in 0..n {
                let p = start_pos + q;
                let row = &mut scratch[q * n_kv_aligned..(q + 1) * n_kv_aligned];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = if k <= p && (p - k) < hp.sliding_window {
                        f16::ZERO
                    } else {
                        f16::NEG_INFINITY
                    };
                }
            }
            self.ws.mask_swa.write_f16(0, scratch);
        }

        let model = &self.model;
        let ws = &self.ws;
        let kv_caches = &self.kv_caches;

        let end_layer = if compute_logits {
            hp.n_layer
        } else {
            hp.n_layer_kv_own
        };

        let rope_swa = RopeParams {
            n_dims: hp.head_dim_swa as i32,
            is_neox: true,
            n_ctx_orig: 131_072,
            freq_base: hp.rope_freq_base_swa,
            ..RopeParams::default()
        };
        let rope_full = RopeParams {
            n_dims: hp.head_dim_full as i32,
            is_neox: true,
            n_ctx_orig: 131_072,
            freq_base: hp.rope_freq_base_full,
            ..RopeParams::default()
        };

        // 2. Encode the entire 35-layer Gemma 4 E2B forward pass in ONE Metal command buffer!
        model.backend().with_batch(|enc| {
            let n_i32 = n as i32;
            let n_embd_i32 = hp.n_embd as i32;
            let ple_dim = hp.n_embd_per_layer;
            let ple_total = ple_dim * hp.n_layer;

            // 2a. Token Embedding * sqrt(n_embd)
            enc.get_rows(
                model.slice(model.tok_embd),
                model.tok_embd.dtype,
                n_embd_i32,
                hp.n_vocab as i32,
                (&ws.tok_ids).into(),
                n_i32,
                (&ws.inp_l).into(),
            )?;
            enc.scale_bias_f32(
                (&ws.inp_l).into(),
                (&ws.inp_l).into(),
                (n * hp.n_embd) as i32,
                (hp.n_embd as f32).sqrt(),
                0.0,
            )?;

            // 2b. Per-Layer Input Embeddings (PLE):
            //     `ple_tok = get_rows(per_layer_tok_embd, tok_ids) * (sqrt(256) / sqrt(2))`
            //     `ple_proj = rms_norm(mul_mat(per_layer_model_proj, inp_l), eps * n_embd) * (proj_norm / sqrt(2))`
            //     `ple = ple_proj + ple_tok` -> permute `[256, 35, n]` to `[256, n, 35]` when `n > 1`.
            enc.get_rows(
                model.slice(model.per_layer_tok_embd),
                model.per_layer_tok_embd.dtype,
                ple_total as i32,
                hp.n_vocab as i32,
                (&ws.tok_ids).into(),
                n_i32,
                (&ws.ple_tok).into(),
            )?;
            let ple_tok_scale = (ple_dim as f32).sqrt() / 2.0f32.sqrt();
            enc.scale_bias_f32(
                (&ws.ple_tok).into(),
                (&ws.ple_tok).into(),
                (n * ple_total) as i32,
                ple_tok_scale,
                0.0,
            )?;

            enc.mul_mat_2d(
                model.slice(model.per_layer_model_proj),
                model.per_layer_model_proj.dtype,
                n_embd_i32,
                ple_total as i32,
                (&ws.inp_l).into(),
                n_i32,
                (&ws.ple_proj).into(),
            )?;
            let proj_eps = hp.rms_eps * (hp.n_embd as f32);
            enc.rms_norm_f32(
                (&ws.ple_proj).into(),
                Some((&model.proj_norm_scaled).into()),
                (&ws.ple_proj).into(),
                [ple_dim as i32, hp.n_layer as i32, n_i32],
                proj_eps,
            )?;
            enc.bin_f32(
                BinOp::Add,
                (&ws.ple_proj).into(),
                [ple_dim as i32, hp.n_layer as i32, n_i32],
                (&ws.ple_tok).into(),
                [ple_dim as i32, hp.n_layer as i32, n_i32],
                (&ws.ple_tok).into(),
            )?;

            let ple_source_buf = if n > 1 {
                enc.cpy_strided(
                    (&ws.ple_tok).into(),
                    GgmlDType::F32,
                    [ple_dim as i32, n_i32, hp.n_layer as i32],
                    [4, (ple_total * 4) as u64, (ple_dim * 4) as u64],
                    (&ws.ple_perm).into(),
                    GgmlDType::F32,
                    [ple_dim as i32, n_i32, hp.n_layer as i32],
                    [4, (ple_dim * 4) as u64, (n * ple_dim * 4) as u64],
                )?;
                &ws.ple_perm
            } else {
                &ws.ple_tok
            };

            // 2c. Transformer blocks `0..end_layer`
            for il in 0..end_layer {
                // Prune non-output prompt rows at first KV-shared layer (`gemma4.cpp` line 211)
                if compute_logits && n > 1 && il == hp.n_layer_kv_own {
                    let last_row_off = (n - 1) * hp.n_embd * 4;
                    enc.cast_contiguous(
                        BufferSlice::new(&ws.inp_l, last_row_off),
                        GgmlDType::F32,
                        (&ws.pruned_inp_l).into(),
                        GgmlDType::F32,
                        n_embd_i32,
                    )?;
                }

                let pruned = compute_logits && n > 1 && il >= hp.n_layer_kv_own;
                let n_rows = if pruned { 1 } else { n };
                let n_rows_i32 = n_rows as i32;
                let active_inp_l: BufferSlice<'_> = if pruned {
                    (&ws.pruned_inp_l).into()
                } else {
                    (&ws.inp_l).into()
                };
                let pos_slice = if pruned {
                    BufferSlice::new(&ws.positions, (n - 1) * 4)
                } else {
                    (&ws.positions).into()
                };
                let mask_byte_off = if pruned {
                    (n - 1) * n_kv_aligned * 2
                } else {
                    0
                };
                let ple_byte_off = if pruned {
                    (il * n + (n - 1)) * ple_dim * 4
                } else {
                    il * n * ple_dim * 4
                };

                let lw = &model.layers[il];
                let head_dim_i32 = lw.head_dim as i32;
                let q_dim_i32 = lw.q_dim as i32;
                let kv_dim_i32 = lw.kv_dim as i32;
                let d_ff_i32 = lw.d_ff as i32;

                // Pre-attention RMSNorm
                enc.rms_norm_f32(
                    active_inp_l,
                    Some(model.slice(lw.attn_norm)),
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    hp.rms_eps,
                )?;

                let (rope_cfg, rope_ff) = if lw.is_swa {
                    (&rope_swa, None)
                } else {
                    (&rope_full, model.rope_freqs_full.map(|t| model.slice(t)))
                };

                if let (Some(wk), Some(k_norm)) = (lw.wk, lw.attn_k_norm) {
                    let wv = lw.wv.unwrap_or(wk);
                    // Own-KV layer (`0..14`): fuse Q/K/V via QuixiCore-Metal when `n_rows == 1` and `Q4_0`
                    if n_rows == 1
                        && lw.wq.dtype == GgmlDType::Q4_0
                        && wk.dtype == GgmlDType::Q4_0
                        && wv.dtype == GgmlDType::Q4_0
                    {
                        enc.qcm_q4_0_qkv(
                            model.slice(lw.wq),
                            model.slice(wk),
                            model.slice(wv),
                            (&ws.cur).into(),
                            (&ws.q_buf).into(),
                            (&ws.k_buf).into(),
                            (&ws.v_buf).into(),
                            q_dim_i32,
                            kv_dim_i32,
                            n_embd_i32,
                        )?;
                    } else {
                        enc.mul_mat_2d(
                            model.slice(lw.wq),
                            lw.wq.dtype,
                            n_embd_i32,
                            q_dim_i32,
                            (&ws.cur).into(),
                            n_rows_i32,
                            (&ws.q_buf).into(),
                        )?;
                        enc.mul_mat_2d(
                            model.slice(wk),
                            wk.dtype,
                            n_embd_i32,
                            kv_dim_i32,
                            (&ws.cur).into(),
                            n_rows_i32,
                            (&ws.k_buf).into(),
                        )?;
                        enc.mul_mat_2d(
                            model.slice(wv),
                            wv.dtype,
                            n_embd_i32,
                            kv_dim_i32,
                            (&ws.cur).into(),
                            n_rows_i32,
                            (&ws.v_buf).into(),
                        )?;
                    }

                    // Q RMSNorm, K RMSNorm, and UNWEIGHTED V RMSNorm (`gemma4.cpp` lines 289-291)
                    enc.rms_norm_f32(
                        (&ws.q_buf).into(),
                        Some(model.slice(lw.attn_q_norm)),
                        (&ws.q_buf).into(),
                        [head_dim_i32, hp.n_head as i32, n_rows_i32],
                        hp.rms_eps,
                    )?;
                    enc.rms_norm_f32(
                        (&ws.k_buf).into(),
                        Some(model.slice(k_norm)),
                        (&ws.k_buf).into(),
                        [head_dim_i32, hp.n_head_kv as i32, n_rows_i32],
                        hp.rms_eps,
                    )?;
                    enc.rms_norm_f32(
                        (&ws.v_buf).into(),
                        None,
                        (&ws.v_buf).into(),
                        [head_dim_i32, hp.n_head_kv as i32, n_rows_i32],
                        hp.rms_eps,
                    )?;

                    // NeoX RoPE on Q and K
                    enc.rope_f32(
                        (&ws.q_buf).into(),
                        pos_slice,
                        rope_ff,
                        (&ws.q_rope).into(),
                        head_dim_i32,
                        hp.n_head as i32,
                        n_rows_i32,
                        rope_cfg,
                    )?;
                    enc.rope_f32(
                        (&ws.k_buf).into(),
                        pos_slice,
                        rope_ff,
                        (&ws.k_rope).into(),
                        head_dim_i32,
                        hp.n_head_kv as i32,
                        n_rows_i32,
                        rope_cfg,
                    )?;

                    // Write rotated K & normalized V into layer's F16 KV cache at `start_pos`
                    let kv_cache = &kv_caches[lw.kv_cache_idx];
                    let cache_byte_off = start_pos * lw.kv_dim * 2;
                    enc.cast_contiguous(
                        (&ws.k_rope).into(),
                        GgmlDType::F32,
                        BufferSlice::new(&kv_cache.k_f16, cache_byte_off),
                        GgmlDType::F16,
                        (n_rows * lw.kv_dim) as i32,
                    )?;
                    enc.cast_contiguous(
                        (&ws.v_buf).into(),
                        GgmlDType::F32,
                        BufferSlice::new(&kv_cache.v_f16, cache_byte_off),
                        GgmlDType::F16,
                        (n_rows * lw.kv_dim) as i32,
                    )?;
                } else {
                    // Shared-KV layer (`15..34`): Q projection + Q norm + Q RoPE only!
                    enc.mul_mat_2d(
                        model.slice(lw.wq),
                        lw.wq.dtype,
                        n_embd_i32,
                        q_dim_i32,
                        (&ws.cur).into(),
                        n_rows_i32,
                        (&ws.q_buf).into(),
                    )?;
                    enc.rms_norm_f32(
                        (&ws.q_buf).into(),
                        Some(model.slice(lw.attn_q_norm)),
                        (&ws.q_buf).into(),
                        [head_dim_i32, hp.n_head as i32, n_rows_i32],
                        hp.rms_eps,
                    )?;
                    enc.rope_f32(
                        (&ws.q_buf).into(),
                        pos_slice,
                        rope_ff,
                        (&ws.q_rope).into(),
                        head_dim_i32,
                        hp.n_head as i32,
                        n_rows_i32,
                        rope_cfg,
                    )?;
                }

                // FlashAttention (`scale = 1.0`, reading own or shared KV cache)
                let kv_cache = &kv_caches[lw.kv_cache_idx];
                let mask_buf = if lw.is_swa {
                    &ws.mask_swa
                } else {
                    &ws.mask_full
                };
                enc.flash_attn_f16(
                    (&ws.q_rope).into(),
                    (&kv_cache.k_f16).into(),
                    (&kv_cache.v_f16).into(),
                    Some(BufferSlice::new(mask_buf, mask_byte_off)),
                    (&ws.attn_out).into(),
                    head_dim_i32,
                    hp.n_head as i32,
                    hp.n_head_kv as i32,
                    n_rows_i32,
                    n_kv_aligned as i32,
                    1.0,
                    0.0,
                )?;

                // Output projection + post_attention_norm + residual
                enc.mul_mat_2d(
                    model.slice(lw.wo),
                    lw.wo.dtype,
                    q_dim_i32,
                    n_embd_i32,
                    (&ws.attn_out).into(),
                    n_rows_i32,
                    (&ws.cur).into(),
                )?;
                enc.rms_norm_f32(
                    (&ws.cur).into(),
                    Some(model.slice(lw.post_attn_norm)),
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    hp.rms_eps,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    active_inp_l,
                    [n_embd_i32, n_rows_i32, 1],
                    (&ws.attn_res).into(),
                )?;

                // Dense FFN (`geglu` / fused `QuixiCore-Metal` `qcm_q4_0_up_gate_gelu` when `n_rows == 1`)
                enc.rms_norm_f32(
                    (&ws.attn_res).into(),
                    Some(model.slice(lw.ffn_norm)),
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    hp.rms_eps,
                )?;
                if n_rows == 1
                    && lw.ffn_up.dtype == GgmlDType::Q4_0
                    && lw.ffn_gate.dtype == GgmlDType::Q4_0
                {
                    enc.qcm_q4_0_up_gate_gelu(
                        model.slice(lw.ffn_up),
                        model.slice(lw.ffn_gate),
                        (&ws.cur).into(),
                        (&ws.ffn_act).into(),
                        d_ff_i32,
                        n_embd_i32,
                    )?;
                } else {
                    enc.mul_mat_2d(
                        model.slice(lw.ffn_gate),
                        lw.ffn_gate.dtype,
                        n_embd_i32,
                        d_ff_i32,
                        (&ws.cur).into(),
                        n_rows_i32,
                        (&ws.ffn_gate_buf).into(),
                    )?;
                    enc.mul_mat_2d(
                        model.slice(lw.ffn_up),
                        lw.ffn_up.dtype,
                        n_embd_i32,
                        d_ff_i32,
                        (&ws.cur).into(),
                        n_rows_i32,
                        (&ws.ffn_up_buf).into(),
                    )?;
                    enc.glu_f32(
                        GluOp::Geglu,
                        (&ws.ffn_gate_buf).into(),
                        (&ws.ffn_up_buf).into(),
                        (&ws.ffn_act).into(),
                        d_ff_i32,
                        n_rows_i32,
                    )?;
                }
                enc.mul_mat_2d(
                    model.slice(lw.ffn_down),
                    lw.ffn_down.dtype,
                    d_ff_i32,
                    n_embd_i32,
                    (&ws.ffn_act).into(),
                    n_rows_i32,
                    (&ws.cur).into(),
                )?;
                enc.rms_norm_f32(
                    (&ws.cur).into(),
                    Some(model.slice(lw.post_ffw_norm)),
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    hp.rms_eps,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    (&ws.attn_res).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    (&ws.ffn_res).into(),
                )?;

                // Per-Layer Embedding (PLE) residual step (`gemma4.cpp` lines 400-420)
                enc.mul_mat_2d(
                    model.slice(lw.ple_inp_gate),
                    lw.ple_inp_gate.dtype,
                    n_embd_i32,
                    ple_dim as i32,
                    (&ws.ffn_res).into(),
                    n_rows_i32,
                    (&ws.ple_gate).into(),
                )?;
                enc.unary_f32(
                    UnaryOp::Gelu,
                    (&ws.ple_gate).into(),
                    (&ws.ple_gate).into(),
                    (n_rows * ple_dim) as i32,
                )?;
                enc.bin_f32(
                    BinOp::Mul,
                    (&ws.ple_gate).into(),
                    [ple_dim as i32, n_rows_i32, 1],
                    BufferSlice::new(ple_source_buf, ple_byte_off),
                    [ple_dim as i32, n_rows_i32, 1],
                    (&ws.ple_gate).into(),
                )?;
                enc.mul_mat_2d(
                    model.slice(lw.ple_proj),
                    lw.ple_proj.dtype,
                    ple_dim as i32,
                    n_embd_i32,
                    (&ws.ple_gate).into(),
                    n_rows_i32,
                    (&ws.cur).into(),
                )?;
                enc.rms_norm_f32(
                    (&ws.cur).into(),
                    Some(model.slice(lw.ple_post_norm)),
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    hp.rms_eps,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.ffn_res).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    (&ws.cur).into(),
                    [n_embd_i32, n_rows_i32, 1],
                    active_inp_l,
                )?;

                if (lw.out_scale - 1.0).abs() > 1e-7 {
                    enc.scale_bias_f32(
                        active_inp_l,
                        active_inp_l,
                        (n_rows * hp.n_embd) as i32,
                        lw.out_scale,
                        0.0,
                    )?;
                }
            }

            if compute_logits {
                let last_hidden = if n > 1 && hp.n_layer > hp.n_layer_kv_own {
                    (&ws.pruned_inp_l).into()
                } else {
                    BufferSlice::new(&ws.inp_l, (n - 1) * hp.n_embd * 4)
                };

                enc.rms_norm_f32(
                    last_hidden,
                    Some(model.slice(model.output_norm)),
                    (&ws.final_norm).into(),
                    [n_embd_i32, 1, 1],
                    hp.rms_eps,
                )?;
                enc.mul_mat_2d(
                    model.slice(model.output_head),
                    model.output_head.dtype,
                    n_embd_i32,
                    hp.n_vocab as i32,
                    (&ws.final_norm).into(),
                    1,
                    (&ws.logits).into(),
                )?;
                if hp.final_logit_softcap > 0.0 {
                    enc.qcm_logits_softcap_f32(
                        (&ws.logits).into(),
                        (&ws.logits).into(),
                        hp.n_vocab as u32,
                        hp.final_logit_softcap,
                    )?;
                }
                enc.qcm_argmax_f32(
                    (&ws.logits).into(),
                    (&ws.argmax_i32).into(),
                    1,
                    hp.n_vocab as i32,
                )?;
            }

            Ok(())
        })
    }
}
