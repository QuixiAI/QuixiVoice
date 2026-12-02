use anyhow::Result;
use qv_audio::{AsrChunkPreset, StreamingResampler};
use qv_core::{AsrSession, AudioObservation, HypothesisStability, SpeechHypothesis};
use qv_kernels::backends::metal::{BufferSlice, MetalBuffer};
use qv_kernels::{BinOp, GgmlDType, UnaryOp};

use crate::NemotronConfig;
use crate::frontend::{ASR_SAMPLE_RATE_HZ, HOP_LENGTH, MelFrontend, N_MELS};
use crate::model::{
    CACHE_DROP_EXTRA, CONV_CACHE_LEN, CONV_KERNEL, D_FF, D_MODEL, HEAD_DIM, JOINT_DIM, LEFT_CTX,
    LstmState, N_HEADS, N_LAYERS, NUM_PROMPTS, NemotronModel, PRE_ENCODE_CACHE_MELS,
    PositionalCache, SUB_FLAT_DIM, SUBSAMPLING_FACTOR,
};

const LAYER_NORM_EPS: f32 = 1e-5;
const ATTN_MASK_NEG: f32 = -1.0e9;

struct SessionGpuWorkspace {
    k_cache: MetalBuffer,    // [N_LAYERS, LEFT_CTX, D_MODEL]
    v_cache: MetalBuffer,    // [N_LAYERS, LEFT_CTX, D_MODEL]
    conv_cache: MetalBuffer, // [N_LAYERS, CONV_CACHE_LEN, D_MODEL]

    sub_in: MetalBuffer,        // [T, SUB_FLAT_DIM]
    attn_mask: MetalBuffer,     // [kv_len]
    prompt_onehot: MetalBuffer, // [T, NUM_PROMPTS]

    x_a: MetalBuffer,          // [T, D_MODEL]
    x_b: MetalBuffer,          // [T, D_MODEL]
    norm_tmp: MetalBuffer,     // [T, D_MODEL]
    ff_mid: MetalBuffer,       // [T, D_FF]
    ff_out: MetalBuffer,       // [T, D_MODEL]
    q_buf: MetalBuffer,        // [T, D_MODEL]
    qu_flat: MetalBuffer,      // [T, D_MODEL]
    qv_flat: MetalBuffer,      // [T, D_MODEL]
    qu_p: MetalBuffer,         // [N_HEADS, T, HEAD_DIM]
    qv_p: MetalBuffer,         // [N_HEADS, T, HEAD_DIM]
    k_full: MetalBuffer,       // [kv_len, D_MODEL]
    v_full: MetalBuffer,       // [kv_len, D_MODEL]
    k_p: MetalBuffer,          // [N_HEADS, kv_len, HEAD_DIM]
    v_p: MetalBuffer,          // [N_HEADS, kv_len, HEAD_DIM]
    v_pt: MetalBuffer,         // [N_HEADS, HEAD_DIM, kv_len]
    ac_buf: MetalBuffer,       // [N_HEADS, T, kv_len]
    bd_raw_buf: MetalBuffer,   // [N_HEADS, T, pos_rows]
    bd_clip_buf: MetalBuffer,  // [N_HEADS, T, kv_len]
    scores_buf: MetalBuffer,   // [N_HEADS, T, kv_len]
    scores_m: MetalBuffer,     // [N_HEADS, T, kv_len]
    attn_probs: MetalBuffer,   // [N_HEADS, T, kv_len]
    ctx_p: MetalBuffer,        // [N_HEADS, T, HEAD_DIM]
    ctx_flat: MetalBuffer,     // [T, D_MODEL]
    attn_out: MetalBuffer,     // [T, D_MODEL]

    pw1_out: MetalBuffer,  // [T, 2 * D_MODEL]
    glu_a: MetalBuffer,    // [T, D_MODEL]
    glu_b: MetalBuffer,    // [T, D_MODEL]
    glu_out: MetalBuffer,  // [T, D_MODEL]
    conv_in: MetalBuffer,  // [CONV_CACHE_LEN + T, D_MODEL]
    dw_out: MetalBuffer,   // [T, D_MODEL]

    prompt_cat: MetalBuffer,   // [T, D_MODEL + NUM_PROMPTS]
    pk_mid: MetalBuffer,       // [T, 2 * D_MODEL]
    pk_mid_b: MetalBuffer,     // [T, 2 * D_MODEL]
    enc_proj_raw: MetalBuffer, // [T, JOINT_DIM]
    enc_proj: MetalBuffer,     // [T, JOINT_DIM]

    pred_proj: MetalBuffer,    // [JOINT_DIM]
    joint_act: MetalBuffer,    // [T, JOINT_DIM]
    joint_logits: MetalBuffer, // [T, vocab_size]
    joint_b: MetalBuffer,      // [T, vocab_size]
    argmax_ids: MetalBuffer,   // [T] i32
}

/// Real Metal-accelerated cache-aware streaming ASR session for Nemotron 3.5 0.6B (`Q8_0` GGUF).
pub struct NemotronAsrSession {
    model: NemotronModel,
    config: NemotronConfig,
    pos_cache: PositionalCache,
    frontend: MelFrontend,
    resampler: Option<(u32, StreamingResampler)>,

    right_ctx: usize,
    chunk_frames: usize,
    first_chunk_mel: usize,
    steady_chunk_mel: usize,
    shift_mel: usize,

    mel_buf: Vec<f32>,
    mel_offset_frames: usize,
    first_chunk: bool,
    cache_filled_frames: usize,

    s0_scratch: Vec<f32>,
    s1_scratch: Vec<f32>,
    sub_out_4352: Vec<f32>,

    committed_lstm: LstmState,
    candidate_lstm: LstmState,
    prev_token: usize,

    emitted_tokens: Vec<usize>,
    transcript: String,
    session_id: String,
    utterance_counter: u64,
    utterance_id: String,
    revision: u64,
    started_ms: Option<u64>,

    ws: SessionGpuWorkspace,
}

impl NemotronAsrSession {
    pub fn new(model: NemotronModel, config: NemotronConfig) -> Result<Self> {
        let (_, r_u32) = config.chunk_preset.attention_context();
        let right_ctx = r_u32 as usize;
        let chunk_frames = 1 + right_ctx;
        let first_chunk_mel = 1 + SUBSAMPLING_FACTOR * right_ctx;
        let steady_chunk_mel = PRE_ENCODE_CACHE_MELS + SUBSAMPLING_FACTOR * chunk_frames;
        let shift_mel = SUBSAMPLING_FACTOR * chunk_frames;

        let pos_cache = model.precompute_pos_cache(chunk_frames)?;
        let kv_len = pos_cache.kv_len;
        let pos_rows = pos_cache.pos_rows;
        let vocab_size = model.inner.vocab_size;
        let b = model.backend();

        let prompt_slot = model.resolve_prompt_slot(&config.language);
        let mut onehot_host = vec![0.0f32; chunk_frames * NUM_PROMPTS];
        for t in 0..chunk_frames {
            onehot_host[t * NUM_PROMPTS + prompt_slot.min(NUM_PROMPTS - 1)] = 1.0;
        }

        let ws = SessionGpuWorkspace {
            k_cache: b.alloc_f32(N_LAYERS * LEFT_CTX * D_MODEL)?,
            v_cache: b.alloc_f32(N_LAYERS * LEFT_CTX * D_MODEL)?,
            conv_cache: b.alloc_f32(N_LAYERS * CONV_CACHE_LEN * D_MODEL)?,

            sub_in: b.alloc_f32(chunk_frames * SUB_FLAT_DIM)?,
            attn_mask: b.alloc_f32(kv_len)?,
            prompt_onehot: b.buffer_from_f32(&onehot_host)?,

            x_a: b.alloc_f32(chunk_frames * D_MODEL)?,
            x_b: b.alloc_f32(chunk_frames * D_MODEL)?,
            norm_tmp: b.alloc_f32(chunk_frames * D_MODEL)?,
            ff_mid: b.alloc_f32(chunk_frames * D_FF)?,
            ff_out: b.alloc_f32(chunk_frames * D_MODEL)?,
            q_buf: b.alloc_f32(chunk_frames * D_MODEL)?,
            qu_flat: b.alloc_f32(chunk_frames * D_MODEL)?,
            qv_flat: b.alloc_f32(chunk_frames * D_MODEL)?,
            qu_p: b.alloc_f32(N_HEADS * chunk_frames * HEAD_DIM)?,
            qv_p: b.alloc_f32(N_HEADS * chunk_frames * HEAD_DIM)?,
            k_full: b.alloc_f32(kv_len * D_MODEL)?,
            v_full: b.alloc_f32(kv_len * D_MODEL)?,
            k_p: b.alloc_f32(N_HEADS * kv_len * HEAD_DIM)?,
            v_p: b.alloc_f32(N_HEADS * kv_len * HEAD_DIM)?,
            v_pt: b.alloc_f32(N_HEADS * HEAD_DIM * kv_len)?,
            ac_buf: b.alloc_f32(N_HEADS * chunk_frames * kv_len)?,
            bd_raw_buf: b.alloc_f32(N_HEADS * chunk_frames * pos_rows)?,
            bd_clip_buf: b.alloc_f32(N_HEADS * chunk_frames * kv_len)?,
            scores_buf: b.alloc_f32(N_HEADS * chunk_frames * kv_len)?,
            scores_m: b.alloc_f32(N_HEADS * chunk_frames * kv_len)?,
            attn_probs: b.alloc_f32(N_HEADS * chunk_frames * kv_len)?,
            ctx_p: b.alloc_f32(N_HEADS * chunk_frames * HEAD_DIM)?,
            ctx_flat: b.alloc_f32(chunk_frames * D_MODEL)?,
            attn_out: b.alloc_f32(chunk_frames * D_MODEL)?,

            pw1_out: b.alloc_f32(chunk_frames * 2 * D_MODEL)?,
            glu_a: b.alloc_f32(chunk_frames * D_MODEL)?,
            glu_b: b.alloc_f32(chunk_frames * D_MODEL)?,
            glu_out: b.alloc_f32(chunk_frames * D_MODEL)?,
            conv_in: b.alloc_f32((CONV_CACHE_LEN + chunk_frames) * D_MODEL)?,
            dw_out: b.alloc_f32(chunk_frames * D_MODEL)?,

            prompt_cat: b.alloc_f32(chunk_frames * (D_MODEL + NUM_PROMPTS))?,
            pk_mid: b.alloc_f32(chunk_frames * 2 * D_MODEL)?,
            pk_mid_b: b.alloc_f32(chunk_frames * 2 * D_MODEL)?,
            enc_proj_raw: b.alloc_f32(chunk_frames * JOINT_DIM)?,
            enc_proj: b.alloc_f32(chunk_frames * JOINT_DIM)?,

            pred_proj: b.alloc_f32(JOINT_DIM)?,
            joint_act: b.alloc_f32(chunk_frames * JOINT_DIM)?,
            joint_logits: b.alloc_f32(chunk_frames * vocab_size)?,
            joint_b: b.alloc_f32(chunk_frames * vocab_size)?,
            argmax_ids: b.alloc_buffer(chunk_frames * 4)?,
        };

        let frontend = MelFrontend::new(model.inner.mel_fb.clone());
        let blank_id = model.inner.blank_id;

        let mut sess = Self {
            model,
            config,
            pos_cache,
            frontend,
            resampler: None,
            right_ctx,
            chunk_frames,
            first_chunk_mel,
            steady_chunk_mel,
            shift_mel,
            mel_buf: Vec::with_capacity(256 * N_MELS),
            mel_offset_frames: 0,
            first_chunk: true,
            cache_filled_frames: 0,
            s0_scratch: Vec::new(),
            s1_scratch: Vec::new(),
            sub_out_4352: Vec::new(),
            committed_lstm: LstmState::default(),
            candidate_lstm: LstmState::default(),
            prev_token: blank_id,
            emitted_tokens: Vec::new(),
            transcript: String::new(),
            session_id: "session_001".to_string(),
            utterance_counter: 1,
            utterance_id: "utt_001".to_string(),
            revision: 0,
            started_ms: None,
            ws,
        };
        sess.reset_cache();
        // Warm Metal compute pipeline states once at session creation so chunk 0 has ~25ms latency.
        sess.mel_buf.resize(sess.first_chunk_mel * N_MELS, 0.0);
        let _ = sess.process_one_chunk(sess.first_chunk_mel, 0);
        sess.reset_cache();
        Ok(sess)
    }

    pub fn preset(&self) -> AsrChunkPreset {
        self.config.chunk_preset
    }

    pub fn right_context_frames(&self) -> usize {
        self.right_ctx
    }

    pub fn current_transcript(&self) -> &str {
        &self.transcript
    }

    fn drain_ready_chunks(&mut self) -> Result<usize> {
        let mut new_tokens_total = 0usize;
        loop {
            let total_mel = self.mel_buf.len() / N_MELS;
            let avail_mel = total_mel.saturating_sub(self.mel_offset_frames);
            let need_mel = if self.first_chunk {
                self.first_chunk_mel
            } else {
                self.steady_chunk_mel
            };
            if avail_mel < need_mel {
                break;
            }

            let drop_leading = if self.first_chunk {
                0
            } else {
                CACHE_DROP_EXTRA
            };
            let new_toks = self.process_one_chunk(need_mel, drop_leading)?;
            new_tokens_total += new_toks;

            if self.first_chunk {
                self.first_chunk = false;
                if need_mel < PRE_ENCODE_CACHE_MELS {
                    let pad_frames = PRE_ENCODE_CACHE_MELS - need_mel;
                    let insert_idx = self.mel_offset_frames * N_MELS;
                    self.mel_buf.splice(
                        insert_idx..insert_idx,
                        std::iter::repeat_n(0.0f32, pad_frames * N_MELS),
                    );
                } else {
                    self.mel_offset_frames += need_mel - PRE_ENCODE_CACHE_MELS;
                }
            } else {
                self.mel_offset_frames += self.shift_mel;
            }

            if self.mel_offset_frames >= 64 {
                self.mel_buf.drain(..self.mel_offset_frames * N_MELS);
                self.mel_offset_frames = 0;
            }
        }
        Ok(new_tokens_total)
    }

    fn process_one_chunk(&mut self, need_mel: usize, drop_leading: usize) -> Result<usize> {
        let m = &*self.model.inner;
        let t_chunk = self.chunk_frames;
        let kv_len = self.pos_cache.kv_len;
        let pos_rows = self.pos_cache.pos_rows;

        // 1. Causal 8x Conv2D subsampling
        let mel_start = self.mel_offset_frames * N_MELS;
        let mel_slice = &self.mel_buf[mel_start..mel_start + need_mel * N_MELS];
        let sub_t = m.subsampling.run(
            mel_slice,
            need_mel,
            drop_leading,
            &mut self.s0_scratch,
            &mut self.s1_scratch,
            &mut self.sub_out_4352,
        );
        debug_assert_eq!(sub_t, t_chunk);
        self.ws.sub_in.write_f32(0, &self.sub_out_4352);

        // Prepare attention mask (`-1e9` for uninitialized left-context slots)
        let uninit_left = LEFT_CTX.saturating_sub(self.cache_filled_frames);
        let mask_dst = self.ws.attn_mask.as_f32_slice_mut();
        for (idx, v) in mask_dst.iter_mut().enumerate() {
            *v = if idx < uninit_left {
                ATTN_MASK_NEG
            } else {
                0.0
            };
        }

        // 2. Single-command-buffer 24-layer FastConformer + PromptFusion + joint.enc
        let attn_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let ws = &self.ws;
        let pos_cache = &self.pos_cache;

        m.backend.with_batch(|enc| {
            // `pre_encode.out`: `[T, 4352] -> [T, 1024]`
            enc.mul_mat_2d(
                m.gguf.slice_at(m.pre_encode_out_w.byte_offset),
                m.pre_encode_out_w.dtype,
                SUB_FLAT_DIM as i32,
                D_MODEL as i32,
                (&ws.sub_in).into(),
                t_chunk as i32,
                (&ws.x_b).into(),
            )?;
            enc.bin_f32(
                BinOp::Add,
                (&ws.x_b).into(),
                [D_MODEL as i32, t_chunk as i32, 1],
                m.gguf.slice_at(m.pre_encode_out_b.byte_offset),
                [D_MODEL as i32, 1, 1],
                (&ws.x_a).into(),
            )?;

            for (l, layer) in m.layers.iter().enumerate() {
                // --- FeedForward 1 (0.5x Macaron residual) ---
                enc.layer_norm_f32(
                    (&ws.x_a).into(),
                    Some(m.gguf.slice_at(layer.norm_ff1_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.norm_ff1_b.byte_offset)),
                    (&ws.norm_tmp).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.ff1_lin1_w.byte_offset),
                    layer.ff1_lin1_w.dtype,
                    D_MODEL as i32,
                    D_FF as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    (&ws.ff_mid).into(),
                )?;
                enc.unary_f32(
                    UnaryOp::Silu,
                    (&ws.ff_mid).into(),
                    (&ws.ff_mid).into(),
                    (t_chunk * D_FF) as i32,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.ff1_lin2_w.byte_offset),
                    layer.ff1_lin2_w.dtype,
                    D_FF as i32,
                    D_MODEL as i32,
                    (&ws.ff_mid).into(),
                    t_chunk as i32,
                    (&ws.ff_out).into(),
                )?;
                enc.scale_bias_f32(
                    (&ws.ff_out).into(),
                    (&ws.ff_out).into(),
                    (t_chunk * D_MODEL) as i32,
                    0.5,
                    0.0,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.x_a).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.ff_out).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.x_b).into(),
                )?;

                // --- RelPos Multi-Head Self-Attention (cached) ---
                enc.layer_norm_f32(
                    (&ws.x_b).into(),
                    Some(m.gguf.slice_at(layer.norm_att_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.norm_att_b.byte_offset)),
                    (&ws.norm_tmp).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;

                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.linear_q_w.byte_offset),
                    layer.linear_q_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    (&ws.q_buf).into(),
                )?;

                let kv_layer_bytes = l * LEFT_CTX * D_MODEL * 4;
                let k_cache_l = BufferSlice::new(&ws.k_cache, kv_layer_bytes);
                let v_cache_l = BufferSlice::new(&ws.v_cache, kv_layer_bytes);
                let left_elems = (LEFT_CTX * D_MODEL) as i32;
                let k_chunk_dst = BufferSlice::new(&ws.k_full, LEFT_CTX * D_MODEL * 4);
                let v_chunk_dst = BufferSlice::new(&ws.v_full, LEFT_CTX * D_MODEL * 4);

                enc.cast_contiguous(
                    k_cache_l,
                    GgmlDType::F32,
                    (&ws.k_full).into(),
                    GgmlDType::F32,
                    left_elems,
                )?;
                enc.cast_contiguous(
                    v_cache_l,
                    GgmlDType::F32,
                    (&ws.v_full).into(),
                    GgmlDType::F32,
                    left_elems,
                )?;

                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.linear_k_w.byte_offset),
                    layer.linear_k_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    k_chunk_dst,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.linear_v_w.byte_offset),
                    layer.linear_v_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    v_chunk_dst,
                )?;

                // Update KV cache to last `LEFT_CTX = 56` frames of `k_full` / `v_full`
                let k_next_src = BufferSlice::new(&ws.k_full, t_chunk * D_MODEL * 4);
                let v_next_src = BufferSlice::new(&ws.v_full, t_chunk * D_MODEL * 4);
                enc.cast_contiguous(
                    k_next_src,
                    GgmlDType::F32,
                    k_cache_l,
                    GgmlDType::F32,
                    left_elems,
                )?;
                enc.cast_contiguous(
                    v_next_src,
                    GgmlDType::F32,
                    v_cache_l,
                    GgmlDType::F32,
                    left_elems,
                )?;

                // `qu = q + pos_bias_u`, `qv = q + pos_bias_v`
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.q_buf).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    m.gguf.slice_at(layer.pos_bias_u.byte_offset),
                    [D_MODEL as i32, 1, 1],
                    (&ws.qu_flat).into(),
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.q_buf).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    m.gguf.slice_at(layer.pos_bias_v.byte_offset),
                    [D_MODEL as i32, 1, 1],
                    (&ws.qv_flat).into(),
                )?;

                // Permute `[d_k=128, h=8, t]` -> `[d_k=128, t, h=8]`
                let q_shape = [HEAD_DIM as i32, t_chunk as i32, N_HEADS as i32];
                let q_src_nb = [4u64, (D_MODEL * 4) as u64, (HEAD_DIM * 4) as u64];
                let q_dst_nb = [
                    4u64,
                    (HEAD_DIM * 4) as u64,
                    (t_chunk * HEAD_DIM * 4) as u64,
                ];
                enc.cpy_strided(
                    (&ws.qu_flat).into(),
                    GgmlDType::F32,
                    q_shape,
                    q_src_nb,
                    (&ws.qu_p).into(),
                    GgmlDType::F32,
                    q_shape,
                    q_dst_nb,
                )?;
                enc.cpy_strided(
                    (&ws.qv_flat).into(),
                    GgmlDType::F32,
                    q_shape,
                    q_src_nb,
                    (&ws.qv_p).into(),
                    GgmlDType::F32,
                    q_shape,
                    q_dst_nb,
                )?;

                let kv_shape = [HEAD_DIM as i32, kv_len as i32, N_HEADS as i32];
                let kv_src_nb = [4u64, (D_MODEL * 4) as u64, (HEAD_DIM * 4) as u64];
                let kv_dst_nb = [
                    4u64,
                    (HEAD_DIM * 4) as u64,
                    (kv_len * HEAD_DIM * 4) as u64,
                ];
                enc.cpy_strided(
                    (&ws.k_full).into(),
                    GgmlDType::F32,
                    kv_shape,
                    kv_src_nb,
                    (&ws.k_p).into(),
                    GgmlDType::F32,
                    kv_shape,
                    kv_dst_nb,
                )?;
                enc.cpy_strided(
                    (&ws.v_full).into(),
                    GgmlDType::F32,
                    kv_shape,
                    kv_src_nb,
                    (&ws.v_p).into(),
                    GgmlDType::F32,
                    kv_shape,
                    kv_dst_nb,
                )?;

                // `ac = k_p^T @ qu_p` -> `[kv_len, t_chunk, 8]`
                enc.mul_mat_4d(
                    (&ws.k_p).into(),
                    GgmlDType::F32,
                    [HEAD_DIM as i32, kv_len as i32, N_HEADS as i32, 1],
                    (&ws.qu_p).into(),
                    [t_chunk as i32, N_HEADS as i32, 1],
                    (&ws.ac_buf).into(),
                )?;

                // `bd_raw = p_p^T @ qv_p` -> `[pos_rows, t_chunk, 8]`
                enc.mul_mat_4d(
                    pos_cache.layer_slice(l),
                    GgmlDType::F32,
                    [HEAD_DIM as i32, pos_rows as i32, N_HEADS as i32, 1],
                    (&ws.qv_p).into(),
                    [t_chunk as i32, N_HEADS as i32, 1],
                    (&ws.bd_raw_buf).into(),
                )?;

                // Transformer-XL relative shift: `bd[j, i, h] = bd_raw[(T - 1) + j - i, i, h]`
                let score_shape = [kv_len as i32, t_chunk as i32, N_HEADS as i32];
                let score_contig_nb = [
                    4u64,
                    (kv_len * 4) as u64,
                    (t_chunk * kv_len * 4) as u64,
                ];
                enc.cpy_strided(
                    BufferSlice::new(&ws.bd_raw_buf, (t_chunk - 1) * 4),
                    GgmlDType::F32,
                    score_shape,
                    [
                        4u64,
                        ((pos_rows - 1) * 4) as u64,
                        (t_chunk * pos_rows * 4) as u64,
                    ],
                    (&ws.bd_clip_buf).into(),
                    GgmlDType::F32,
                    score_shape,
                    score_contig_nb,
                )?;

                enc.bin_f32(
                    BinOp::Add,
                    (&ws.ac_buf).into(),
                    score_shape,
                    (&ws.bd_clip_buf).into(),
                    score_shape,
                    (&ws.scores_buf).into(),
                )?;
                enc.scale_bias_f32(
                    (&ws.scores_buf).into(),
                    (&ws.scores_buf).into(),
                    (kv_len * t_chunk * N_HEADS) as i32,
                    attn_scale,
                    0.0,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.scores_buf).into(),
                    score_shape,
                    (&ws.attn_mask).into(),
                    [kv_len as i32, 1, 1],
                    (&ws.scores_m).into(),
                )?;
                enc.softmax_f32(
                    (&ws.scores_m).into(),
                    (&ws.attn_probs).into(),
                    score_shape,
                    1.0,
                )?;

                // Transpose `v_p` `[d_k=128, kv_len, 8]` -> `v_pt` `[kv_len, d_k=128, 8]`
                let v_pt_shape = [kv_len as i32, HEAD_DIM as i32, N_HEADS as i32];
                enc.cpy_strided(
                    (&ws.v_p).into(),
                    GgmlDType::F32,
                    v_pt_shape,
                    [
                        (HEAD_DIM * 4) as u64,
                        4u64,
                        (kv_len * HEAD_DIM * 4) as u64,
                    ],
                    (&ws.v_pt).into(),
                    GgmlDType::F32,
                    v_pt_shape,
                    [
                        4u64,
                        (kv_len * 4) as u64,
                        (HEAD_DIM * kv_len * 4) as u64,
                    ],
                )?;

                // `ctx_p = v_pt @ attn_probs` -> `[d_k=128, t_chunk, 8]`
                enc.mul_mat_4d(
                    (&ws.v_pt).into(),
                    GgmlDType::F32,
                    [kv_len as i32, HEAD_DIM as i32, N_HEADS as i32, 1],
                    (&ws.attn_probs).into(),
                    [t_chunk as i32, N_HEADS as i32, 1],
                    (&ws.ctx_p).into(),
                )?;

                // Merge heads `[d_k=128, t_chunk, 8]` -> `[d_k=128, 8, t_chunk]` (`[t_chunk, 1024]`)
                let merge_shape = [HEAD_DIM as i32, N_HEADS as i32, t_chunk as i32];
                enc.cpy_strided(
                    (&ws.ctx_p).into(),
                    GgmlDType::F32,
                    merge_shape,
                    [
                        4u64,
                        (t_chunk * HEAD_DIM * 4) as u64,
                        (HEAD_DIM * 4) as u64,
                    ],
                    (&ws.ctx_flat).into(),
                    GgmlDType::F32,
                    merge_shape,
                    [4u64, (HEAD_DIM * 4) as u64, (D_MODEL * 4) as u64],
                )?;

                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.linear_out_w.byte_offset),
                    layer.linear_out_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    (&ws.ctx_flat).into(),
                    t_chunk as i32,
                    (&ws.attn_out).into(),
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.x_b).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.attn_out).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.x_a).into(),
                )?;

                // --- Conformer Causal Convolution (cached) ---
                enc.layer_norm_f32(
                    (&ws.x_a).into(),
                    Some(m.gguf.slice_at(layer.norm_conv_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.norm_conv_b.byte_offset)),
                    (&ws.norm_tmp).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.pw_conv1_w.byte_offset),
                    layer.pw_conv1_w.dtype,
                    D_MODEL as i32,
                    (2 * D_MODEL) as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    (&ws.pw1_out).into(),
                )?;

                // GLU split: `part_a * sigmoid(part_b)`
                let glu_shape = [D_MODEL as i32, t_chunk as i32, 1];
                let glu_src_nb = [4u64, (2 * D_MODEL * 4) as u64, (t_chunk * 2 * D_MODEL * 4) as u64];
                let glu_dst_nb = [4u64, (D_MODEL * 4) as u64, (t_chunk * D_MODEL * 4) as u64];
                enc.cpy_strided(
                    (&ws.pw1_out).into(),
                    GgmlDType::F32,
                    glu_shape,
                    glu_src_nb,
                    (&ws.glu_a).into(),
                    GgmlDType::F32,
                    glu_shape,
                    glu_dst_nb,
                )?;
                enc.cpy_strided(
                    BufferSlice::new(&ws.pw1_out, D_MODEL * 4),
                    GgmlDType::F32,
                    glu_shape,
                    glu_src_nb,
                    (&ws.glu_b).into(),
                    GgmlDType::F32,
                    glu_shape,
                    glu_dst_nb,
                )?;
                enc.unary_f32(
                    UnaryOp::Sigmoid,
                    (&ws.glu_b).into(),
                    (&ws.glu_b).into(),
                    (t_chunk * D_MODEL) as i32,
                )?;
                enc.bin_f32(
                    BinOp::Mul,
                    (&ws.glu_a).into(),
                    glu_shape,
                    (&ws.glu_b).into(),
                    glu_shape,
                    (&ws.glu_out).into(),
                )?;

                let conv_layer_bytes = l * CONV_CACHE_LEN * D_MODEL * 4;
                let conv_cache_l = BufferSlice::new(&ws.conv_cache, conv_layer_bytes);
                let conv_cache_elems = (CONV_CACHE_LEN * D_MODEL) as i32;
                enc.cast_contiguous(
                    conv_cache_l,
                    GgmlDType::F32,
                    (&ws.conv_in).into(),
                    GgmlDType::F32,
                    conv_cache_elems,
                )?;
                enc.cast_contiguous(
                    (&ws.glu_out).into(),
                    GgmlDType::F32,
                    BufferSlice::new(&ws.conv_in, CONV_CACHE_LEN * D_MODEL * 4),
                    GgmlDType::F32,
                    (t_chunk * D_MODEL) as i32,
                )?;
                // Update `conv_cache[l]` to last `CONV_CACHE_LEN = 8` frames of `conv_in`
                enc.cast_contiguous(
                    BufferSlice::new(&ws.conv_in, t_chunk * D_MODEL * 4),
                    GgmlDType::F32,
                    conv_cache_l,
                    GgmlDType::F32,
                    conv_cache_elems,
                )?;

                enc.qcm_audio_depthwise_conv1d_f32(
                    (&ws.conv_in).into(),
                    BufferSlice::new(&m.dw_conv_weights_f32, layer.dw_conv_f32_byte_offset),
                    None,
                    (&ws.dw_out).into(),
                    1,
                    (CONV_CACHE_LEN + t_chunk) as i32,
                    D_MODEL as i32,
                    t_chunk as i32,
                    CONV_KERNEL as i32,
                    1,
                    0,
                    1,
                    0,
                )?;
                enc.layer_norm_f32(
                    (&ws.dw_out).into(),
                    Some(m.gguf.slice_at(layer.conv_bn_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.conv_bn_b.byte_offset)),
                    (&ws.norm_tmp).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;
                enc.unary_f32(
                    UnaryOp::Silu,
                    (&ws.norm_tmp).into(),
                    (&ws.norm_tmp).into(),
                    (t_chunk * D_MODEL) as i32,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.pw_conv2_w.byte_offset),
                    layer.pw_conv2_w.dtype,
                    D_MODEL as i32,
                    D_MODEL as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    (&ws.ff_out).into(),
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.x_a).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.ff_out).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.x_b).into(),
                )?;

                // --- FeedForward 2 (0.5x Macaron residual) + per-layer `norm_out` ---
                enc.layer_norm_f32(
                    (&ws.x_b).into(),
                    Some(m.gguf.slice_at(layer.norm_ff2_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.norm_ff2_b.byte_offset)),
                    (&ws.norm_tmp).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.ff2_lin1_w.byte_offset),
                    layer.ff2_lin1_w.dtype,
                    D_MODEL as i32,
                    D_FF as i32,
                    (&ws.norm_tmp).into(),
                    t_chunk as i32,
                    (&ws.ff_mid).into(),
                )?;
                enc.unary_f32(
                    UnaryOp::Silu,
                    (&ws.ff_mid).into(),
                    (&ws.ff_mid).into(),
                    (t_chunk * D_FF) as i32,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(layer.ff2_lin2_w.byte_offset),
                    layer.ff2_lin2_w.dtype,
                    D_FF as i32,
                    D_MODEL as i32,
                    (&ws.ff_mid).into(),
                    t_chunk as i32,
                    (&ws.ff_out).into(),
                )?;
                enc.scale_bias_f32(
                    (&ws.ff_out).into(),
                    (&ws.ff_out).into(),
                    (t_chunk * D_MODEL) as i32,
                    0.5,
                    0.0,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.x_b).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.ff_out).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    (&ws.norm_tmp).into(),
                )?;
                enc.layer_norm_f32(
                    (&ws.norm_tmp).into(),
                    Some(m.gguf.slice_at(layer.norm_out_w.byte_offset)),
                    Some(m.gguf.slice_at(layer.norm_out_b.byte_offset)),
                    (&ws.x_a).into(),
                    [D_MODEL as i32, t_chunk as i32, 1],
                    LAYER_NORM_EPS,
                )?;
            }

            // --- PromptFusionModule (`concat(enc, onehot) -> prompt_kernel.0 -> ReLU -> prompt_kernel.2`) ---
            let fused_dim = D_MODEL + NUM_PROMPTS;
            enc.cpy_strided(
                (&ws.x_a).into(),
                GgmlDType::F32,
                [D_MODEL as i32, t_chunk as i32, 1],
                [4u64, (D_MODEL * 4) as u64, (t_chunk * D_MODEL * 4) as u64],
                (&ws.prompt_cat).into(),
                GgmlDType::F32,
                [D_MODEL as i32, t_chunk as i32, 1],
                [4u64, (fused_dim * 4) as u64, (t_chunk * fused_dim * 4) as u64],
            )?;
            enc.cpy_strided(
                (&ws.prompt_onehot).into(),
                GgmlDType::F32,
                [NUM_PROMPTS as i32, t_chunk as i32, 1],
                [
                    4u64,
                    (NUM_PROMPTS * 4) as u64,
                    (t_chunk * NUM_PROMPTS * 4) as u64,
                ],
                BufferSlice::new(&ws.prompt_cat, D_MODEL * 4),
                GgmlDType::F32,
                [NUM_PROMPTS as i32, t_chunk as i32, 1],
                [4u64, (fused_dim * 4) as u64, (t_chunk * fused_dim * 4) as u64],
            )?;

            enc.mul_mat_2d(
                m.gguf.slice_at(m.prompt_k0_w.byte_offset),
                m.prompt_k0_w.dtype,
                fused_dim as i32,
                (2 * D_MODEL) as i32,
                (&ws.prompt_cat).into(),
                t_chunk as i32,
                (&ws.pk_mid).into(),
            )?;
            enc.bin_f32(
                BinOp::Add,
                (&ws.pk_mid).into(),
                [(2 * D_MODEL) as i32, t_chunk as i32, 1],
                m.gguf.slice_at(m.prompt_k0_b.byte_offset),
                [(2 * D_MODEL) as i32, 1, 1],
                (&ws.pk_mid_b).into(),
            )?;
            enc.unary_f32(
                UnaryOp::Relu,
                (&ws.pk_mid_b).into(),
                (&ws.pk_mid_b).into(),
                (t_chunk * 2 * D_MODEL) as i32,
            )?;
            enc.mul_mat_2d(
                m.gguf.slice_at(m.prompt_k2_w.byte_offset),
                m.prompt_k2_w.dtype,
                (2 * D_MODEL) as i32,
                D_MODEL as i32,
                (&ws.pk_mid_b).into(),
                t_chunk as i32,
                (&ws.x_b).into(),
            )?;
            enc.bin_f32(
                BinOp::Add,
                (&ws.x_b).into(),
                [D_MODEL as i32, t_chunk as i32, 1],
                m.gguf.slice_at(m.prompt_k2_b.byte_offset),
                [D_MODEL as i32, 1, 1],
                (&ws.x_a).into(),
            )?;

            // --- `joint.enc` (`[T, 1024] -> [T, 640]`) ---
            enc.mul_mat_2d(
                m.gguf.slice_at(m.joint_enc_w.byte_offset),
                m.joint_enc_w.dtype,
                D_MODEL as i32,
                JOINT_DIM as i32,
                (&ws.x_a).into(),
                t_chunk as i32,
                (&ws.enc_proj_raw).into(),
            )?;
            enc.bin_f32(
                BinOp::Add,
                (&ws.enc_proj_raw).into(),
                [JOINT_DIM as i32, t_chunk as i32, 1],
                m.gguf.slice_at(m.joint_enc_b.byte_offset),
                [JOINT_DIM as i32, 1, 1],
                (&ws.enc_proj).into(),
            )
        })?;

        self.cache_filled_frames = (self.cache_filled_frames + t_chunk).min(LEFT_CTX);

        // 3. Speculative RNN-T greedy decode across `t in 0..t_chunk`
        let blank_id = m.blank_id;
        let max_sym = m.max_symbols_per_step;
        let vocab_size = m.vocab_size;

        let mut t = 0usize;
        let mut symbols_at_frame = 0usize;
        let mut new_tokens = 0usize;

        while t < t_chunk {
            let remaining = t_chunk - t;
            let enc_rem = BufferSlice::new(&self.ws.enc_proj, t * JOINT_DIM * 4);
            let ws = &self.ws;

            m.backend.with_batch(|enc| {
                enc.bin_f32(
                    BinOp::Add,
                    enc_rem,
                    [JOINT_DIM as i32, remaining as i32, 1],
                    (&ws.pred_proj).into(),
                    [JOINT_DIM as i32, 1, 1],
                    (&ws.joint_act).into(),
                )?;
                enc.unary_f32(
                    UnaryOp::Relu,
                    (&ws.joint_act).into(),
                    (&ws.joint_act).into(),
                    (remaining * JOINT_DIM) as i32,
                )?;
                enc.mul_mat_2d(
                    m.gguf.slice_at(m.joint_out_w.byte_offset),
                    m.joint_out_w.dtype,
                    JOINT_DIM as i32,
                    vocab_size as i32,
                    (&ws.joint_act).into(),
                    remaining as i32,
                    (&ws.joint_logits).into(),
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    (&ws.joint_logits).into(),
                    [vocab_size as i32, remaining as i32, 1],
                    m.gguf.slice_at(m.joint_out_b.byte_offset),
                    [vocab_size as i32, 1, 1],
                    (&ws.joint_b).into(),
                )?;
                enc.qcm_argmax_f32(
                    (&ws.joint_b).into(),
                    (&ws.argmax_ids).into(),
                    remaining as i32,
                    vocab_size as i32,
                )
            })?;

            let ids = &self.ws.argmax_ids.as_i32_slice()[..remaining];
            let Some(first_emit) = ids.iter().position(|&id| (id as usize) != blank_id) else {
                break;
            };

            if first_emit > 0 {
                symbols_at_frame = 0;
            }
            t += first_emit;
            let token = ids[first_emit] as usize;

            self.emitted_tokens.push(token);
            new_tokens += 1;

            // Commit candidate LSTM state and advance predictor for the newly emitted token
            self.committed_lstm = self.candidate_lstm.clone();
            self.prev_token = token;
            let (cand_lstm, cand_proj) = m
                .predictor
                .step_and_project(self.prev_token, &self.committed_lstm);
            self.candidate_lstm = cand_lstm;
            self.ws.pred_proj.write_f32(0, &cand_proj);

            symbols_at_frame += 1;
            if symbols_at_frame >= max_sym {
                t += 1;
                symbols_at_frame = 0;
            }
        }

        if new_tokens > 0 {
            self.transcript = detokenize_spm(&m.vocab, &self.emitted_tokens);
        }

        Ok(new_tokens)
    }
}

impl AsrSession for NemotronAsrSession {
    fn accept_audio(&mut self, obs: &AudioObservation) -> Result<Vec<SpeechHypothesis>, String> {
        if obs.pcm_f32.is_empty() {
            return Ok(Vec::new());
        }
        self.session_id.clone_from(&obs.session_id);
        let start_ms = *self.started_ms.get_or_insert(obs.timestamp_ms);

        if obs.sample_rate_hz == ASR_SAMPLE_RATE_HZ {
            self.frontend.push_samples(&obs.pcm_f32, &mut self.mel_buf);
        } else {
            let need_new = self
                .resampler
                .as_ref()
                .is_none_or(|(sr, _)| *sr != obs.sample_rate_hz);
            if need_new {
                self.resampler = Some((
                    obs.sample_rate_hz,
                    StreamingResampler::new(obs.sample_rate_hz, ASR_SAMPLE_RATE_HZ),
                ));
            }
            let (_, rs) = self.resampler.as_mut().unwrap();
            let pcm_16k = rs.process(&obs.pcm_f32);
            self.frontend.push_samples(&pcm_16k, &mut self.mel_buf);
        }

        let prev_text = self.transcript.clone();
        self.drain_ready_chunks().map_err(|e| format!("{e:#}"))?;

        if self.transcript.is_empty() || self.transcript == prev_text {
            return Ok(Vec::new());
        }

        self.revision += 1;
        Ok(vec![SpeechHypothesis {
            session_id: self.session_id.clone(),
            utterance_id: self.utterance_id.clone(),
            speaker_id: None,
            revision: self.revision,
            start_ms,
            end_ms: obs.timestamp_ms + self.config.chunk_preset.duration_ms(),
            text: self.transcript.clone(),
            stability: HypothesisStability::Partial,
            overlap: false,
        }])
    }

    fn flush_utterance(&mut self, timestamp_ms: u64) -> Result<Option<SpeechHypothesis>, String> {
        self.drain_ready_chunks().map_err(|e| format!("{e:#}"))?;

        if self.started_ms.is_some() || self.frontend.frames_emitted() > 0 {
            // Feed true time-domain silence (`0.0f32` -> `-16.64` log-mel, NOT `0.0` log-mel noise!)
            // through `MelFrontend` to flush buffered STFT samples, 8x Conv2D subsampling overlap,
            // Conformer right-context lookahead, and RNN-T trailing word emission delay.
            let flush_pcm_samples = (self.steady_chunk_mel + 3 * self.shift_mel + 4) * HOP_LENGTH;
            let silence_pcm = vec![0.0f32; flush_pcm_samples];
            self.frontend.push_samples(&silence_pcm, &mut self.mel_buf);
            self.drain_ready_chunks().map_err(|e| format!("{e:#}"))?;
        }

        if self.transcript.trim().is_empty() {
            return Ok(None);
        }

        self.revision += 1;
        Ok(Some(SpeechHypothesis {
            session_id: self.session_id.clone(),
            utterance_id: self.utterance_id.clone(),
            speaker_id: None,
            revision: self.revision,
            start_ms: self.started_ms.unwrap_or(0),
            end_ms: timestamp_ms,
            text: self.transcript.clone(),
            stability: HypothesisStability::Final,
            overlap: false,
        }))
    }

    fn reset_cache(&mut self) {
        self.frontend.reset();
        self.resampler = None;
        self.mel_buf.clear();
        self.mel_offset_frames = 0;
        self.first_chunk = true;
        self.cache_filled_frames = 0;

        self.ws.k_cache.as_f32_slice_mut().fill(0.0);
        self.ws.v_cache.as_f32_slice_mut().fill(0.0);
        self.ws.conv_cache.as_f32_slice_mut().fill(0.0);

        self.committed_lstm = LstmState::default();
        self.prev_token = self.model.inner.blank_id;
        let (cand_lstm, cand_proj) = self
            .model
            .inner
            .predictor
            .step_and_project(self.prev_token, &self.committed_lstm);
        self.candidate_lstm = cand_lstm;
        self.ws.pred_proj.write_f32(0, &cand_proj);

        self.emitted_tokens.clear();
        self.transcript.clear();
        self.started_ms = None;
        self.utterance_counter += 1;
        self.utterance_id = format!("utt_{:03}", self.utterance_counter);
    }
}

/// Detokenizes SentencePiece pieces (`▁` -> `' '`), stripping `<...>` special / language tags.
pub fn detokenize_spm(vocab: &[String], token_ids: &[usize]) -> String {
    let mut raw = String::new();
    for &id in token_ids {
        let Some(piece) = vocab.get(id) else {
            continue;
        };
        if piece.starts_with('<') && piece.ends_with('>') {
            continue;
        }
        for ch in piece.chars() {
            if ch == '\u{2581}' {
                raw.push(' ');
            } else {
                raw.push(ch);
            }
        }
    }
    let collapsed: Vec<&str> = raw.split_whitespace().collect();
    collapsed.join(" ")
}
