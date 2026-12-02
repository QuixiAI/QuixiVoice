#[cfg(target_os = "macos")]
use std::f32::consts::TAU;
#[cfg(target_os = "macos")]
use std::path::Path;
#[cfg(target_os = "macos")]
use std::sync::Arc;

#[cfg(target_os = "macos")]
use anyhow::{Result, bail};
#[cfg(target_os = "macos")]
use half::f16;
#[cfg(target_os = "macos")]
use qv_core::{TtsSynthesizer, VoiceSessionConfig, apply_pronunciations};
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::{BufferSlice, MetalBackend, MetalBuffer, MetalEncoder, RopeParams};
#[cfg(target_os = "macos")]
use qv_kernels::{BinOp, GgmlDType, GluOp, UnaryOp};

#[cfg(target_os = "macos")]
use crate::campplus::CAMPPLUS_EMBED_DIM;
#[cfg(target_os = "macos")]
use crate::istft::{IstftScratch, StreamingIstft};
#[cfg(target_os = "macos")]
use crate::model::{
    DIT_HEAD_DIM, DIT_HEADS, DIT_HIDDEN, DIT_MLP_DIM, DIT_RMS_EPS, DIT_ROPE_BASE, DiTBlockWeights,
    FlowCfmSchedule, LATENT_DIM, Ming3TtsModel, QWEN_HEAD_DIM, QWEN_HEADS_KV, QWEN_HEADS_Q,
    QWEN_HIDDEN, QWEN_INTERMEDIATE, QWEN_KV_DIM, QWEN_LAYERS, QWEN_MAX_CACHE_LEN, QWEN_RMS_EPS,
    QWEN_ROPE_THETA, Qwen2LayerWeights, VAE_HEAD_OUT_DIM, VAE_SLIDING_WINDOW, VAE_UPSAMPLE_FACTOR,
};
#[cfg(target_os = "macos")]
use crate::{MING_TTS_SAMPLE_RATE_HZ, MingTtsConfig};

#[cfg(target_os = "macos")]
const MAX_PATCHES_PER_CLAUSE: usize = 256; // 256 * 80 ms = 20.48 s per clause
#[cfg(target_os = "macos")]
const MAX_VAE_FRAMES: usize = MAX_PATCHES_PER_CLAUSE * VAE_UPSAMPLE_FACTOR; // 1024

#[cfg(target_os = "macos")]
struct XoshiroRng {
    s: [u64; 4],
}

#[cfg(target_os = "macos")]
impl XoshiroRng {
    fn new(seed: u64) -> Self {
        // SplitMix64 initialization
        let mut z = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = x ^ (x >> 31);
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_uniform_open01(&mut self) -> f32 {
        // Uniform in `(0, 1]` using upper 24 bits
        let u = ((self.next_u64() >> 40) as u32).saturating_add(1);
        (u as f32) * (1.0 / 16_777_217.0)
    }

    fn fill_randn(&mut self, dst: &mut [f32]) {
        let mut i = 0usize;
        while i + 1 < dst.len() {
            let u1 = self.next_uniform_open01();
            let u2 = self.next_uniform_open01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = TAU * u2;
            let (s, c) = theta.sin_cos();
            dst[i] = r * c;
            dst[i + 1] = r * s;
            i += 2;
        }
        if i < dst.len() {
            let u1 = self.next_uniform_open01();
            let u2 = self.next_uniform_open01();
            dst[i] = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        }
    }
}

#[cfg(target_os = "macos")]
struct QwenArScratch {
    k_cache_f16: Vec<MetalBuffer>, // 24 * [512, 128]
    v_cache_f16: Vec<MetalBuffer>, // 24 * [512, 128]
    prefix_k_f16: Vec<MetalBuffer>, // 24 * [prefix_cap, 128]
    prefix_v_f16: Vec<MetalBuffer>, // 24 * [prefix_cap, 128]
    prefix_len: usize,
    tok_ids_i32: MetalBuffer,      // [512]
    pos_i32: MetalBuffer,          // [512]
    mask_f16: MetalBuffer,         // [512 * 512]
    x_f32: MetalBuffer,            // [512 * 896]
    norm_x_f32: MetalBuffer,       // [512 * 896]
    q_f32: MetalBuffer,            // [512 * 896]
    k_f32: MetalBuffer,            // [512 * 128]
    v_f32: MetalBuffer,            // [512 * 128]
    attn_out_f32: MetalBuffer,     // [512 * 896]
    proj_f32: MetalBuffer,         // [512 * 896]
    gate_f32: MetalBuffer,         // [512 * 4864]
    up_f32: MetalBuffer,           // [512 * 4864]
    ffn_mid_f32: MetalBuffer,      // [512 * 4864]
    z_diff_f32: MetalBuffer,       // [896]
    next_embed_f32: MetalBuffer,   // [896]
}

#[cfg(target_os = "macos")]
impl QwenArScratch {
    fn new(backend: &MetalBackend) -> Result<Self> {
        let mut k_cache_f16 = Vec::with_capacity(QWEN_LAYERS);
        let mut v_cache_f16 = Vec::with_capacity(QWEN_LAYERS);
        let mut prefix_k_f16 = Vec::with_capacity(QWEN_LAYERS);
        let mut prefix_v_f16 = Vec::with_capacity(QWEN_LAYERS);

        for _ in 0..QWEN_LAYERS {
            let mut kc = backend.alloc_f16(QWEN_MAX_CACHE_LEN * QWEN_KV_DIM)?;
            let mut vc = backend.alloc_f16(QWEN_MAX_CACHE_LEN * QWEN_KV_DIM)?;
            kc.as_bytes_mut().fill(0);
            vc.as_bytes_mut().fill(0);
            k_cache_f16.push(kc);
            v_cache_f16.push(vc);

            let mut pk = backend.alloc_f16(128 * QWEN_KV_DIM)?;
            let mut pv = backend.alloc_f16(128 * QWEN_KV_DIM)?;
            pk.as_bytes_mut().fill(0);
            pv.as_bytes_mut().fill(0);
            prefix_k_f16.push(pk);
            prefix_v_f16.push(pv);
        }

        Ok(Self {
            k_cache_f16,
            v_cache_f16,
            prefix_k_f16,
            prefix_v_f16,
            prefix_len: 0,
            tok_ids_i32: backend.alloc_buffer(QWEN_MAX_CACHE_LEN * 4)?,
            pos_i32: backend.alloc_buffer(QWEN_MAX_CACHE_LEN * 4)?,
            mask_f16: backend.alloc_f16(QWEN_MAX_CACHE_LEN * QWEN_MAX_CACHE_LEN)?,
            x_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_HIDDEN)?,
            norm_x_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_HIDDEN)?,
            q_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_HIDDEN)?,
            k_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_KV_DIM)?,
            v_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_KV_DIM)?,
            attn_out_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_HIDDEN)?,
            proj_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_HIDDEN)?,
            gate_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_INTERMEDIATE)?,
            up_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_INTERMEDIATE)?,
            ffn_mid_f32: backend.alloc_f32(QWEN_MAX_CACHE_LEN * QWEN_INTERMEDIATE)?,
            z_diff_f32: backend.alloc_f32(QWEN_HIDDEN)?,
            next_embed_f32: backend.alloc_f32(QWEN_HIDDEN)?,
        })
    }
}

#[cfg(target_os = "macos")]
struct DitScratch {
    c_cond_f32: MetalBuffer,      // [1024]
    hist_latent_f32: MetalBuffer, // [64]
    hist_emb_f32: MetalBuffer,    // [1024]
    y_latent_f32: MetalBuffer,    // [64]
    x_now_emb_f32: MetalBuffer,   // [1024]
    seq_x_f32: MetalBuffer,       // [6 * 1024]
    norm_x_f32: MetalBuffer,      // [6 * 1024]
    q_f32: MetalBuffer,           // [6 * 1024]
    k_f32: MetalBuffer,           // [6 * 1024]
    v_f32: MetalBuffer,           // [6 * 1024]
    kv_k_f16: MetalBuffer,        // [32 * 1024]
    kv_v_f16: MetalBuffer,        // [32 * 1024]
    attn_out_f32: MetalBuffer,    // [6 * 1024]
    proj_f32: MetalBuffer,        // [6 * 1024]
    mlp_mid_f32: MetalBuffer,     // [6 * 4096]
    final_out_f32: MetalBuffer,   // [6 * 64]
    vel_tmp_f32: MetalBuffer,     // [64]
    vel_f32: MetalBuffer,         // [64]
}

#[cfg(target_os = "macos")]
impl DitScratch {
    fn new(backend: &MetalBackend) -> Result<Self> {
        let mut kv_k_f16 = backend.alloc_f16(32 * DIT_HIDDEN)?;
        let mut kv_v_f16 = backend.alloc_f16(32 * DIT_HIDDEN)?;
        kv_k_f16.as_bytes_mut().fill(0);
        kv_v_f16.as_bytes_mut().fill(0);

        Ok(Self {
            c_cond_f32: backend.alloc_f32(DIT_HIDDEN)?,
            hist_latent_f32: backend.alloc_f32(LATENT_DIM)?,
            hist_emb_f32: backend.alloc_f32(DIT_HIDDEN)?,
            y_latent_f32: backend.alloc_f32(LATENT_DIM)?,
            x_now_emb_f32: backend.alloc_f32(DIT_HIDDEN)?,
            seq_x_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            norm_x_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            q_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            k_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            v_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            kv_k_f16,
            kv_v_f16,
            attn_out_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            proj_f32: backend.alloc_f32(6 * DIT_HIDDEN)?,
            mlp_mid_f32: backend.alloc_f32(6 * DIT_MLP_DIM)?,
            final_out_f32: backend.alloc_f32(6 * LATENT_DIM)?,
            vel_tmp_f32: backend.alloc_f32(LATENT_DIM)?,
            vel_f32: backend.alloc_f32(LATENT_DIM)?,
        })
    }
}

#[cfg(target_os = "macos")]
struct VaeDecodeScratch {
    latents_f32: MetalBuffer,       // [MAX_PATCHES_PER_CLAUSE * 64]
    fc1_out_f32: MetalBuffer,       // [MAX_PATCHES_PER_CLAUSE * 896]
    pos_i32: MetalBuffer,           // [MAX_VAE_FRAMES]
    mask_f16: MetalBuffer,          // [MAX_VAE_FRAMES * MAX_VAE_FRAMES]
    x_f32: MetalBuffer,             // [MAX_VAE_FRAMES * 896]
    norm_x_f32: MetalBuffer,        // [MAX_VAE_FRAMES * 896]
    q_f32: MetalBuffer,             // [MAX_VAE_FRAMES * 896]
    k_f32: MetalBuffer,             // [MAX_VAE_FRAMES * 128]
    v_f32: MetalBuffer,             // [MAX_VAE_FRAMES * 128]
    k_cache_f16: Vec<MetalBuffer>,  // 24 * [MAX_VAE_FRAMES * 128]
    v_cache_f16: Vec<MetalBuffer>,  // 24 * [MAX_VAE_FRAMES * 128]
    attn_out_f32: MetalBuffer,      // [MAX_VAE_FRAMES * 896]
    proj_f32: MetalBuffer,          // [MAX_VAE_FRAMES * 896]
    gate_f32: MetalBuffer,          // [MAX_VAE_FRAMES * 4864]
    up_f32: MetalBuffer,            // [MAX_VAE_FRAMES * 4864]
    ffn_mid_f32: MetalBuffer,       // [MAX_VAE_FRAMES * 4864]
    head_out_f32: MetalBuffer,      // [MAX_VAE_FRAMES * 3530]
    istft: IstftScratch,
    streaming_istft: StreamingIstft,
    vae_fc1_done: usize,
    vae_frames_done: usize,
}

#[cfg(target_os = "macos")]
impl VaeDecodeScratch {
    fn new(backend: &MetalBackend) -> Result<Self> {
        let mut k_cache_f16 = Vec::with_capacity(QWEN_LAYERS);
        let mut v_cache_f16 = Vec::with_capacity(QWEN_LAYERS);
        for _ in 0..QWEN_LAYERS {
            let mut kc = backend.alloc_f16(MAX_VAE_FRAMES * QWEN_KV_DIM)?;
            let mut vc = backend.alloc_f16(MAX_VAE_FRAMES * QWEN_KV_DIM)?;
            kc.as_bytes_mut().fill(0);
            vc.as_bytes_mut().fill(0);
            k_cache_f16.push(kc);
            v_cache_f16.push(vc);
        }

        let pos: Vec<i32> = (0..MAX_VAE_FRAMES as i32).collect();
        let pos_i32 = backend.buffer_from_i32(&pos)?;

        Ok(Self {
            latents_f32: backend.alloc_f32(MAX_PATCHES_PER_CLAUSE * LATENT_DIM)?,
            fc1_out_f32: backend.alloc_f32(MAX_PATCHES_PER_CLAUSE * QWEN_HIDDEN)?,
            pos_i32,
            mask_f16: backend.alloc_f16(MAX_VAE_FRAMES * MAX_VAE_FRAMES)?,
            x_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_HIDDEN)?,
            norm_x_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_HIDDEN)?,
            q_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_HIDDEN)?,
            k_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_KV_DIM)?,
            v_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_KV_DIM)?,
            k_cache_f16,
            v_cache_f16,
            attn_out_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_HIDDEN)?,
            proj_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_HIDDEN)?,
            gate_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_INTERMEDIATE)?,
            up_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_INTERMEDIATE)?,
            ffn_mid_f32: backend.alloc_f32(MAX_VAE_FRAMES * QWEN_INTERMEDIATE)?,
            head_out_f32: backend.alloc_f32(MAX_VAE_FRAMES * VAE_HEAD_OUT_DIM)?,
            istft: IstftScratch::new(backend, MAX_VAE_FRAMES)?,
            streaming_istft: StreamingIstft::new(MAX_VAE_FRAMES),
            vae_fc1_done: 0,
            vae_frames_done: 0,
        })
    }

    fn reset_streaming(&mut self) {
        self.streaming_istft.reset();
        self.vae_fc1_done = 0;
        self.vae_frames_done = 0;
    }
}

/// Real-time Metal synthesizer for `Ming-3.0-TTS-0.5B-GGUF` (`44.1 kHz` mono `f32`).
#[cfg(target_os = "macos")]
pub struct Ming3TtsSynthesizer {
    model: Arc<Ming3TtsModel>,
    config: MingTtsConfig,
    custom_schedule: Option<FlowCfmSchedule>,
    ar: QwenArScratch,
    dit: DitScratch,
    vae: VaeDecodeScratch,
    rng: XoshiroRng,
    cloned_speaker_emb_192: Option<[f32; CAMPPLUS_EMBED_DIM]>,
    cloned_speaker_proj_896: Option<Vec<f32>>,
}

#[cfg(target_os = "macos")]
impl Ming3TtsSynthesizer {
    pub fn load(path: impl AsRef<Path>, config: MingTtsConfig) -> Result<Self> {
        let model = Arc::new(Ming3TtsModel::load(path)?);
        Self::new(model, config)
    }

    pub fn new(model: Arc<Ming3TtsModel>, config: MingTtsConfig) -> Result<Self> {
        let backend = &model.backend;
        let custom_schedule = if config.flow_steps != 10 {
            Some(model.build_custom_cfm_schedule(config.flow_steps)?)
        } else {
            None
        };
        let ar = QwenArScratch::new(backend)?;
        let dit = DitScratch::new(backend)?;
        let vae = VaeDecodeScratch::new(backend)?;
        let seed = config.seed;

        let (cloned_speaker_emb_192, cloned_speaker_proj_896) =
            if let Some(ref_wav) = config.voice_ref_wav.as_deref() {
                let (emb, proj) = model.speaker_encoder.encode_wav_file(ref_wav)?;
                (Some(emb), Some(proj))
            } else {
                (None, None)
            };

        let mut synth = Self {
            model,
            config,
            custom_schedule,
            ar,
            dit,
            vae,
            rng: XoshiroRng::new(seed),
            cloned_speaker_emb_192,
            cloned_speaker_proj_896,
        };
        synth.warm_prefix_and_psos()?;
        synth.rng = XoshiroRng::new(seed);
        Ok(synth)
    }

    pub fn model(&self) -> &Arc<Ming3TtsModel> {
        &self.model
    }

    pub fn reset_seed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = XoshiroRng::new(seed);
    }

    /// Loads a reference WAV file, extracts the 192-dim `CAM++` speaker embedding + `[896]` `spk_head`
    /// vector, and re-warms the Qwen2 KV prefix with `<|vision_pad|>` timbre conditioning.
    pub fn set_voice_ref_wav(&mut self, wav_path: impl AsRef<Path>) -> Result<()> {
        let path = wav_path.as_ref();
        let (emb, proj) = self.model.speaker_encoder.encode_wav_file(path)?;
        self.config.voice_ref_wav = Some(path.to_path_buf());
        self.cloned_speaker_emb_192 = Some(emb);
        self.cloned_speaker_proj_896 = Some(proj);
        self.warm_prefix_only()
    }

    /// Extracts the 192-dim `CAM++` speaker embedding directly from 16 kHz mono float PCM (`[-1, 1]`)
    /// and re-warms the Qwen2 KV prefix with `<|vision_pad|>` timbre conditioning.
    pub fn set_voice_ref_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<()> {
        let (emb, proj) = self.model.speaker_encoder.encode_waveform_16k(pcm_16k)?;
        self.cloned_speaker_emb_192 = Some(emb);
        self.cloned_speaker_proj_896 = Some(proj);
        self.warm_prefix_only()
    }

    /// Clears zero-shot reference cloning and restores built-in IP / style prompt conditioning.
    pub fn clear_voice_ref(&mut self) -> Result<()> {
        self.config.voice_ref_wav = None;
        self.cloned_speaker_emb_192 = None;
        self.cloned_speaker_proj_896 = None;
        self.warm_prefix_only()
    }

    /// Live-updates voice preset (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`), style instruction,
    /// pronunciation rules, and optional zero-shot reference WAV timbre embedding.
    pub fn apply_voice_session_config(&mut self, cfg: &VoiceSessionConfig) -> Result<()> {
        self.config.voice_id.clone_from(&cfg.voice_id);
        self.config.style_instruction.clone_from(&cfg.style_instruction);
        self.config.pronunciations.clone_from(&cfg.pronunciations);

        let cur_ref = self
            .config
            .voice_ref_wav
            .as_deref()
            .and_then(|p| p.to_str());
        let next_ref = cfg.voice_ref_wav.as_deref().filter(|s| !s.trim().is_empty());
        if cur_ref != next_ref {
            match next_ref {
                Some(wav) => self.set_voice_ref_wav(Path::new(wav))?,
                None => self.clear_voice_ref()?,
            }
        }
        Ok(())
    }

    pub fn cloned_speaker_embedding(&self) -> Option<&[f32; CAMPPLUS_EMBED_DIM]> {
        self.cloned_speaker_emb_192.as_ref()
    }

    fn effective_voice_id(&self) -> Option<&str> {
        if self.cloned_speaker_proj_896.is_some() {
            None
        } else {
            self.config.voice_id.as_deref()
        }
    }

    fn warm_prefix_only(&mut self) -> Result<()> {
        let has_speaker = self.cloned_speaker_proj_896.is_some();
        let (prefix_ids, spk_slot) = self
            .model
            .tokenizer
            .build_constant_prefix_with_speaker(Some(self.config.language.as_str()), has_speaker)?;
        let plen = prefix_ids.len();
        if plen == 0 || plen >= 128 {
            bail!("unexpected Ming TTS constant prefix token length: {plen}");
        }

        self.ar.tok_ids_i32.write_i32(0, &prefix_ids);
        self.prepare_qwen_causal_mask_and_pos(0, plen);

        let model = Arc::clone(&self.model);
        model.backend.with_batch(|enc| {
            enc.get_rows(
                model.slice(model.embed_tokens),
                model.embed_tokens.dtype,
                QWEN_HIDDEN as i32,
                model.embed_tokens.n_out,
                BufferSlice::from(&self.ar.tok_ids_i32),
                plen as i32,
                BufferSlice::from(&self.ar.x_f32),
            )
        })?;

        if let (Some(slot), Some(proj896)) = (spk_slot, self.cloned_speaker_proj_896.as_deref()) {
            self.ar.x_f32.write_f32(slot * QWEN_HIDDEN, proj896);
        }

        model.backend.with_batch(|enc| {
            Self::encode_qwen_layers(&model, &self.ar, enc, 0, plen)
        })?;

        let copy_bytes = plen * QWEN_KV_DIM * 2;
        for l in 0..QWEN_LAYERS {
            let src_k = &self.ar.k_cache_f16[l].as_bytes()[..copy_bytes];
            self.ar.prefix_k_f16[l].as_bytes_mut()[..copy_bytes].copy_from_slice(src_k);
            let src_v = &self.ar.v_cache_f16[l].as_bytes()[..copy_bytes];
            self.ar.prefix_v_f16[l].as_bytes_mut()[..copy_bytes].copy_from_slice(src_v);
        }
        self.ar.prefix_len = plen;
        Ok(())
    }

    fn warm_prefix_and_psos(&mut self) -> Result<()> {
        self.warm_prefix_only()?;
        // Warm FlowLoss + Aggregator + AudioVAE Metal PSOs with a 1-patch dry run
        let _ = self.synthesize_single_fragment_inner("Hi.", Some(1))?;
        Ok(())
    }

    fn restore_prefix_kv(&mut self) {
        let plen = self.ar.prefix_len;
        let copy_bytes = plen * QWEN_KV_DIM * 2;
        for l in 0..QWEN_LAYERS {
            let pk = &self.ar.prefix_k_f16[l].as_bytes()[..copy_bytes];
            self.ar.k_cache_f16[l].as_bytes_mut()[..copy_bytes].copy_from_slice(pk);
            let pv = &self.ar.prefix_v_f16[l].as_bytes()[..copy_bytes];
            self.ar.v_cache_f16[l].as_bytes_mut()[..copy_bytes].copy_from_slice(pv);
        }
    }

    fn prepare_qwen_causal_mask_and_pos(&mut self, start_pos: usize, n_tokens: usize) -> usize {
        let total_kv = start_pos + n_tokens;
        let n_kv_aligned = total_kv.div_ceil(32) * 32;

        let pos_vec: Vec<i32> = (start_pos as i32..(start_pos + n_tokens) as i32).collect();
        self.ar.pos_i32.write_i32(0, &pos_vec);

        let mut mask_host = vec![f16::NEG_INFINITY; n_tokens * n_kv_aligned];
        for r in 0..n_tokens {
            let q_pos = start_pos + r;
            let row = &mut mask_host[r * n_kv_aligned..(r + 1) * n_kv_aligned];
            row[..=q_pos].fill(f16::ZERO);
        }
        self.ar.mask_f16.write_f16(0, &mask_host);
        n_kv_aligned
    }

    fn encode_qwen_layers(
        model: &Ming3TtsModel,
        ar: &QwenArScratch,
        enc: &mut MetalEncoder<'_>,
        start_pos: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let n_kv_aligned = (start_pos + n_tokens).div_ceil(32) * 32;
        let rope_params = RopeParams {
            n_dims: QWEN_HEAD_DIM as i32,
            is_neox: true,
            freq_base: QWEN_ROPE_THETA,
            ..RopeParams::default()
        };
        let kv_byte_off = start_pos * QWEN_KV_DIM * 2;
        let total_hidden = (n_tokens * QWEN_HIDDEN) as i32;

        for (l, lw) in model.llm_layers.iter().enumerate() {
            Self::encode_single_qwen_layer(
                model,
                lw,
                enc,
                BufferSlice::from(&ar.x_f32),
                BufferSlice::from(&ar.norm_x_f32),
                BufferSlice::from(&ar.q_f32),
                BufferSlice::from(&ar.k_f32),
                BufferSlice::from(&ar.v_f32),
                BufferSlice::from(&ar.k_cache_f16[l]),
                BufferSlice::from(&ar.v_cache_f16[l]),
                kv_byte_off,
                BufferSlice::from(&ar.pos_i32),
                BufferSlice::from(&ar.mask_f16),
                BufferSlice::from(&ar.attn_out_f32),
                BufferSlice::from(&ar.proj_f32),
                BufferSlice::from(&ar.gate_f32),
                BufferSlice::from(&ar.up_f32),
                BufferSlice::from(&ar.ffn_mid_f32),
                n_tokens,
                n_kv_aligned,
                total_hidden,
                &rope_params,
            )?;
        }

        // Normalize last token `x_f32[n_tokens - 1]` -> `z_diff_f32`
        let last_off = (n_tokens - 1) * QWEN_HIDDEN * 4;
        enc.rms_norm_f32(
            BufferSlice::new(&ar.x_f32, last_off),
            Some(BufferSlice::from(&model.llm_norm_f32)),
            BufferSlice::from(&ar.z_diff_f32),
            [QWEN_HIDDEN as i32, 1, 1],
            QWEN_RMS_EPS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_single_qwen_layer(
        model: &Ming3TtsModel,
        lw: &Qwen2LayerWeights,
        enc: &mut MetalEncoder<'_>,
        x_f32: BufferSlice<'_>,
        norm_x_f32: BufferSlice<'_>,
        q_f32: BufferSlice<'_>,
        k_f32: BufferSlice<'_>,
        v_f32: BufferSlice<'_>,
        k_cache_base: BufferSlice<'_>,
        v_cache_base: BufferSlice<'_>,
        kv_write_byte_off: usize,
        pos_i32: BufferSlice<'_>,
        mask_f16: BufferSlice<'_>,
        attn_out_f32: BufferSlice<'_>,
        proj_f32: BufferSlice<'_>,
        gate_f32: BufferSlice<'_>,
        up_f32: BufferSlice<'_>,
        ffn_mid_f32: BufferSlice<'_>,
        n_tokens: usize,
        n_kv_aligned: usize,
        total_hidden: i32,
        rope_params: &RopeParams,
    ) -> Result<()> {
        let m = n_tokens as i32;
        enc.rms_norm_f32(
            x_f32,
            Some(BufferSlice::from(&lw.in_norm_f32)),
            norm_x_f32,
            [QWEN_HIDDEN as i32, m, 1],
            QWEN_RMS_EPS,
        )?;

        enc.mul_mat_2d(
            model.slice(lw.q_proj),
            lw.q_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_HIDDEN as i32,
            norm_x_f32,
            m,
            q_f32,
        )?;
        enc.bin_f32(
            BinOp::Add,
            q_f32,
            [QWEN_HIDDEN as i32, m, 1],
            BufferSlice::from(&lw.q_bias_f32),
            [QWEN_HIDDEN as i32, 1, 1],
            q_f32,
        )?;

        enc.mul_mat_2d(
            model.slice(lw.k_proj),
            lw.k_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_KV_DIM as i32,
            norm_x_f32,
            m,
            k_f32,
        )?;
        enc.bin_f32(
            BinOp::Add,
            k_f32,
            [QWEN_KV_DIM as i32, m, 1],
            BufferSlice::from(&lw.k_bias_f32),
            [QWEN_KV_DIM as i32, 1, 1],
            k_f32,
        )?;

        enc.mul_mat_2d(
            model.slice(lw.v_proj),
            lw.v_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_KV_DIM as i32,
            norm_x_f32,
            m,
            v_f32,
        )?;
        enc.bin_f32(
            BinOp::Add,
            v_f32,
            [QWEN_KV_DIM as i32, m, 1],
            BufferSlice::from(&lw.v_bias_f32),
            [QWEN_KV_DIM as i32, 1, 1],
            v_f32,
        )?;

        enc.rope_f32(
            q_f32,
            pos_i32,
            None,
            q_f32,
            QWEN_HEAD_DIM as i32,
            QWEN_HEADS_Q as i32,
            m,
            rope_params,
        )?;
        enc.rope_f32(
            k_f32,
            pos_i32,
            None,
            k_f32,
            QWEN_HEAD_DIM as i32,
            QWEN_HEADS_KV as i32,
            m,
            rope_params,
        )?;

        enc.cast_contiguous(
            k_f32,
            GgmlDType::F32,
            BufferSlice::new(k_cache_base.buf, k_cache_base.byte_offset + kv_write_byte_off),
            GgmlDType::F16,
            (n_tokens * QWEN_KV_DIM) as i32,
        )?;
        enc.cast_contiguous(
            v_f32,
            GgmlDType::F32,
            BufferSlice::new(v_cache_base.buf, v_cache_base.byte_offset + kv_write_byte_off),
            GgmlDType::F16,
            (n_tokens * QWEN_KV_DIM) as i32,
        )?;

        enc.flash_attn_f16(
            q_f32,
            k_cache_base,
            v_cache_base,
            Some(mask_f16),
            attn_out_f32,
            QWEN_HEAD_DIM as i32,
            QWEN_HEADS_Q as i32,
            QWEN_HEADS_KV as i32,
            m,
            n_kv_aligned as i32,
            0.125, // 1 / sqrt(64)
            0.0,
        )?;

        enc.mul_mat_2d(
            model.slice(lw.o_proj),
            lw.o_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_HIDDEN as i32,
            attn_out_f32,
            m,
            proj_f32,
        )?;
        enc.bin_f32(
            BinOp::Add,
            x_f32,
            [total_hidden, 1, 1],
            proj_f32,
            [total_hidden, 1, 1],
            x_f32,
        )?;

        enc.rms_norm_f32(
            x_f32,
            Some(BufferSlice::from(&lw.post_norm_f32)),
            norm_x_f32,
            [QWEN_HIDDEN as i32, m, 1],
            QWEN_RMS_EPS,
        )?;

        enc.mul_mat_2d(
            model.slice(lw.gate_proj),
            lw.gate_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_INTERMEDIATE as i32,
            norm_x_f32,
            m,
            gate_f32,
        )?;
        enc.mul_mat_2d(
            model.slice(lw.up_proj),
            lw.up_proj.dtype,
            QWEN_HIDDEN as i32,
            QWEN_INTERMEDIATE as i32,
            norm_x_f32,
            m,
            up_f32,
        )?;
        enc.glu_f32(
            GluOp::Swiglu,
            gate_f32,
            up_f32,
            ffn_mid_f32,
            QWEN_INTERMEDIATE as i32,
            m,
        )?;
        enc.mul_mat_2d(
            model.slice(lw.down_proj),
            lw.down_proj.dtype,
            QWEN_INTERMEDIATE as i32,
            QWEN_HIDDEN as i32,
            ffn_mid_f32,
            m,
            proj_f32,
        )?;
        enc.bin_f32(
            BinOp::Add,
            x_f32,
            [total_hidden, 1, 1],
            proj_f32,
            [total_hidden, 1, 1],
            x_f32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dit_blocks(
        model: &Ming3TtsModel,
        blocks: &[DiTBlockWeights],
        dit: &DitScratch,
        enc: &mut MetalEncoder<'_>,
        rope_pos_i32: BufferSlice<'_>,
        rope_freq_factors_f32: BufferSlice<'_>,
        mask_f16: BufferSlice<'_>,
        m_rows: usize,
    ) -> Result<()> {
        let m = m_rows as i32;
        let total_elems = (m_rows * DIT_HIDDEN) as i32;
        let rope_params = RopeParams {
            n_dims: DIT_HEAD_DIM as i32,
            is_neox: false, // `x_transformers` rotates adjacent pairs `[-x1, x0]`
            freq_base: DIT_ROPE_BASE,
            ..RopeParams::default()
        };

        let seq_x = BufferSlice::from(&dit.seq_x_f32);
        let norm_x = BufferSlice::from(&dit.norm_x_f32);
        let q = BufferSlice::from(&dit.q_f32);
        let k = BufferSlice::from(&dit.k_f32);
        let v = BufferSlice::from(&dit.v_f32);
        let kv_k = BufferSlice::from(&dit.kv_k_f16);
        let kv_v = BufferSlice::from(&dit.kv_v_f16);
        let attn_out = BufferSlice::from(&dit.attn_out_f32);
        let proj = BufferSlice::from(&dit.proj_f32);
        let mlp_mid = BufferSlice::from(&dit.mlp_mid_f32);

        for blk in blocks {
            enc.rms_norm_f32(
                seq_x,
                Some(BufferSlice::from(&blk.norm1_f32)),
                norm_x,
                [DIT_HIDDEN as i32, m, 1],
                DIT_RMS_EPS,
            )?;

            enc.mul_mat_2d(
                model.slice(blk.to_q),
                blk.to_q.dtype,
                DIT_HIDDEN as i32,
                DIT_HIDDEN as i32,
                norm_x,
                m,
                q,
            )?;
            enc.bin_f32(
                BinOp::Add,
                q,
                [DIT_HIDDEN as i32, m, 1],
                BufferSlice::from(&blk.to_q_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                q,
            )?;

            enc.mul_mat_2d(
                model.slice(blk.to_k),
                blk.to_k.dtype,
                DIT_HIDDEN as i32,
                DIT_HIDDEN as i32,
                norm_x,
                m,
                k,
            )?;
            enc.bin_f32(
                BinOp::Add,
                k,
                [DIT_HIDDEN as i32, m, 1],
                BufferSlice::from(&blk.to_k_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                k,
            )?;

            enc.mul_mat_2d(
                model.slice(blk.to_v),
                blk.to_v.dtype,
                DIT_HIDDEN as i32,
                DIT_HIDDEN as i32,
                norm_x,
                m,
                v,
            )?;
            enc.bin_f32(
                BinOp::Add,
                v,
                [DIT_HIDDEN as i32, m, 1],
                BufferSlice::from(&blk.to_v_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                v,
            )?;

            enc.rope_f32(
                q,
                rope_pos_i32,
                Some(rope_freq_factors_f32),
                q,
                DIT_HEAD_DIM as i32,
                DIT_HEADS as i32,
                m,
                &rope_params,
            )?;
            enc.rope_f32(
                k,
                rope_pos_i32,
                Some(rope_freq_factors_f32),
                k,
                DIT_HEAD_DIM as i32,
                DIT_HEADS as i32,
                m,
                &rope_params,
            )?;

            enc.cast_contiguous(k, GgmlDType::F32, kv_k, GgmlDType::F16, total_elems)?;
            enc.cast_contiguous(v, GgmlDType::F32, kv_v, GgmlDType::F16, total_elems)?;

            enc.flash_attn_f16(
                q,
                kv_k,
                kv_v,
                Some(mask_f16),
                attn_out,
                DIT_HEAD_DIM as i32,
                DIT_HEADS as i32,
                DIT_HEADS as i32,
                m,
                32,
                0.125, // 1 / sqrt(64)
                0.0,
            )?;

            enc.mul_mat_2d(
                model.slice(blk.to_out),
                blk.to_out.dtype,
                DIT_HIDDEN as i32,
                DIT_HIDDEN as i32,
                attn_out,
                m,
                proj,
            )?;
            enc.bin_f32(
                BinOp::Add,
                proj,
                [DIT_HIDDEN as i32, m, 1],
                BufferSlice::from(&blk.to_out_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                proj,
            )?;
            enc.bin_f32(
                BinOp::Add,
                seq_x,
                [total_elems, 1, 1],
                proj,
                [total_elems, 1, 1],
                seq_x,
            )?;

            enc.rms_norm_f32(
                seq_x,
                Some(BufferSlice::from(&blk.norm2_f32)),
                norm_x,
                [DIT_HIDDEN as i32, m, 1],
                DIT_RMS_EPS,
            )?;

            enc.mul_mat_2d(
                model.slice(blk.ff_in),
                blk.ff_in.dtype,
                DIT_HIDDEN as i32,
                DIT_MLP_DIM as i32,
                norm_x,
                m,
                mlp_mid,
            )?;
            enc.bin_f32(
                BinOp::Add,
                mlp_mid,
                [DIT_MLP_DIM as i32, m, 1],
                BufferSlice::from(&blk.ff_in_bias_f32),
                [DIT_MLP_DIM as i32, 1, 1],
                mlp_mid,
            )?;
            // `nn.GELU(approximate="tanh")` in `fm/modules.py`
            enc.unary_f32(UnaryOp::Gelu, mlp_mid, mlp_mid, m * (DIT_MLP_DIM as i32))?;

            enc.mul_mat_2d(
                model.slice(blk.ff_out),
                blk.ff_out.dtype,
                DIT_MLP_DIM as i32,
                DIT_HIDDEN as i32,
                mlp_mid,
                m,
                proj,
            )?;
            enc.bin_f32(
                BinOp::Add,
                proj,
                [DIT_HIDDEN as i32, m, 1],
                BufferSlice::from(&blk.ff_out_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                proj,
            )?;
            enc.bin_f32(
                BinOp::Add,
                seq_x,
                [total_elems, 1, 1],
                proj,
                [total_elems, 1, 1],
                seq_x,
            )?;
        }

        Ok(())
    }

    /// Encodes `FlowLoss.sample` (all Euler steps) + `Aggregator` (`linear_proj_audio`) into `enc`.
    fn encode_flow_and_aggregator(
        model: &Ming3TtsModel,
        schedule: &FlowCfmSchedule,
        dit: &DitScratch,
        ar: &QwenArScratch,
        enc: &mut MetalEncoder<'_>,
        cfg_scale: f32,
    ) -> Result<()> {
        let row_bytes = DIT_HIDDEN * 4;

        // 1. Project LLM conditioning `c_cond = cond_embedder(z_diff)` and `hist_emb = x_embedder(hist_latent)`
        enc.mul_mat_2d(
            model.slice(model.flow.cond_proj),
            model.flow.cond_proj.dtype,
            QWEN_HIDDEN as i32,
            DIT_HIDDEN as i32,
            BufferSlice::from(&ar.z_diff_f32),
            1,
            BufferSlice::from(&dit.c_cond_f32),
        )?;
        enc.bin_f32(
            BinOp::Add,
            BufferSlice::from(&dit.c_cond_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&model.flow.cond_bias_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&dit.c_cond_f32),
        )?;

        enc.mul_mat_2d(
            model.slice(model.flow.x_proj),
            model.flow.x_proj.dtype,
            LATENT_DIM as i32,
            DIT_HIDDEN as i32,
            BufferSlice::from(&dit.hist_latent_f32),
            1,
            BufferSlice::from(&dit.hist_emb_f32),
        )?;
        enc.bin_f32(
            BinOp::Add,
            BufferSlice::from(&dit.hist_emb_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&model.flow.x_bias_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&dit.hist_emb_f32),
        )?;

        // 2. Integrate Euler ODE across all `schedule.steps`
        for s in 0..schedule.steps {
            let dt = schedule.dt[s];

            // `x_now_emb = x_embedder(y_latent)`
            enc.mul_mat_2d(
                model.slice(model.flow.x_proj),
                model.flow.x_proj.dtype,
                LATENT_DIM as i32,
                DIT_HIDDEN as i32,
                BufferSlice::from(&dit.y_latent_f32),
                1,
                BufferSlice::from(&dit.x_now_emb_f32),
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&dit.x_now_emb_f32),
                [DIT_HIDDEN as i32, 1, 1],
                BufferSlice::from(&model.flow.x_bias_f32),
                [DIT_HIDDEN as i32, 1, 1],
                BufferSlice::from(&dit.x_now_emb_f32),
            )?;

            // Assemble `[6, 1024]` CFG batch:
            // Row 0: t_emb[s] + c_cond
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::new(&schedule.t_emb_f32, s * row_bytes),
                [DIT_HIDDEN as i32, 1, 1],
                BufferSlice::from(&dit.c_cond_f32),
                [DIT_HIDDEN as i32, 1, 1],
                BufferSlice::new(&dit.seq_x_f32, 0),
            )?;
            // Row 1: hist_emb
            enc.cast_contiguous(
                BufferSlice::from(&dit.hist_emb_f32),
                GgmlDType::F32,
                BufferSlice::new(&dit.seq_x_f32, row_bytes),
                GgmlDType::F32,
                DIT_HIDDEN as i32,
            )?;
            // Row 2: x_now_emb
            enc.cast_contiguous(
                BufferSlice::from(&dit.x_now_emb_f32),
                GgmlDType::F32,
                BufferSlice::new(&dit.seq_x_f32, 2 * row_bytes),
                GgmlDType::F32,
                DIT_HIDDEN as i32,
            )?;
            // Row 3: uncond_y[s] = t_emb[s] + cond_bias
            enc.cast_contiguous(
                BufferSlice::new(&schedule.uncond_y_f32, s * row_bytes),
                GgmlDType::F32,
                BufferSlice::new(&dit.seq_x_f32, 3 * row_bytes),
                GgmlDType::F32,
                DIT_HIDDEN as i32,
            )?;
            // Row 4: hist_emb
            enc.cast_contiguous(
                BufferSlice::from(&dit.hist_emb_f32),
                GgmlDType::F32,
                BufferSlice::new(&dit.seq_x_f32, 4 * row_bytes),
                GgmlDType::F32,
                DIT_HIDDEN as i32,
            )?;
            // Row 5: x_now_emb
            enc.cast_contiguous(
                BufferSlice::from(&dit.x_now_emb_f32),
                GgmlDType::F32,
                BufferSlice::new(&dit.seq_x_f32, 5 * row_bytes),
                GgmlDType::F32,
                DIT_HIDDEN as i32,
            )?;

            Self::encode_dit_blocks(
                model,
                &model.flow.blocks,
                dit,
                enc,
                BufferSlice::from(&model.flow.rope_pos_i32),
                BufferSlice::from(&model.flow.rope_freq_factors_f32),
                BufferSlice::from(&model.flow.cfg_mask_f16),
                6,
            )?;

            // Final layer on `[6, 1024]` -> `[6, 64]` (row 2 = `pred`, row 5 = `null_pred`)
            enc.rms_norm_f32(
                BufferSlice::from(&dit.seq_x_f32),
                Some(BufferSlice::from(&model.flow.norm_final_f32)),
                BufferSlice::from(&dit.norm_x_f32),
                [DIT_HIDDEN as i32, 6, 1],
                DIT_RMS_EPS,
            )?;
            enc.mul_mat_2d(
                model.slice(model.flow.final_linear),
                model.flow.final_linear.dtype,
                DIT_HIDDEN as i32,
                LATENT_DIM as i32,
                BufferSlice::from(&dit.norm_x_f32),
                6,
                BufferSlice::from(&dit.final_out_f32),
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&dit.final_out_f32),
                [LATENT_DIM as i32, 6, 1],
                BufferSlice::from(&model.flow.final_bias_f32),
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.final_out_f32),
            )?;

            let pred_slice = BufferSlice::new(&dit.final_out_f32, 2 * LATENT_DIM * 4);
            let null_slice = BufferSlice::new(&dit.final_out_f32, 5 * LATENT_DIM * 4);

            // `vel = pred + cfg_scale * (pred - null_pred)`
            enc.bin_f32(
                BinOp::Sub,
                pred_slice,
                [LATENT_DIM as i32, 1, 1],
                null_slice,
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.vel_tmp_f32),
            )?;
            enc.scale_bias_f32(
                BufferSlice::from(&dit.vel_tmp_f32),
                BufferSlice::from(&dit.vel_tmp_f32),
                LATENT_DIM as i32,
                cfg_scale,
                0.0,
            )?;
            enc.bin_f32(
                BinOp::Add,
                pred_slice,
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.vel_tmp_f32),
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.vel_f32),
            )?;
            // `y = y + dt * vel`
            enc.scale_bias_f32(
                BufferSlice::from(&dit.vel_f32),
                BufferSlice::from(&dit.vel_f32),
                LATENT_DIM as i32,
                dt,
                0.0,
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&dit.y_latent_f32),
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.vel_f32),
                [LATENT_DIM as i32, 1, 1],
                BufferSlice::from(&dit.y_latent_f32),
            )?;
        }

        // 3. Update `hist_latent_f32 = y_latent_f32` (`history_patch_size = 1`)
        enc.cast_contiguous(
            BufferSlice::from(&dit.y_latent_f32),
            GgmlDType::F32,
            BufferSlice::from(&dit.hist_latent_f32),
            GgmlDType::F32,
            LATENT_DIM as i32,
        )?;

        // 4. Aggregator (`linear_proj_audio`): `[cls_embed, x_embedder(y_latent)]` (`[2, 1024]`) -> row 0 `[896]`
        enc.cast_contiguous(
            BufferSlice::from(&model.aggregator.cls_embed_f32),
            GgmlDType::F32,
            BufferSlice::new(&dit.seq_x_f32, 0),
            GgmlDType::F32,
            DIT_HIDDEN as i32,
        )?;
        enc.mul_mat_2d(
            model.slice(model.aggregator.x_proj),
            model.aggregator.x_proj.dtype,
            LATENT_DIM as i32,
            DIT_HIDDEN as i32,
            BufferSlice::from(&dit.y_latent_f32),
            1,
            BufferSlice::new(&dit.seq_x_f32, row_bytes),
        )?;
        enc.bin_f32(
            BinOp::Add,
            BufferSlice::new(&dit.seq_x_f32, row_bytes),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::from(&model.aggregator.x_bias_f32),
            [DIT_HIDDEN as i32, 1, 1],
            BufferSlice::new(&dit.seq_x_f32, row_bytes),
        )?;

        Self::encode_dit_blocks(
            model,
            &model.aggregator.blocks,
            dit,
            enc,
            BufferSlice::from(&model.aggregator.rope_pos_i32),
            BufferSlice::from(&model.aggregator.rope_freq_factors_f32),
            BufferSlice::from(&model.aggregator.attn_mask_f16),
            2,
        )?;

        // Only row 0 (`x[:, :1, :]`) is consumed by the next LLM step
        enc.rms_norm_f32(
            BufferSlice::new(&dit.seq_x_f32, 0),
            Some(BufferSlice::from(&model.aggregator.norm_final_f32)),
            BufferSlice::new(&dit.norm_x_f32, 0),
            [DIT_HIDDEN as i32, 1, 1],
            DIT_RMS_EPS,
        )?;
        enc.mul_mat_2d(
            model.slice(model.aggregator.final_linear),
            model.aggregator.final_linear.dtype,
            DIT_HIDDEN as i32,
            QWEN_HIDDEN as i32,
            BufferSlice::new(&dit.norm_x_f32, 0),
            1,
            BufferSlice::from(&ar.next_embed_f32),
        )?;
        enc.bin_f32(
            BinOp::Add,
            BufferSlice::from(&ar.next_embed_f32),
            [QWEN_HIDDEN as i32, 1, 1],
            BufferSlice::from(&model.aggregator.final_bias_f32),
            [QWEN_HIDDEN as i32, 1, 1],
            BufferSlice::from(&ar.next_embed_f32),
        )
    }

    fn should_stop(&self, step: usize) -> bool {
        if step <= 3 {
            return false;
        }
        let z = self.ar.z_diff_f32.as_f32_slice();
        let w = &self.model.stop_head_w_f32;
        let mut logit0 = self.model.stop_head_b_f32[0];
        let mut logit1 = self.model.stop_head_b_f32[1];
        for i in 0..QWEN_HIDDEN {
            let v = z[i];
            logit0 += w[i] * v;
            logit1 += w[QWEN_HIDDEN + i] * v;
        }
        // `softmax([logit0, logit1])[1] > 0.5` <=> `logit1 > logit0`
        logit1 > logit0
    }

    fn decode_latents_to_waveform(&mut self, latents: &[f32], n_patches: usize) -> Result<Vec<f32>> {
        if n_patches == 0 {
            return Ok(Vec::new());
        }
        if n_patches > MAX_PATCHES_PER_CLAUSE {
            bail!(
                "AudioVAE patch count ({n_patches}) exceeds MAX_PATCHES_PER_CLAUSE ({MAX_PATCHES_PER_CLAUSE})"
            );
        }

        self.vae.latents_f32.write_f32(0, &latents[..n_patches * LATENT_DIM]);

        let model = Arc::clone(&self.model);
        // 1. Project `fc1`: `[n_patches, 64] -> [n_patches, 896]`
        model.backend.with_batch(|enc| {
            enc.mul_mat_2d(
                model.slice(model.vae.fc1),
                model.vae.fc1.dtype,
                LATENT_DIM as i32,
                QWEN_HIDDEN as i32,
                BufferSlice::from(&self.vae.latents_f32),
                n_patches as i32,
                BufferSlice::from(&self.vae.fc1_out_f32),
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&self.vae.fc1_out_f32),
                [QWEN_HIDDEN as i32, n_patches as i32, 1],
                BufferSlice::from(&model.vae.fc1_bias_f32),
                [QWEN_HIDDEN as i32, 1, 1],
                BufferSlice::from(&self.vae.fc1_out_f32),
            )
        })?;

        // 2. `nn.Upsample(scale_factor=4, mode='linear', align_corners=False)`: `n_patches -> 4 * n_patches`
        let t_vae = n_patches * VAE_UPSAMPLE_FACTOR;
        {
            let src = self.vae.fc1_out_f32.as_f32_slice();
            let dst = self.vae.x_f32.as_f32_slice_mut();
            let max_idx = (n_patches - 1) as f32;
            for j in 0..t_vae {
                let coord = ((j as f32) + 0.5) * 0.25 - 0.5;
                let clamped = coord.clamp(0.0, max_idx);
                let i0 = clamped.floor() as usize;
                let i1 = (i0 + 1).min(n_patches - 1);
                let alpha = clamped - (i0 as f32);
                let inv_alpha = 1.0 - alpha;

                let s0 = &src[i0 * QWEN_HIDDEN..(i0 + 1) * QWEN_HIDDEN];
                let s1 = &src[i1 * QWEN_HIDDEN..(i1 + 1) * QWEN_HIDDEN];
                let d_row = &mut dst[j * QWEN_HIDDEN..(j + 1) * QWEN_HIDDEN];
                for c in 0..QWEN_HIDDEN {
                    d_row[c] = inv_alpha * s0[c] + alpha * s1[c];
                }
            }
        }

        // 3. Causal sliding-window (`SWA = 64`) attention mask `[t_vae, n_kv_aligned]`
        let n_kv_aligned = t_vae.div_ceil(32) * 32;
        {
            let mut mask_host = vec![f16::NEG_INFINITY; t_vae * n_kv_aligned];
            for q in 0..t_vae {
                let k_start = q.saturating_sub(VAE_SLIDING_WINDOW);
                let row = &mut mask_host[q * n_kv_aligned..(q + 1) * n_kv_aligned];
                row[k_start..=q].fill(f16::ZERO);
            }
            self.vae.mask_f16.write_f16(0, &mask_host);
        }

        // 4. 24-layer causal Qwen2 AudioVAE decoder + norm + `head.out` in one GPU batch
        let pos: Vec<i32> = (0..t_vae as i32).collect();
        self.vae.pos_i32.write_i32(0, &pos);

        let rope_params = RopeParams {
            n_dims: QWEN_HEAD_DIM as i32,
            is_neox: true,
            freq_base: QWEN_ROPE_THETA,
            ..RopeParams::default()
        };
        let total_hidden = (t_vae * QWEN_HIDDEN) as i32;

        model.backend.with_batch(|enc| {
            for (l, lw) in model.vae.layers.iter().enumerate() {
                Self::encode_single_qwen_layer(
                    &model,
                    lw,
                    enc,
                    BufferSlice::from(&self.vae.x_f32),
                    BufferSlice::from(&self.vae.norm_x_f32),
                    BufferSlice::from(&self.vae.q_f32),
                    BufferSlice::from(&self.vae.k_f32),
                    BufferSlice::from(&self.vae.v_f32),
                    BufferSlice::from(&self.vae.k_cache_f16[l]),
                    BufferSlice::from(&self.vae.v_cache_f16[l]),
                    0,
                    BufferSlice::from(&self.vae.pos_i32),
                    BufferSlice::from(&self.vae.mask_f16),
                    BufferSlice::from(&self.vae.attn_out_f32),
                    BufferSlice::from(&self.vae.proj_f32),
                    BufferSlice::from(&self.vae.gate_f32),
                    BufferSlice::from(&self.vae.up_f32),
                    BufferSlice::from(&self.vae.ffn_mid_f32),
                    t_vae,
                    n_kv_aligned,
                    total_hidden,
                    &rope_params,
                )?;
            }

            enc.rms_norm_f32(
                BufferSlice::from(&self.vae.x_f32),
                Some(BufferSlice::from(&model.vae.norm_f32)),
                BufferSlice::from(&self.vae.norm_x_f32),
                [QWEN_HIDDEN as i32, t_vae as i32, 1],
                QWEN_RMS_EPS,
            )?;

            enc.mul_mat_2d(
                model.slice(model.vae.head_out),
                model.vae.head_out.dtype,
                QWEN_HIDDEN as i32,
                VAE_HEAD_OUT_DIM as i32,
                BufferSlice::from(&self.vae.norm_x_f32),
                t_vae as i32,
                BufferSlice::from(&self.vae.head_out_f32),
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&self.vae.head_out_f32),
                [VAE_HEAD_OUT_DIM as i32, t_vae as i32, 1],
                BufferSlice::from(&model.vae.head_out_bias_f32),
                [VAE_HEAD_OUT_DIM as i32, 1, 1],
                BufferSlice::from(&self.vae.head_out_f32),
            )
        })?;

        // 5. GPU ISTFT synthesis -> 44.1 kHz PCM
        let head_slice = &self.vae.head_out_f32.as_f32_slice()[..t_vae * VAE_HEAD_OUT_DIM];
        let mut pcm = model
            .vae
            .istft
            .reconstruct(&model.backend, head_slice, t_vae, &mut self.vae.istft)?;

        if self.config.trim_trailing_silence {
            trim_trailing_quiet_frames(&mut pcm, MING_TTS_SAMPLE_RATE_HZ as usize);
        }
        Ok(pcm)
    }

    /// Incrementally decodes newly generated latent patches (`[0..n_patches]`) through `fc1`,
    /// causal linear upsampling, per-layer `SWA = 64` KV-cached 24-layer Qwen2 AudioVAE, and
    /// stateful overlap-add [`StreamingIstft`].
    ///
    /// Every emitted sample is bit-exact with offline [`Self::decode_latents_to_waveform`]!
    fn decode_latents_streaming_step(
        &mut self,
        latents: &[f32],
        n_patches: usize,
        is_final: bool,
    ) -> Result<Vec<f32>> {
        if n_patches == 0 {
            return Ok(if is_final {
                self.vae.streaming_istft.finish()
            } else {
                Vec::new()
            });
        }
        if n_patches > MAX_PATCHES_PER_CLAUSE {
            bail!(
                "AudioVAE patch count ({n_patches}) exceeds MAX_PATCHES_PER_CLAUSE ({MAX_PATCHES_PER_CLAUSE})"
            );
        }

        let model = Arc::clone(&self.model);

        // 1. Project only newly arrived patches `[p_prev .. n_patches)` through `fc1`
        let p_prev = self.vae.vae_fc1_done;
        if n_patches > p_prev {
            let new_p = n_patches - p_prev;
            let lat_src = &latents[p_prev * LATENT_DIM..n_patches * LATENT_DIM];
            self.vae
                .latents_f32
                .write_f32(p_prev * LATENT_DIM, lat_src);

            let fc1_dst = BufferSlice::new(&self.vae.fc1_out_f32, p_prev * QWEN_HIDDEN * 4);
            let lat_slice = BufferSlice::new(&self.vae.latents_f32, p_prev * LATENT_DIM * 4);

            model.backend.with_batch(|enc| {
                enc.mul_mat_2d(
                    model.slice(model.vae.fc1),
                    model.vae.fc1.dtype,
                    LATENT_DIM as i32,
                    QWEN_HIDDEN as i32,
                    lat_slice,
                    new_p as i32,
                    fc1_dst,
                )?;
                enc.bin_f32(
                    BinOp::Add,
                    fc1_dst,
                    [QWEN_HIDDEN as i32, new_p as i32, 1],
                    BufferSlice::from(&model.vae.fc1_bias_f32),
                    [QWEN_HIDDEN as i32, 1, 1],
                    fc1_dst,
                )
            })?;
            self.vae.vae_fc1_done = n_patches;
        }

        // 2. Determine causally finalized upsampled AudioVAE frame boundary:
        // For `j < 4 * P - 2`, `coord = (j + 0.5) * 0.25 - 0.5 <= P - 1.125 < P - 1`,
        // so `i0 = P - 2` and `i1 = P - 1` depend strictly on patches `0 ..= P - 1`.
        let new_vae_end = if is_final {
            n_patches * VAE_UPSAMPLE_FACTOR
        } else if n_patches >= 2 {
            n_patches * VAE_UPSAMPLE_FACTOR - 2
        } else {
            0
        };

        let start_f = self.vae.vae_frames_done;
        if new_vae_end <= start_f {
            return Ok(if is_final {
                self.vae.streaming_istft.finish()
            } else {
                Vec::new()
            });
        }
        let m_frames = new_vae_end - start_f;

        // 3. Linear upsample `[start_f .. new_vae_end)` into `x_f32[0 .. m_frames * 896]`
        {
            let src = self.vae.fc1_out_f32.as_f32_slice();
            let dst = self.vae.x_f32.as_f32_slice_mut();
            let max_idx = (n_patches - 1) as f32;
            for local_j in 0..m_frames {
                let j = start_f + local_j;
                let coord = ((j as f32) + 0.5) * 0.25 - 0.5;
                let clamped = coord.clamp(0.0, max_idx);
                let i0 = clamped.floor() as usize;
                let i1 = (i0 + 1).min(n_patches - 1);
                let alpha = clamped - (i0 as f32);
                let inv_alpha = 1.0 - alpha;

                let s0 = &src[i0 * QWEN_HIDDEN..(i0 + 1) * QWEN_HIDDEN];
                let s1 = &src[i1 * QWEN_HIDDEN..(i1 + 1) * QWEN_HIDDEN];
                let d_row = &mut dst[local_j * QWEN_HIDDEN..(local_j + 1) * QWEN_HIDDEN];
                for c in 0..QWEN_HIDDEN {
                    d_row[c] = inv_alpha * s0[c] + alpha * s1[c];
                }
            }
        }

        // 4. Positions `[start_f .. new_vae_end)` & causal SWA=64 mask `[m_frames, n_kv_aligned]`
        let pos_vec: Vec<i32> = (start_f as i32..new_vae_end as i32).collect();
        self.vae.pos_i32.write_i32(0, &pos_vec);

        let n_kv_aligned = new_vae_end.div_ceil(32) * 32;
        {
            let mut mask_host = vec![f16::NEG_INFINITY; m_frames * n_kv_aligned];
            for local_q in 0..m_frames {
                let q = start_f + local_q;
                let k_start = q.saturating_sub(VAE_SLIDING_WINDOW);
                let row = &mut mask_host[local_q * n_kv_aligned..(local_q + 1) * n_kv_aligned];
                row[k_start..=q].fill(f16::ZERO);
            }
            self.vae.mask_f16.write_f16(0, &mask_host);
        }

        // 5. Run 24-layer Qwen2 AudioVAE incrementally writing at `kv_write_byte_off`
        let rope_params = RopeParams {
            n_dims: QWEN_HEAD_DIM as i32,
            is_neox: true,
            freq_base: QWEN_ROPE_THETA,
            ..RopeParams::default()
        };
        let kv_write_byte_off = start_f * QWEN_KV_DIM * 2;
        let total_hidden = (m_frames * QWEN_HIDDEN) as i32;

        model.backend.with_batch(|enc| {
            for (l, lw) in model.vae.layers.iter().enumerate() {
                Self::encode_single_qwen_layer(
                    &model,
                    lw,
                    enc,
                    BufferSlice::from(&self.vae.x_f32),
                    BufferSlice::from(&self.vae.norm_x_f32),
                    BufferSlice::from(&self.vae.q_f32),
                    BufferSlice::from(&self.vae.k_f32),
                    BufferSlice::from(&self.vae.v_f32),
                    BufferSlice::from(&self.vae.k_cache_f16[l]),
                    BufferSlice::from(&self.vae.v_cache_f16[l]),
                    kv_write_byte_off,
                    BufferSlice::from(&self.vae.pos_i32),
                    BufferSlice::from(&self.vae.mask_f16),
                    BufferSlice::from(&self.vae.attn_out_f32),
                    BufferSlice::from(&self.vae.proj_f32),
                    BufferSlice::from(&self.vae.gate_f32),
                    BufferSlice::from(&self.vae.up_f32),
                    BufferSlice::from(&self.vae.ffn_mid_f32),
                    m_frames,
                    n_kv_aligned,
                    total_hidden,
                    &rope_params,
                )?;
            }

            enc.rms_norm_f32(
                BufferSlice::from(&self.vae.x_f32),
                Some(BufferSlice::from(&model.vae.norm_f32)),
                BufferSlice::from(&self.vae.norm_x_f32),
                [QWEN_HIDDEN as i32, m_frames as i32, 1],
                QWEN_RMS_EPS,
            )?;

            enc.mul_mat_2d(
                model.slice(model.vae.head_out),
                model.vae.head_out.dtype,
                QWEN_HIDDEN as i32,
                VAE_HEAD_OUT_DIM as i32,
                BufferSlice::from(&self.vae.norm_x_f32),
                m_frames as i32,
                BufferSlice::from(&self.vae.head_out_f32),
            )?;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&self.vae.head_out_f32),
                [VAE_HEAD_OUT_DIM as i32, m_frames as i32, 1],
                BufferSlice::from(&model.vae.head_out_bias_f32),
                [VAE_HEAD_OUT_DIM as i32, 1, 1],
                BufferSlice::from(&self.vae.head_out_f32),
            )
        })?;
        self.vae.vae_frames_done = new_vae_end;

        // 6. Push `m_frames` STFT rows into stateful overlap-add `StreamingIstft`
        let head_slice = &self.vae.head_out_f32.as_f32_slice()[..m_frames * VAE_HEAD_OUT_DIM];
        let mut pcm_chunk = self.vae.streaming_istft.push_frames(
            &model.vae.istft,
            &model.backend,
            head_slice,
            m_frames,
            &mut self.vae.istft,
        )?;
        if is_final {
            pcm_chunk.extend_from_slice(&self.vae.streaming_istft.finish());
            if self.config.trim_trailing_silence {
                trim_trailing_quiet_tail_chunk(&mut pcm_chunk, MING_TTS_SAMPLE_RATE_HZ as usize);
            }
        }
        Ok(pcm_chunk)
    }

    fn synthesize_single_fragment_inner(
        &mut self,
        clause_text: &str,
        override_max_steps: Option<usize>,
    ) -> Result<Vec<f32>> {
        let trimmed = clause_text.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let suffix_ids = self.model.tokenizer.build_clause_suffix_ids(
            trimmed,
            self.effective_voice_id(),
            self.config.style_instruction.as_deref(),
        )?;

        let plen = self.ar.prefix_len;
        let slen = suffix_ids.len();
        let prompt_total = plen + slen;
        if prompt_total + 8 >= QWEN_MAX_CACHE_LEN {
            bail!(
                "Ming TTS clause prompt ({prompt_total} tokens) leaves insufficient space in 512-token context"
            );
        }

        self.restore_prefix_kv();
        self.dit.hist_latent_f32.as_f32_slice_mut().fill(0.0);

        // Prefill clause suffix starting at `plen`
        self.ar.tok_ids_i32.write_i32(0, &suffix_ids);
        self.prepare_qwen_causal_mask_and_pos(plen, slen);

        let model = Arc::clone(&self.model);
        let cfg_scale = self.config.cfg_scale;

        // Heuristic upper bound: ~1.8 patches per character + 24 patch margin, bounded by 512 context & MAX_PATCHES
        let char_count = trimmed.chars().count();
        let adaptive_cap = (char_count * 2 + 28).clamp(24, MAX_PATCHES_PER_CLAUSE);
        let decode_budget = (QWEN_MAX_CACHE_LEN - prompt_total)
            .min(MAX_PATCHES_PER_CLAUSE)
            .min(adaptive_cap);
        let max_steps = override_max_steps.unwrap_or(decode_budget).min(decode_budget);

        let mut noise_host = [0.0f32; LATENT_DIM];
        let mut latents_acc = Vec::with_capacity(max_steps * LATENT_DIM);

        let mut cur_pos = prompt_total;
        for step in 0..max_steps {
            self.rng.fill_randn(&mut noise_host);
            self.dit.y_latent_f32.write_f32(0, &noise_host);

            if step > 0 {
                self.prepare_qwen_causal_mask_and_pos(cur_pos, 1);
            }

            let schedule = self
                .custom_schedule
                .as_ref()
                .unwrap_or(&model.flow.default_schedule_10);

            model.backend.with_batch(|enc| {
                if step == 0 {
                    enc.get_rows(
                        model.slice(model.embed_tokens),
                        model.embed_tokens.dtype,
                        QWEN_HIDDEN as i32,
                        model.embed_tokens.n_out,
                        BufferSlice::from(&self.ar.tok_ids_i32),
                        slen as i32,
                        BufferSlice::from(&self.ar.x_f32),
                    )?;
                    Self::encode_qwen_layers(&model, &self.ar, enc, plen, slen)?;
                } else {
                    enc.cast_contiguous(
                        BufferSlice::from(&self.ar.next_embed_f32),
                        GgmlDType::F32,
                        BufferSlice::new(&self.ar.x_f32, 0),
                        GgmlDType::F32,
                        QWEN_HIDDEN as i32,
                    )?;
                    Self::encode_qwen_layers(&model, &self.ar, enc, cur_pos, 1)?;
                }

                Self::encode_flow_and_aggregator(
                    &model,
                    schedule,
                    &self.dit,
                    &self.ar,
                    enc,
                    cfg_scale,
                )
            })?;

            if step > 0 {
                cur_pos += 1;
            }

            latents_acc.extend_from_slice(self.dit.y_latent_f32.as_f32_slice());
            if self.should_stop(step) {
                break;
            }
        }

        let n_patches = latents_acc.len() / LATENT_DIM;
        self.decode_latents_to_waveform(&latents_acc, n_patches)
    }

    fn synthesize_single_fragment_streaming(
        &mut self,
        clause_text: &str,
        patches_per_chunk: usize,
        on_chunk: &mut dyn FnMut(&[f32]) -> Result<bool, String>,
    ) -> Result<(usize, bool)> {
        let trimmed = clause_text.trim();
        if trimmed.is_empty() {
            return Ok((0, true));
        }
        let chunk_every = patches_per_chunk.max(2);

        let suffix_ids = self.model.tokenizer.build_clause_suffix_ids(
            trimmed,
            self.effective_voice_id(),
            self.config.style_instruction.as_deref(),
        )?;

        let plen = self.ar.prefix_len;
        let slen = suffix_ids.len();
        let prompt_total = plen + slen;
        if prompt_total + 8 >= QWEN_MAX_CACHE_LEN {
            bail!(
                "Ming TTS clause prompt ({prompt_total} tokens) leaves insufficient space in 512-token context"
            );
        }

        self.restore_prefix_kv();
        self.dit.hist_latent_f32.as_f32_slice_mut().fill(0.0);
        self.vae.reset_streaming();

        self.ar.tok_ids_i32.write_i32(0, &suffix_ids);
        self.prepare_qwen_causal_mask_and_pos(plen, slen);

        let model = Arc::clone(&self.model);
        let cfg_scale = self.config.cfg_scale;

        let char_count = trimmed.chars().count();
        let adaptive_cap = (char_count * 2 + 28).clamp(24, MAX_PATCHES_PER_CLAUSE);
        let max_steps = (QWEN_MAX_CACHE_LEN - prompt_total)
            .min(MAX_PATCHES_PER_CLAUSE)
            .min(adaptive_cap);

        let mut noise_host = [0.0f32; LATENT_DIM];
        let mut latents_acc = Vec::with_capacity(max_steps * LATENT_DIM);
        let mut total_emitted = 0usize;
        let mut cur_pos = prompt_total;

        for step in 0..max_steps {
            self.rng.fill_randn(&mut noise_host);
            self.dit.y_latent_f32.write_f32(0, &noise_host);

            if step > 0 {
                self.prepare_qwen_causal_mask_and_pos(cur_pos, 1);
            }

            let schedule = self
                .custom_schedule
                .as_ref()
                .unwrap_or(&model.flow.default_schedule_10);

            model.backend.with_batch(|enc| {
                if step == 0 {
                    enc.get_rows(
                        model.slice(model.embed_tokens),
                        model.embed_tokens.dtype,
                        QWEN_HIDDEN as i32,
                        model.embed_tokens.n_out,
                        BufferSlice::from(&self.ar.tok_ids_i32),
                        slen as i32,
                        BufferSlice::from(&self.ar.x_f32),
                    )?;
                    Self::encode_qwen_layers(&model, &self.ar, enc, plen, slen)?;
                } else {
                    enc.cast_contiguous(
                        BufferSlice::from(&self.ar.next_embed_f32),
                        GgmlDType::F32,
                        BufferSlice::new(&self.ar.x_f32, 0),
                        GgmlDType::F32,
                        QWEN_HIDDEN as i32,
                    )?;
                    Self::encode_qwen_layers(&model, &self.ar, enc, cur_pos, 1)?;
                }

                Self::encode_flow_and_aggregator(
                    &model,
                    schedule,
                    &self.dit,
                    &self.ar,
                    enc,
                    cfg_scale,
                )
            })?;

            if step > 0 {
                cur_pos += 1;
            }

            latents_acc.extend_from_slice(self.dit.y_latent_f32.as_f32_slice());
            let n_patches = step + 1;
            let stop_now = self.should_stop(step) || n_patches == max_steps;

            if stop_now {
                let tail_pcm = self.decode_latents_streaming_step(&latents_acc, n_patches, true)?;
                if !tail_pcm.is_empty() {
                    total_emitted += tail_pcm.len();
                    let keep_going =
                        on_chunk(&tail_pcm).map_err(|e| anyhow::anyhow!("TTS chunk sink error: {e}"))?;
                    if !keep_going {
                        return Ok((total_emitted, false));
                    }
                }
                break;
            } else if n_patches % chunk_every == 0 {
                let pcm_chunk = self.decode_latents_streaming_step(&latents_acc, n_patches, false)?;
                if !pcm_chunk.is_empty() {
                    total_emitted += pcm_chunk.len();
                    let keep_going =
                        on_chunk(&pcm_chunk).map_err(|e| anyhow::anyhow!("TTS chunk sink error: {e}"))?;
                    if !keep_going {
                        return Ok((total_emitted, false));
                    }
                }
            }
        }

        Ok((total_emitted, true))
    }

    pub fn synthesize_text(&mut self, text: &str) -> Result<Vec<f32>> {
        let rewritten = apply_pronunciations(text, &self.config.pronunciations);
        let fragments = split_long_text_if_needed(&rewritten, 240);
        if fragments.is_empty() {
            return Ok(Vec::new());
        }
        if fragments.len() == 1 {
            return self.synthesize_single_fragment_inner(fragments[0], None);
        }
        let mut full_pcm = Vec::new();
        for frag in fragments {
            let chunk = self.synthesize_single_fragment_inner(frag, None)?;
            full_pcm.extend_from_slice(&chunk);
        }
        Ok(full_pcm)
    }

    /// Streams 44.1 kHz PCM chunks out of causal SWA=64 AudioVAE + overlap-add ISTFT every
    /// `patches_per_chunk` patches (`4` patches = `320 ms` -> first `250 ms` chunk emitted in ~140 ms!).
    pub fn synthesize_text_streaming(
        &mut self,
        text: &str,
        patches_per_chunk: usize,
        on_chunk: &mut dyn FnMut(&[f32]) -> Result<bool, String>,
    ) -> Result<usize> {
        let rewritten = apply_pronunciations(text, &self.config.pronunciations);
        let fragments = split_long_text_if_needed(&rewritten, 240);
        let mut total = 0usize;
        for frag in fragments {
            let (emitted, cont) =
                self.synthesize_single_fragment_streaming(frag, patches_per_chunk, on_chunk)?;
            total += emitted;
            if !cont {
                break;
            }
        }
        Ok(total)
    }
}

#[cfg(target_os = "macos")]
impl TtsSynthesizer for Ming3TtsSynthesizer {
    fn sample_rate_hz(&self) -> u32 {
        MING_TTS_SAMPLE_RATE_HZ
    }

    fn synthesize_clause(&mut self, clause_text: &str) -> Result<Vec<f32>, String> {
        self.synthesize_text(clause_text)
            .map_err(|e| format!("Ming3TtsSynthesizer failed: {e:#}"))
    }

    fn synthesize_clause_streaming(
        &mut self,
        clause_text: &str,
        on_audio_chunk: &mut dyn FnMut(&[f32]) -> Result<bool, String>,
    ) -> Result<Vec<f32>, String> {
        if !self.config.streaming {
            let pcm = self.synthesize_clause(clause_text)?;
            if !pcm.is_empty() {
                let _ = on_audio_chunk(&pcm)?;
            }
            return Ok(pcm);
        }
        let mut full_pcm = Vec::new();
        self.synthesize_text_streaming(clause_text, 4, &mut |chunk| {
            full_pcm.extend_from_slice(chunk);
            on_audio_chunk(chunk)
        })
        .map_err(|e| format!("Ming3TtsSynthesizer streaming failed: {e:#}"))?;
        Ok(full_pcm)
    }
}

#[cfg(target_os = "macos")]
fn trim_trailing_quiet_tail_chunk(pcm: &mut Vec<f32>, sample_rate_hz: usize) {
    let win = sample_rate_hz / 20; // 50 ms
    let tail_keep = sample_rate_hz * 120 / 1000;
    if pcm.len() <= win + tail_keep {
        return;
    }
    let thresh = 1.0e-3f32;
    let mut last_voiced_end = 0usize;
    let mut pos = pcm.len();
    while pos >= win {
        let start = pos - win;
        let slice = &pcm[start..pos];
        let rms = (slice.iter().map(|&s| s * s).sum::<f32>() / (win as f32)).sqrt();
        if rms > thresh {
            last_voiced_end = pos;
            break;
        }
        if start == 0 {
            break;
        }
        pos = start;
    }
    if last_voiced_end > 0 {
        let target_len = (last_voiced_end + tail_keep).min(pcm.len());
        pcm.truncate(target_len);
    }
}

#[cfg(target_os = "macos")]
fn trim_trailing_quiet_frames(pcm: &mut Vec<f32>, sample_rate_hz: usize) {
    let win = sample_rate_hz / 20; // 50 ms frame (2205 samples @ 44.1 kHz)
    let tail_keep = sample_rate_hz * 120 / 1000; // retain natural 120 ms tail
    if pcm.len() <= win * 2 + tail_keep {
        return;
    }

    // Find peak RMS across 50ms frames to set a safe relative silence floor
    let mut peak_rms = 0.0f32;
    for chunk in pcm.chunks(win) {
        let ms = chunk.iter().map(|&s| s * s).sum::<f32>() / (chunk.len() as f32);
        peak_rms = peak_rms.max(ms.sqrt());
    }
    if peak_rms < 1e-3 {
        return;
    }
    let thresh = (peak_rms * 0.025).clamp(4e-4, 2.5e-3);

    let mut last_voiced_end = pcm.len();
    let mut pos = pcm.len();
    while pos > win {
        let start = pos - win;
        let slice = &pcm[start..pos];
        let rms = (slice.iter().map(|&s| s * s).sum::<f32>() / (win as f32)).sqrt();
        if rms > thresh {
            last_voiced_end = pos;
            break;
        }
        pos = start;
    }

    let target_len = (last_voiced_end + tail_keep).min(pcm.len());
    if target_len < pcm.len() {
        pcm.truncate(target_len);
    }
}

#[cfg(target_os = "macos")]
fn split_long_text_if_needed(text: &str, max_chars: usize) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed];
    }

    let mut out = Vec::new();
    let mut start_byte = 0usize;
    let mut cur_chars = 0usize;
    let mut last_punct_end: Option<usize> = None;
    let mut last_space_end: Option<usize> = None;

    for (b_idx, ch) in trimmed.char_indices() {
        let next_b = b_idx + ch.len_utf8();
        cur_chars += 1;
        if matches!(ch, '.' | '!' | '?' | ';' | ',' | '—' | '。' | '！' | '？') {
            last_punct_end = Some(next_b);
        } else if ch.is_whitespace() {
            last_space_end = Some(next_b);
        }

        if cur_chars >= max_chars {
            let cut = last_punct_end.or(last_space_end).unwrap_or(next_b);
            let seg = trimmed[start_byte..cut].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            start_byte = cut;
            cur_chars = trimmed[start_byte..next_b].chars().count();
            last_punct_end = None;
            last_space_end = None;
        }
    }

    if start_byte < trimmed.len() {
        let rem = trimmed[start_byte..].trim();
        if !rem.is_empty() {
            out.push(rem);
        }
    }
    out
}
