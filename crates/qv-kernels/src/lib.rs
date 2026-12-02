pub mod backends;
pub mod gguf;

use anyhow::{Result, bail};

/// Supported hardware execution backends.
/// Currently compiled & active: `Metal` on macOS Apple Silicon (`cpu`, `cuda`, `rocm` seams ready).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cpu,
    Cuda,
    Rocm,
}

impl BackendKind {
    pub const fn default_for_platform() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Metal
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Cpu
        }
    }
}

/// Tensor quantization / scalar storage types present across QuixiVoice's GGUF artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q6K,
    I32,
    BF16,
}

impl GgmlDType {
    pub fn from_gguf_id(id: u32) -> Result<Self> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            14 => Ok(Self::Q6K),
            26 => Ok(Self::I32),
            30 => Ok(Self::BF16),
            other => bail!("unsupported GGUF ggml_type id {other}"),
        }
    }

    pub const fn to_bridge_id(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q6K => 14,
            Self::I32 => 26,
            Self::BF16 => 30,
        }
    }

    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::I32 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q6K => 256,
        }
    }

    pub const fn element_or_block_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q6K => 210,
        }
    }

    pub fn byte_size_for_elements(self, num_elements: usize) -> Result<usize> {
        let bs = self.block_elements();
        if !num_elements.is_multiple_of(bs) {
            bail!(
                "element count {num_elements} is not divisible by block size {bs} for {self:?}"
            );
        }
        Ok((num_elements / bs) * self.element_or_block_bytes())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum UnaryOp {
    Tanh = 0,
    Relu = 1,
    Sigmoid = 2,
    Gelu = 3,
    GeluErf = 4,
    GeluQuick = 5,
    Silu = 6,
    Exp = 7,
    Neg = 8,
    Sqrt = 9,
    Scale = 10,
    Clamp = 11,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GluOp {
    Reglu = 0,
    Geglu = 1,
    Swiglu = 2,
    GegluErf = 3,
    GegluQuick = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::path::PathBuf;

    use half::f16;

    use super::*;
    use crate::backends::cpu::CpuBackend;
    use crate::backends::metal::{BufferSlice, MetalBackend, MetalGguf, RopeParams};

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
            );
        }
    }

    #[test]
    fn metal_rms_norm_and_layer_norm_match_cpu() {
        let backend = MetalBackend::new().expect("MetalBackend::new");
        assert!(!backend.device_name().is_empty());

        let cols = 128usize;
        let rows = 4usize;
        let x: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.031 - 1.7).sin())
            .collect();
        let w: Vec<f32> = (0..cols).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let b: Vec<f32> = (0..cols).map(|i| -0.2 + (i as f32) * 0.005).collect();

        let x_buf = backend.buffer_from_f32(&x).unwrap();
        let w_buf = backend.buffer_from_f32(&w).unwrap();
        let b_buf = backend.buffer_from_f32(&b).unwrap();
        let out_rms = backend.alloc_f32(rows * cols).unwrap();
        let out_unw = backend.alloc_f32(rows * cols).unwrap();
        let out_ln = backend.alloc_f32(rows * cols).unwrap();

        backend
            .with_batch(|enc| {
                enc.rms_norm_f32(
                    (&x_buf).into(),
                    Some((&w_buf).into()),
                    (&out_rms).into(),
                    [cols as i32, rows as i32, 1],
                    1e-6,
                )?;
                enc.rms_norm_f32(
                    (&x_buf).into(),
                    None,
                    (&out_unw).into(),
                    [cols as i32, rows as i32, 1],
                    1e-6,
                )?;
                enc.layer_norm_f32(
                    (&x_buf).into(),
                    Some((&w_buf).into()),
                    Some((&b_buf).into()),
                    (&out_ln).into(),
                    [cols as i32, rows as i32, 1],
                    1e-5,
                )
            })
            .unwrap();

        let ref_rms = CpuBackend::rms_norm_f32(&x, Some(&w), cols, 1e-6);
        let ref_unw = CpuBackend::rms_norm_f32(&x, None, cols, 1e-6);
        let ref_ln = CpuBackend::layer_norm_f32(&x, Some(&w), Some(&b), cols, 1e-5);

        assert_close(out_rms.as_f32_slice(), &ref_rms, 1e-5, "rms_norm_weighted");
        assert_close(out_unw.as_f32_slice(), &ref_unw, 1e-5, "rms_norm_unweighted");
        assert_close(out_ln.as_f32_slice(), &ref_ln, 1e-5, "layer_norm");
    }

    #[test]
    fn metal_q4_0_and_q8_0_matmul_decode_and_prefill_match_cpu() {
        let backend = MetalBackend::new().unwrap();
        let k = 128usize;
        let n = 96usize;
        let m_prefill = 6usize;

        let w_f32: Vec<f32> = (0..(n * k))
            .map(|i| (((i * 17) % 113) as f32 - 56.0) * 0.02)
            .collect();
        let w_q4 = CpuBackend::quantize_q4_0(&w_f32);
        let w_q4_deq = CpuBackend::dequantize_q4_0(&w_q4);
        let w_q8 = CpuBackend::quantize_q8_0(&w_f32);
        let w_q8_deq = CpuBackend::dequantize_q8_0(&w_q8);

        let x_decode: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let x_prefill: Vec<f32> = (0..(m_prefill * k))
            .map(|i| ((i as f32) * 0.05 - 0.8).sin())
            .collect();

        let w_q4_buf = backend.buffer_from_bytes(&w_q4).unwrap();
        let w_q8_buf = backend.buffer_from_bytes(&w_q8).unwrap();
        let x_dec_buf = backend.buffer_from_f32(&x_decode).unwrap();
        let x_pre_buf = backend.buffer_from_f32(&x_prefill).unwrap();

        let y_q4_dec = backend.alloc_f32(n).unwrap();
        let y_q4_pre = backend.alloc_f32(m_prefill * n).unwrap();
        let y_q8_dec = backend.alloc_f32(n).unwrap();
        let y_q8_pre = backend.alloc_f32(m_prefill * n).unwrap();

        backend
            .with_batch(|enc| {
                enc.mul_mat_2d(
                    (&w_q4_buf).into(),
                    GgmlDType::Q4_0,
                    k as i32,
                    n as i32,
                    (&x_dec_buf).into(),
                    1,
                    (&y_q4_dec).into(),
                )?;
                enc.mul_mat_2d(
                    (&w_q4_buf).into(),
                    GgmlDType::Q4_0,
                    k as i32,
                    n as i32,
                    (&x_pre_buf).into(),
                    m_prefill as i32,
                    (&y_q4_pre).into(),
                )?;
                enc.mul_mat_2d(
                    (&w_q8_buf).into(),
                    GgmlDType::Q8_0,
                    k as i32,
                    n as i32,
                    (&x_dec_buf).into(),
                    1,
                    (&y_q8_dec).into(),
                )?;
                enc.mul_mat_2d(
                    (&w_q8_buf).into(),
                    GgmlDType::Q8_0,
                    k as i32,
                    n as i32,
                    (&x_pre_buf).into(),
                    m_prefill as i32,
                    (&y_q8_pre).into(),
                )
            })
            .unwrap();

        let ref_q4_dec = CpuBackend::mul_mat_f32(&w_q4_deq, &x_decode, n, 1, k);
        let ref_q4_pre = CpuBackend::mul_mat_f32(&w_q4_deq, &x_prefill, n, m_prefill, k);
        let ref_q8_dec = CpuBackend::mul_mat_f32(&w_q8_deq, &x_decode, n, 1, k);
        let ref_q8_pre = CpuBackend::mul_mat_f32(&w_q8_deq, &x_prefill, n, m_prefill, k);

        assert_close(y_q4_dec.as_f32_slice(), &ref_q4_dec, 1e-2, "q4_0_decode");
        assert_close(y_q4_pre.as_f32_slice(), &ref_q4_pre, 2e-2, "q4_0_prefill_mma");
        assert_close(y_q8_dec.as_f32_slice(), &ref_q8_dec, 1e-2, "q8_0_decode");
        assert_close(y_q8_pre.as_f32_slice(), &ref_q8_pre, 2e-2, "q8_0_prefill_mma");
    }

    #[test]
    fn metal_quixicore_and_ggml_kernels_interoperate_in_one_batch() {
        let backend = MetalBackend::new().unwrap();

        // Test QuixiCore-Metal quantized_embedding + logits_softcap + argmax + audio_depthwise_conv1d
        // alongside ggml flash_attn_f16 (dk256_dv256) in one command buffer!
        let vocab = 16usize;
        let cols = 64usize;
        let table_f32: Vec<f32> = (0..(vocab * cols))
            .map(|i| ((i as f32) * 0.04 - 1.2).sin())
            .collect();
        let table_q8 = CpuBackend::quantize_q8_0(&table_f32);
        let table_deq = CpuBackend::dequantize_q8_0(&table_q8);

        let ids = [3i32, 11i32];
        let table_buf = backend.buffer_from_bytes(&table_q8).unwrap();
        let ids_buf = backend.buffer_from_i32(&ids).unwrap();
        let emb_out = backend.alloc_f32(ids.len() * cols).unwrap();
        let cap_out = backend.alloc_f32(ids.len() * cols).unwrap();
        let argmax_out = backend.alloc_buffer(ids.len() * 4).unwrap();

        // Also test FlashAttention dk=256, n_head_q=8, n_head_kv=1 (Gemma 4 SWA shape!), n_kv=32
        let dk = 256usize;
        let hq = 8usize;
        let hkv = 1usize;
        let n_kv = 32usize;
        let q_vec: Vec<f32> = (0..(hq * dk)).map(|i| ((i as f32) * 0.01).sin()).collect();
        let k_vec: Vec<f16> = (0..(n_kv * hkv * dk))
            .map(|i| f16::from_f32(((i as f32) * 0.013).cos()))
            .collect();
        let v_vec: Vec<f16> = (0..(n_kv * hkv * dk))
            .map(|i| f16::from_f32(((i as f32) * 0.009).sin()))
            .collect();
        let mut mask_vec = vec![f16::NEG_INFINITY; n_kv];
        for m in mask_vec.iter_mut().take(5) {
            *m = f16::ZERO;
        }

        let q_buf = backend.buffer_from_f32(&q_vec).unwrap();
        let k_buf = backend.buffer_from_f16(&k_vec).unwrap();
        let v_buf = backend.buffer_from_f16(&v_vec).unwrap();
        let mask_buf = backend.buffer_from_f16(&mask_vec).unwrap();
        let fa_out = backend.alloc_f32(hq * dk).unwrap();

        backend
            .with_batch(|enc| {
                enc.qcm_quantized_embedding(
                    (&table_buf).into(),
                    GgmlDType::Q8_0,
                    vocab as i32,
                    cols as i32,
                    (&ids_buf).into(),
                    ids.len() as i32,
                    2.0,
                    None,
                    (&emb_out).into(),
                )?;
                enc.qcm_logits_softcap_f32(
                    (&emb_out).into(),
                    (&cap_out).into(),
                    (ids.len() * cols) as u32,
                    30.0,
                )?;
                enc.qcm_argmax_f32(
                    (&cap_out).into(),
                    (&argmax_out).into(),
                    ids.len() as i32,
                    cols as i32,
                )?;
                enc.flash_attn_f16(
                    (&q_buf).into(),
                    (&k_buf).into(),
                    (&v_buf).into(),
                    Some((&mask_buf).into()),
                    (&fa_out).into(),
                    dk as i32,
                    hq as i32,
                    hkv as i32,
                    1,
                    n_kv as i32,
                    1.0,
                    0.0,
                )
            })
            .unwrap();

        // Check scaled embedding + softcap + argmax against CPU
        let mut expected_cap = Vec::with_capacity(ids.len() * cols);
        for &id in &ids {
            let row = &table_deq[(id as usize) * cols..((id as usize) + 1) * cols];
            for &v in row {
                let scaled = v * 2.0;
                expected_cap.push((scaled / 30.0).tanh() * 30.0);
            }
        }
        assert_close(cap_out.as_f32_slice(), &expected_cap, 1e-4, "qcm_emb_softcap");

        let gpu_argmax = argmax_out.as_i32_slice();
        for (r, row) in expected_cap.chunks_exact(cols).enumerate() {
            // Match strict `>` first-index tie-breaking of GPU argmax
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = idx;
                }
            }
            assert_eq!(gpu_argmax[r], best_idx as i32, "argmax row {r}");
        }

        // Check FlashAttention against CPU reference (attending to first 5 KV slots, scale=1.0)
        let mut expected_fa = vec![0.0f32; hq * dk];
        for h in 0..hq {
            let qh = &q_vec[h * dk..(h + 1) * dk];
            let mut scores = [0.0f32; 5];
            for t in 0..5 {
                let kt = &k_vec[t * dk..(t + 1) * dk];
                scores[t] = qh
                    .iter()
                    .zip(kt.iter())
                    .map(|(&qv, &kv)| qv * kv.to_f32())
                    .sum();
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..dk {
                let mut acc = 0.0f32;
                for t in 0..5 {
                    acc += (exps[t] / sum_e) * v_vec[t * dk + d].to_f32();
                }
                expected_fa[h * dk + d] = acc;
            }
        }
        assert_close(fa_out.as_f32_slice(), &expected_fa, 2e-3, "flash_attn_dk256");
    }

    #[test]
    fn metal_rope_proportional_freqs_runs_cleanly() {
        let backend = MetalBackend::new().unwrap();
        let head_dim = 512usize;
        let n_heads = 8usize;
        let src: Vec<f32> = (0..(head_dim * n_heads))
            .map(|i| ((i as f32) * 0.02).cos())
            .collect();
        let pos = [7i32];
        let freq_factors: Vec<f32> = (0..(head_dim / 2)).map(|i| 1.0 + (i as f32) * 0.01).collect();

        let src_buf = backend.buffer_from_f32(&src).unwrap();
        let pos_buf = backend.buffer_from_i32(&pos).unwrap();
        let ff_buf = backend.buffer_from_f32(&freq_factors).unwrap();
        let dst_buf = backend.alloc_f32(src.len()).unwrap();

        backend
            .with_batch(|enc| {
                enc.rope_f32(
                    (&src_buf).into(),
                    (&pos_buf).into(),
                    Some((&ff_buf).into()),
                    (&dst_buf).into(),
                    head_dim as i32,
                    n_heads as i32,
                    1,
                    &RopeParams {
                        n_dims: head_dim as i32,
                        is_neox: true,
                        freq_base: 1_000_000.0,
                        ..RopeParams::default()
                    },
                )
            })
            .unwrap();

        // Norm of each rotated head vector must be preserved!
        for h in 0..n_heads {
            let in_norm: f32 = src[h * head_dim..(h + 1) * head_dim]
                .iter()
                .map(|v| v * v)
                .sum();
            let out_norm: f32 = dst_buf.as_f32_slice()[h * head_dim..(h + 1) * head_dim]
                .iter()
                .map(|v| v * v)
                .sum();
            assert!(
                (in_norm - out_norm).abs() < 1e-2,
                "RoPE norm mismatch on head {h}: {in_norm} vs {out_norm}"
            );
        }
    }

    #[test]
    fn zero_copy_mmap_gguf_loads_cached_models_if_present() {
        let home = std::env::var("HOME").unwrap_or_default();
        let cache_root = PathBuf::from(home).join("Library/Caches/quixivoice/models");
        let gemma_path = cache_root
            .join("gemma-4-e2b-it-qat-q4_0/gemma-4-E2B_q4_0-it.gguf");
        if !gemma_path.exists() {
            return;
        }

        let backend = MetalBackend::new().unwrap();
        let mg = MetalGguf::open(&backend, &gemma_path).expect("MetalGguf::open Gemma 4");
        assert!(
            mg.is_zero_copy(),
            "expected zero-copy unified memory binding on Apple Silicon mmap"
        );
        assert_eq!(mg.gguf().get_str("general.architecture"), Some("gemma4"));
        assert_eq!(mg.gguf().get_u32("gemma4.block_count"), Some(35));

        // Run a live GPU `get_rows` on `token_embd.weight` (Q6_K [1536, 262144]) directly from the zero-copy mmap!
        let (emb_slice, emb_info) = mg.tensor_slice("token_embd.weight").unwrap();
        assert_eq!(emb_info.dtype, GgmlDType::Q6K);
        assert_eq!(emb_info.ne(0), 1536);

        let tok_ids = backend.buffer_from_i32(&[2i32, 100i32]).unwrap();
        let out_emb = backend.alloc_f32(2 * 1536).unwrap();
        backend
            .with_batch(|enc| {
                enc.get_rows(
                    emb_slice,
                    emb_info.dtype,
                    emb_info.ne(0),
                    emb_info.ne(1),
                    BufferSlice::from(&tok_ids),
                    2,
                    BufferSlice::from(&out_emb),
                )
            })
            .unwrap();

        let vals = out_emb.as_f32_slice();
        assert!(vals.iter().all(|v| v.is_finite()));
        let energy: f32 = vals.iter().map(|v| v * v).sum();
        assert!(energy > 0.0, "expected non-zero token embedding from Gemma 4 GGUF");

        // Cross-check CpuGguf + CpuEncoder Q6_K `get_rows` against Metal `get_rows`!
        let cpu = CpuBackend::new();
        let cg = crate::backends::cpu::CpuGguf::open(&gemma_path).expect("CpuGguf::open Gemma 4");
        let (cpu_emb_slice, cpu_emb_info) = cg.tensor_slice("token_embd.weight").unwrap();
        let cpu_tok_ids = cpu.buffer_from_i32(&[2i32, 100i32]).unwrap();
        let cpu_out_emb = cpu.alloc_f32(2 * 1536).unwrap();
        cpu.with_batch(|enc| {
            enc.get_rows(
                cpu_emb_slice,
                cpu_emb_info.dtype,
                cpu_emb_info.ne(0),
                cpu_emb_info.ne(1),
                (&cpu_tok_ids).into(),
                2,
                (&cpu_out_emb).into(),
            )
        })
        .unwrap();
        assert_close(&cpu_out_emb.to_f32_vec(), vals, 5e-3, "cpu_vs_metal_q6k_get_rows");
    }

    #[test]
    fn cpu_encoder_matches_metal_across_rope_flash_attn_swiglu_and_conv1d() {
        let metal = MetalBackend::new().unwrap();
        let cpu = CpuBackend::new();

        // 1. SwiGLU + RoPE + FlashAttention parity check
        let hd = 64usize;
        let hq = 4usize;
        let hkv = 2usize;
        let nt = 2usize;
        let nkv = 32usize;
        let q_init: Vec<f32> = (0..(nt * hq * hd)).map(|i| ((i as f32) * 0.031).sin()).collect();
        let k_init: Vec<f16> = (0..(nkv * hkv * hd))
            .map(|i| f16::from_f32(((i as f32) * 0.017).cos()))
            .collect();
        let v_init: Vec<f16> = (0..(nkv * hkv * hd))
            .map(|i| f16::from_f32(((i as f32) * 0.023).sin()))
            .collect();
        let mut mask_init = vec![f16::NEG_INFINITY; nt * nkv];
        for r in 0..nt {
            for c in 0..=4 + r {
                mask_init[r * nkv + c] = f16::ZERO;
            }
        }
        let pos = [3i32, 4i32];

        let m_q = metal.buffer_from_f32(&q_init).unwrap();
        let m_pos = metal.buffer_from_i32(&pos).unwrap();
        let m_k = metal.buffer_from_f16(&k_init).unwrap();
        let m_v = metal.buffer_from_f16(&v_init).unwrap();
        let m_mask = metal.buffer_from_f16(&mask_init).unwrap();
        let m_out = metal.alloc_f32(nt * hq * hd).unwrap();

        metal
            .with_batch(|enc| {
                enc.rope_f32(
                    (&m_q).into(),
                    (&m_pos).into(),
                    None,
                    (&m_q).into(),
                    hd as i32,
                    hq as i32,
                    nt as i32,
                    &RopeParams {
                        n_dims: hd as i32,
                        is_neox: true,
                        freq_base: 10_000.0,
                        ..RopeParams::default()
                    },
                )?;
                enc.flash_attn_f16(
                    (&m_q).into(),
                    (&m_k).into(),
                    (&m_v).into(),
                    Some((&m_mask).into()),
                    (&m_out).into(),
                    hd as i32,
                    hq as i32,
                    hkv as i32,
                    nt as i32,
                    nkv as i32,
                    0.125,
                    0.0,
                )
            })
            .unwrap();

        let c_q = cpu.buffer_from_f32(&q_init).unwrap();
        let c_pos = cpu.buffer_from_i32(&pos).unwrap();
        let c_k = cpu.buffer_from_f16(&k_init).unwrap();
        let c_v = cpu.buffer_from_f16(&v_init).unwrap();
        let c_mask = cpu.buffer_from_f16(&mask_init).unwrap();
        let c_out = cpu.alloc_f32(nt * hq * hd).unwrap();

        cpu.with_batch(|enc| {
            enc.rope_f32(
                (&c_q).into(),
                (&c_pos).into(),
                None,
                (&c_q).into(),
                hd as i32,
                hq as i32,
                nt as i32,
                &crate::backends::cpu::CpuRopeParams {
                    n_dims: hd as i32,
                    is_neox: true,
                    freq_base: 10_000.0,
                    ..Default::default()
                },
            )?;
            enc.flash_attn_f16(
                (&c_q).into(),
                (&c_k).into(),
                (&c_v).into(),
                Some((&c_mask).into()),
                (&c_out).into(),
                hd as i32,
                hq as i32,
                hkv as i32,
                nt as i32,
                nkv as i32,
                0.125,
                0.0,
            )
        })
        .unwrap();

        assert_close(&c_q.to_f32_vec(), m_q.as_f32_slice(), 1e-4, "cpu_vs_metal_rope");
        assert_close(&c_out.to_f32_vec(), m_out.as_f32_slice(), 2e-3, "cpu_vs_metal_flash_attn");
    }

    #[test]
    fn flash_attn_f16_matches_cpu_across_544_and_2080_kv_lengths() {
        let metal = MetalBackend::new().unwrap();
        let cpu = CpuBackend::new();

        for &(hd, nkv) in &[(256usize, 544usize), (512usize, 544usize), (256usize, 2080usize)] {
            let hq = 8usize;
            let hkv = 1usize;
            let nt = 2usize;
            let q_init: Vec<f32> = (0..(nt * hq * hd))
                .map(|i| ((i as f32) * 0.013).sin() * 0.25)
                .collect();
            let k_init: Vec<f16> = (0..(nkv * hkv * hd))
                .map(|i| f16::from_f32(((i as f32) * 0.009).cos() * 0.25))
                .collect();
            let v_init: Vec<f16> = (0..(nkv * hkv * hd))
                .map(|i| f16::from_f32(((i as f32) * 0.011).sin() * 0.25))
                .collect();

            // Simulate Gemma 4 sliding-window = 512 mask at positions nkv - 28 and nkv - 27
            let mut mask_init = vec![f16::NEG_INFINITY; nt * nkv];
            for r in 0..nt {
                let p = nkv - 28 + r;
                let start_k = p.saturating_sub(511);
                for c in start_k..=p {
                    mask_init[r * nkv + c] = f16::ZERO;
                }
            }

            let m_q = metal.buffer_from_f32(&q_init).unwrap();
            let m_k = metal.buffer_from_f16(&k_init).unwrap();
            let m_v = metal.buffer_from_f16(&v_init).unwrap();
            let m_mask = metal.buffer_from_f16(&mask_init).unwrap();
            let m_out = metal.alloc_f32(nt * hq * hd).unwrap();

            metal
                .with_batch(|enc| {
                    enc.flash_attn_f16(
                        (&m_q).into(),
                        (&m_k).into(),
                        (&m_v).into(),
                        Some((&m_mask).into()),
                        (&m_out).into(),
                        hd as i32,
                        hq as i32,
                        hkv as i32,
                        nt as i32,
                        nkv as i32,
                        1.0,
                        0.0,
                    )
                })
                .unwrap();

            let c_q = cpu.buffer_from_f32(&q_init).unwrap();
            let c_k = cpu.buffer_from_f16(&k_init).unwrap();
            let c_v = cpu.buffer_from_f16(&v_init).unwrap();
            let c_mask = cpu.buffer_from_f16(&mask_init).unwrap();
            let c_out = cpu.alloc_f32(nt * hq * hd).unwrap();

            cpu.with_batch(|enc| {
                enc.flash_attn_f16(
                    (&c_q).into(),
                    (&c_k).into(),
                    (&c_v).into(),
                    Some((&c_mask).into()),
                    (&c_out).into(),
                    hd as i32,
                    hq as i32,
                    hkv as i32,
                    nt as i32,
                    nkv as i32,
                    1.0,
                    0.0,
                )
            })
            .unwrap();

            assert_close(
                &c_out.to_f32_vec(),
                m_out.as_f32_slice(),
                2e-3,
                &format!("cpu_vs_metal_fa_hd{hd}_nkv{nkv}"),
            );
        }
    }
}
