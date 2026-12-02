use std::path::Path;
use std::sync::{Arc, RwLock};

use anyhow::{Result, bail};
use half::{bf16, f16};

use crate::gguf::{GgufFile, GgufTensorInfo};
use crate::{BinOp, GgmlDType, GluOp, UnaryOp};

pub const BACKEND_ID: &str = "cpu";

pub const fn is_compiled() -> bool {
    true
}

#[derive(Debug, Clone)]
pub struct CpuRopeParams {
    pub n_dims: i32,
    pub is_neox: bool,
    pub n_ctx_orig: i32,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Default for CpuRopeParams {
    fn default() -> Self {
        Self {
            n_dims: 128,
            is_neox: true,
            n_ctx_orig: 8192,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

enum CpuStorage {
    Owned(RwLock<Vec<u8>>),
    Mmap(Arc<GgufFile>),
}

/// Safe, zero-`unsafe` host buffer backing [`CpuBackend`] and [`CpuGguf`].
#[derive(Clone)]
pub struct CpuBuffer {
    storage: Arc<CpuStorage>,
    byte_len: usize,
}

impl CpuBuffer {
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn with_bytes<R>(&self, byte_offset: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("CpuBuffer slice overflow"))?;
        if end > self.byte_len {
            bail!(
                "CpuBuffer read out of bounds: [{}..{}] > {}",
                byte_offset,
                end,
                self.byte_len
            );
        }
        match self.storage.as_ref() {
            CpuStorage::Owned(lock) => {
                let guard = lock.read().unwrap();
                Ok(f(&guard[byte_offset..end]))
            }
            CpuStorage::Mmap(gguf) => Ok(f(&gguf.mmap_bytes()[byte_offset..end])),
        }
    }

    pub fn write_bytes(&self, byte_offset: usize, src: &[u8]) -> Result<()> {
        let end = byte_offset
            .checked_add(src.len())
            .ok_or_else(|| anyhow::anyhow!("CpuBuffer write overflow"))?;
        if end > self.byte_len {
            bail!(
                "CpuBuffer write out of bounds: [{}..{}] > {}",
                byte_offset,
                end,
                self.byte_len
            );
        }
        match self.storage.as_ref() {
            CpuStorage::Owned(lock) => {
                let mut guard = lock.write().unwrap();
                guard[byte_offset..end].copy_from_slice(src);
                Ok(())
            }
            CpuStorage::Mmap(_) => bail!("cannot write into read-only mmap CpuBuffer"),
        }
    }

    pub fn write_f32(&self, offset_elems: usize, src: &[f32]) -> Result<()> {
        let mut bytes = Vec::with_capacity(src.len() * 4);
        for &v in src {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(offset_elems * 4, &bytes)
    }

    pub fn write_f16(&self, offset_elems: usize, src: &[f16]) -> Result<()> {
        let mut bytes = Vec::with_capacity(src.len() * 2);
        for &v in src {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(offset_elems * 2, &bytes)
    }

    pub fn write_i32(&self, offset_elems: usize, src: &[i32]) -> Result<()> {
        let mut bytes = Vec::with_capacity(src.len() * 4);
        for &v in src {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(offset_elems * 4, &bytes)
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        let n = self.byte_len / 4;
        self.with_bytes(0, n * 4, decode_f32_le).unwrap_or_default()
    }

    pub fn to_i32_vec(&self) -> Vec<i32> {
        let n = self.byte_len / 4;
        self.with_bytes(0, n * 4, decode_i32_le).unwrap_or_default()
    }
}

#[derive(Clone, Copy)]
pub struct CpuBufferSlice<'a> {
    pub buf: &'a CpuBuffer,
    pub byte_offset: usize,
}

impl<'a> CpuBufferSlice<'a> {
    pub const fn new(buf: &'a CpuBuffer, byte_offset: usize) -> Self {
        Self { buf, byte_offset }
    }

    fn read_f32(&self, elems: usize) -> Result<Vec<f32>> {
        self.buf
            .with_bytes(self.byte_offset, elems * 4, decode_f32_le)
    }

    fn read_f16(&self, elems: usize) -> Result<Vec<f16>> {
        self.buf
            .with_bytes(self.byte_offset, elems * 2, decode_f16_le)
    }

    fn read_i32(&self, elems: usize) -> Result<Vec<i32>> {
        self.buf
            .with_bytes(self.byte_offset, elems * 4, decode_i32_le)
    }

    fn write_f32(&self, vals: &[f32]) -> Result<()> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.buf.write_bytes(self.byte_offset, &raw)
    }

    fn write_i32(&self, vals: &[i32]) -> Result<()> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.buf.write_bytes(self.byte_offset, &raw)
    }
}

impl<'a> From<&'a CpuBuffer> for CpuBufferSlice<'a> {
    fn from(buf: &'a CpuBuffer) -> Self {
        Self {
            buf,
            byte_offset: 0,
        }
    }
}

/// Zero-copy GGUF wrapper backed directly by [`GgufFile`]'s read-only memory map.
pub struct CpuGguf {
    gguf: Arc<GgufFile>,
    mmap_buf: CpuBuffer,
}

impl CpuGguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        let byte_len = gguf.mmap_bytes().len();
        let mmap_buf = CpuBuffer {
            storage: Arc::new(CpuStorage::Mmap(Arc::clone(&gguf))),
            byte_len,
        };
        Ok(Self { gguf, mmap_buf })
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn is_zero_copy(&self) -> bool {
        true
    }

    pub fn slice_at(&self, file_offset: usize) -> CpuBufferSlice<'_> {
        CpuBufferSlice::new(&self.mmap_buf, file_offset)
    }

    pub fn tensor_slice(&self, name: &str) -> Result<(CpuBufferSlice<'_>, &GgufTensorInfo)> {
        let info = self.gguf.require_tensor(name)?;
        Ok((self.slice_at(info.file_offset), info))
    }
}

/// Portable, self-contained CPU compute backend mirroring [`crate::backends::metal::MetalBackend`]'s
/// full operator surface (quantized GEMM/GEMV, RoPE, FlashAttention, SwiGLU/GeGLU, Conv1D/2D, audio ops).
#[derive(Clone)]
pub struct CpuBackend {
    threads: usize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self { threads }
    }

    pub fn device_name(&self) -> String {
        format!("Portable Rust CPU Backend ({} threads)", self.threads)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn alloc_buffer(&self, byte_len: usize) -> Result<CpuBuffer> {
        Ok(CpuBuffer {
            storage: Arc::new(CpuStorage::Owned(RwLock::new(vec![0u8; byte_len]))),
            byte_len,
        })
    }

    pub fn alloc_f32(&self, elems: usize) -> Result<CpuBuffer> {
        self.alloc_buffer(elems * 4)
    }

    pub fn alloc_f16(&self, elems: usize) -> Result<CpuBuffer> {
        self.alloc_buffer(elems * 2)
    }

    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<CpuBuffer> {
        Ok(CpuBuffer {
            storage: Arc::new(CpuStorage::Owned(RwLock::new(bytes.to_vec()))),
            byte_len: bytes.len(),
        })
    }

    pub fn buffer_from_f32(&self, data: &[f32]) -> Result<CpuBuffer> {
        let buf = self.alloc_f32(data.len())?;
        buf.write_f32(0, data)?;
        Ok(buf)
    }

    pub fn buffer_from_f16(&self, data: &[f16]) -> Result<CpuBuffer> {
        let buf = self.alloc_f16(data.len())?;
        buf.write_f16(0, data)?;
        Ok(buf)
    }

    pub fn buffer_from_i32(&self, data: &[i32]) -> Result<CpuBuffer> {
        let buf = self.alloc_buffer(data.len() * 4)?;
        buf.write_i32(0, data)?;
        Ok(buf)
    }

    pub fn with_batch<T>(&self, f: impl FnOnce(&mut CpuEncoder) -> Result<T>) -> Result<T> {
        let mut enc = CpuEncoder {
            threads: self.threads,
        };
        f(&mut enc)
    }

    pub fn rms_norm_f32(x: &[f32], weight: Option<&[f32]>, cols: usize, eps: f32) -> Vec<f32> {
        assert_eq!(x.len() % cols, 0);
        let mut out = vec![0.0f32; x.len()];
        for (row_in, row_out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
            let mean_sq = row_in.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
            let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
            if let Some(w) = weight {
                for ((o, &xi), &wi) in row_out.iter_mut().zip(row_in.iter()).zip(w.iter()) {
                    *o = xi * inv_rms * wi;
                }
            } else {
                for (o, &xi) in row_out.iter_mut().zip(row_in.iter()) {
                    *o = xi * inv_rms;
                }
            }
        }
        out
    }

    pub fn layer_norm_f32(
        x: &[f32],
        weight: Option<&[f32]>,
        bias: Option<&[f32]>,
        cols: usize,
        eps: f32,
    ) -> Vec<f32> {
        assert_eq!(x.len() % cols, 0);
        let mut out = vec![0.0f32; x.len()];
        for (row_in, row_out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
            let mean = row_in.iter().sum::<f32>() / (cols as f32);
            let var = row_in
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (cols as f32);
            let inv_std = 1.0f32 / (var + eps).sqrt();
            for c in 0..cols {
                let mut v = (row_in[c] - mean) * inv_std;
                if let Some(w) = weight {
                    v *= w[c];
                }
                if let Some(b) = bias {
                    v += b[c];
                }
                row_out[c] = v;
            }
        }
        out
    }

    /// Packs `f32` values (length divisible by 32) into GGUF `block_q4_0` (18 bytes per 32 values).
    pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
        assert_eq!(src.len() % 32, 0);
        let mut out = Vec::with_capacity((src.len() / 32) * 18);
        for blk in src.chunks_exact(32) {
            let mut amax = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in blk {
                if v.abs() > amax {
                    amax = v.abs();
                    max_v = v;
                }
            }
            let d = max_v / -8.0f32;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let d_f16 = f16::from_f32(d);
            out.extend_from_slice(&d_f16.to_le_bytes());
            for j in 0..16 {
                let x0 = (blk[j] * id + 8.5f32).floor().clamp(0.0, 15.0) as u8;
                let x1 = (blk[j + 16] * id + 8.5f32).floor().clamp(0.0, 15.0) as u8;
                out.push(x0 | (x1 << 4));
            }
        }
        out
    }

    pub fn dequantize_q4_0(blocks: &[u8]) -> Vec<f32> {
        assert_eq!(blocks.len() % 18, 0);
        let mut out = vec![0.0f32; (blocks.len() / 18) * 32];
        for (blk, dst) in blocks.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for j in 0..16 {
                let byte = blk[2 + j];
                let lo = (byte & 0x0F) as i32 - 8;
                let hi = (byte >> 4) as i32 - 8;
                dst[j] = (lo as f32) * d;
                dst[j + 16] = (hi as f32) * d;
            }
        }
        out
    }

    /// Packs `f32` values (length divisible by 32) into GGUF `block_q8_0` (34 bytes per 32 values).
    pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
        assert_eq!(src.len() % 32, 0);
        let mut out = Vec::with_capacity((src.len() / 32) * 34);
        for blk in src.chunks_exact(32) {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0f32;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let d_f16 = f16::from_f32(d);
            out.extend_from_slice(&d_f16.to_le_bytes());
            for &v in blk {
                let q = (v * id).round().clamp(-128.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    pub fn dequantize_q8_0(blocks: &[u8]) -> Vec<f32> {
        assert_eq!(blocks.len() % 34, 0);
        let mut out = vec![0.0f32; (blocks.len() / 34) * 32];
        for (blk, dst) in blocks.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for j in 0..32 {
                let q = blk[2 + j] as i8;
                dst[j] = (q as f32) * d;
            }
        }
        out
    }

    /// Dequantizes GGUF `block_q6_K` (`210` bytes per `256` elements) matching `llama.cpp` `dequantize_row_q6_K`.
    pub fn dequantize_q6_k(blocks: &[u8]) -> Vec<f32> {
        assert_eq!(blocks.len() % 210, 0);
        let mut out = vec![0.0f32; (blocks.len() / 210) * 256];
        for (blk, dst) in blocks.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
            let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
            for half_idx in 0..2 {
                let ql = &blk[half_idx * 64..(half_idx + 1) * 64];
                let qh = &blk[128 + half_idx * 32..128 + (half_idx + 1) * 32];
                let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
                let y = &mut dst[half_idx * 128..(half_idx + 1) * 128];

                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;

                    y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                    y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                    y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                    y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                }
            }
        }
        out
    }

    /// Dequantizes any supported GGUF dtype payload into `f32`.
    pub fn dequantize_bytes(raw: &[u8], dtype: GgmlDType) -> Result<Vec<f32>> {
        match dtype {
            GgmlDType::F32 => Ok(decode_f32_le(raw)),
            GgmlDType::F16 => Ok(decode_f16_le(raw).into_iter().map(f16::to_f32).collect()),
            GgmlDType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            GgmlDType::Q4_0 => Ok(Self::dequantize_q4_0(raw)),
            GgmlDType::Q8_0 => Ok(Self::dequantize_q8_0(raw)),
            GgmlDType::Q6K => Ok(Self::dequantize_q6_k(raw)),
            GgmlDType::I32 => bail!("cannot dequantize I32 tensor as floating-point weights"),
        }
    }

    /// Reference `mul_mat`: `weights` is `[N, K]` row-major (`ne00=K, ne01=N`),
    /// `input` is `[M, K]` row-major (`ne10=K, ne11=M`), returns `[M, N]` row-major (`ne0=N, ne1=M`).
    pub fn mul_mat_f32(
        weights_nk: &[f32],
        input_mk: &[f32],
        n: usize,
        m: usize,
        k: usize,
    ) -> Vec<f32> {
        assert_eq!(weights_nk.len(), n * k);
        assert_eq!(input_mk.len(), m * k);
        let mut out = vec![0.0f32; m * n];
        for mi in 0..m {
            let x_row = &input_mk[mi * k..(mi + 1) * k];
            for ni in 0..n {
                let w_row = &weights_nk[ni * k..(ni + 1) * k];
                let sum: f32 = w_row.iter().zip(x_row.iter()).map(|(a, b)| a * b).sum();
                out[mi * n + ni] = sum;
            }
        }
        out
    }
}

/// Command-batch encoder for [`CpuBackend`], mirroring [`crate::backends::metal::MetalEncoder`].
pub struct CpuEncoder {
    #[allow(dead_code)]
    threads: usize,
}

#[allow(clippy::too_many_arguments)]
impl CpuEncoder {
    pub fn get_rows(
        &mut self,
        weight: CpuBufferSlice<'_>,
        weight_dtype: GgmlDType,
        cols: i32,
        vocab_rows: i32,
        token_ids_i32: CpuBufferSlice<'_>,
        n_tokens: i32,
        dst_f32: CpuBufferSlice<'_>,
    ) -> Result<()> {
        let cols = cols as usize;
        let vocab_rows = vocab_rows as usize;
        let n_tokens = n_tokens as usize;
        let row_bytes = weight_dtype.byte_size_for_elements(cols)?;
        let ids = token_ids_i32.read_i32(n_tokens)?;

        let mut out = Vec::with_capacity(n_tokens * cols);
        weight
            .buf
            .with_bytes(weight.byte_offset, vocab_rows * row_bytes, |table| -> Result<()> {
                for &id in &ids {
                    if id < 0 || (id as usize) >= vocab_rows {
                        bail!("CpuEncoder::get_rows token id {id} out of range 0..{vocab_rows}");
                    }
                    let start = (id as usize) * row_bytes;
                    let row_f32 = CpuBackend::dequantize_bytes(&table[start..start + row_bytes], weight_dtype)?;
                    out.extend_from_slice(&row_f32);
                }
                Ok(())
            })??;
        dst_f32.write_f32(&out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_quantized_embedding(
        &mut self,
        table: CpuBufferSlice<'_>,
        table_dtype: GgmlDType,
        vocab_rows: i32,
        cols: i32,
        ids_i32: CpuBufferSlice<'_>,
        n_tokens: i32,
        scale: f32,
        residual_add: Option<CpuBufferSlice<'_>>,
        out_f32: CpuBufferSlice<'_>,
    ) -> Result<()> {
        self.get_rows(table, table_dtype, cols, vocab_rows, ids_i32, n_tokens, out_f32)?;
        let total = (n_tokens as usize) * (cols as usize);
        let mut vals = out_f32.read_f32(total)?;
        if let Some(add_slice) = residual_add {
            let add_vals = add_slice.read_f32(total)?;
            for (v, &a) in vals.iter_mut().zip(add_vals.iter()) {
                *v = *v * scale + a;
            }
        } else if (scale - 1.0).abs() > f32::EPSILON {
            for v in &mut vals {
                *v *= scale;
            }
        }
        out_f32.write_f32(&vals)
    }

    pub fn mul_mat_2d(
        &mut self,
        weight: CpuBufferSlice<'_>,
        weight_dtype: GgmlDType,
        k_in: i32,
        n_out: i32,
        x_f32: CpuBufferSlice<'_>,
        m_rows: i32,
        dst_f32: CpuBufferSlice<'_>,
    ) -> Result<()> {
        let k = k_in as usize;
        let n = n_out as usize;
        let m = m_rows as usize;
        let x = x_f32.read_f32(m * k)?;
        let row_bytes = weight_dtype.byte_size_for_elements(k)?;

        let out = weight.buf.with_bytes(weight.byte_offset, n * row_bytes, |w_raw| -> Result<Vec<f32>> {
            let mut y = vec![0.0f32; m * n];
            match weight_dtype {
                GgmlDType::F32 => {
                    let w = decode_f32_le(w_raw);
                    for mi in 0..m {
                        let xr = &x[mi * k..(mi + 1) * k];
                        for ni in 0..n {
                            let wr = &w[ni * k..(ni + 1) * k];
                            y[mi * n + ni] = wr.iter().zip(xr.iter()).map(|(a, b)| a * b).sum();
                        }
                    }
                }
                GgmlDType::Q8_0 => {
                    for ni in 0..n {
                        let row_blocks = &w_raw[ni * row_bytes..(ni + 1) * row_bytes];
                        for mi in 0..m {
                            let xr = &x[mi * k..(mi + 1) * k];
                            let mut acc = 0.0f32;
                            for (blk, xb) in row_blocks.chunks_exact(34).zip(xr.chunks_exact(32)) {
                                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                                let mut isum = 0.0f32;
                                for j in 0..32 {
                                    isum += ((blk[2 + j] as i8) as f32) * xb[j];
                                }
                                acc += d * isum;
                            }
                            y[mi * n + ni] = acc;
                        }
                    }
                }
                GgmlDType::Q4_0 => {
                    for ni in 0..n {
                        let row_blocks = &w_raw[ni * row_bytes..(ni + 1) * row_bytes];
                        for mi in 0..m {
                            let xr = &x[mi * k..(mi + 1) * k];
                            let mut acc = 0.0f32;
                            for (blk, xb) in row_blocks.chunks_exact(18).zip(xr.chunks_exact(32)) {
                                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                                let mut bsum = 0.0f32;
                                for j in 0..16 {
                                    let byte = blk[2 + j];
                                    let lo = ((byte & 0x0F) as i32 - 8) as f32;
                                    let hi = ((byte >> 4) as i32 - 8) as f32;
                                    bsum += lo * xb[j] + hi * xb[j + 16];
                                }
                                acc += d * bsum;
                            }
                            y[mi * n + ni] = acc;
                        }
                    }
                }
                other => {
                    let w = CpuBackend::dequantize_bytes(w_raw, other)?;
                    y = CpuBackend::mul_mat_f32(&w, &x, n, m, k);
                }
            }
            Ok(y)
        })??;

        dst_f32.write_f32(&out)
    }

    pub fn rms_norm_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        weight_f32: Option<CpuBufferSlice<'_>>,
        dst_f32: CpuBufferSlice<'_>,
        ne: [i32; 3],
        eps: f32,
    ) -> Result<()> {
        let cols = ne[0] as usize;
        let rows = (ne[1] as usize) * (ne[2] as usize);
        let x = src_f32.read_f32(rows * cols)?;
        let w = weight_f32.map(|ws| ws.read_f32(cols)).transpose()?;
        let out = CpuBackend::rms_norm_f32(&x, w.as_deref(), cols, eps);
        dst_f32.write_f32(&out)
    }

    pub fn layer_norm_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        weight_f32: Option<CpuBufferSlice<'_>>,
        bias_f32: Option<CpuBufferSlice<'_>>,
        dst_f32: CpuBufferSlice<'_>,
        ne: [i32; 3],
        eps: f32,
    ) -> Result<()> {
        let cols = ne[0] as usize;
        let rows = (ne[1] as usize) * (ne[2] as usize);
        let x = src_f32.read_f32(rows * cols)?;
        let w = weight_f32.map(|ws| ws.read_f32(cols)).transpose()?;
        let b = bias_f32.map(|bs| bs.read_f32(cols)).transpose()?;
        let out = CpuBackend::layer_norm_f32(&x, w.as_deref(), b.as_deref(), cols, eps);
        dst_f32.write_f32(&out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        pos_i32: CpuBufferSlice<'_>,
        freq_factors_f32: Option<CpuBufferSlice<'_>>,
        dst_f32: CpuBufferSlice<'_>,
        head_dim: i32,
        n_heads: i32,
        n_tokens: i32,
        params: &CpuRopeParams,
    ) -> Result<()> {
        let hd = head_dim as usize;
        let nh = n_heads as usize;
        let nt = n_tokens as usize;
        let n_dims = (params.n_dims.max(0) as usize).min(hd);
        let half = n_dims / 2;

        let mut data = src_f32.read_f32(nt * nh * hd)?;
        let positions = pos_i32.read_i32(nt)?;
        let factors = freq_factors_f32
            .map(|ff| ff.read_f32(hd / 2))
            .transpose()?;

        for (t, &pos) in positions.iter().enumerate() {
            let p = (pos as f32) * params.freq_scale;
            for h in 0..nh {
                let row = &mut data[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                for i in 0..half {
                    let base_theta = params.freq_base.powf(-((2 * i) as f32) / (n_dims as f32));
                    let ff = factors.as_ref().map_or(1.0, |f| f[i]);
                    let ang = p * (base_theta / ff);
                    let (sin_a, cos_a) = ang.sin_cos();
                    let s = sin_a * params.attn_factor;
                    let c = cos_a * params.attn_factor;

                    if params.is_neox {
                        let x0 = row[i];
                        let x1 = row[i + half];
                        row[i] = x0 * c - x1 * s;
                        row[i + half] = x0 * s + x1 * c;
                    } else {
                        let x0 = row[2 * i];
                        let x1 = row[2 * i + 1];
                        row[2 * i] = x0 * c - x1 * s;
                        row[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
        dst_f32.write_f32(&data)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_f16(
        &mut self,
        q_f32: CpuBufferSlice<'_>,
        k_f16: CpuBufferSlice<'_>,
        v_f16: CpuBufferSlice<'_>,
        mask_f16: Option<CpuBufferSlice<'_>>,
        dst_f32: CpuBufferSlice<'_>,
        head_dim: i32,
        n_head_q: i32,
        n_head_kv: i32,
        n_tokens: i32,
        n_kv_aligned: i32,
        scale: f32,
        logit_softcap: f32,
    ) -> Result<()> {
        self.flash_attn_f16_hetero(
            q_f32,
            k_f16,
            v_f16,
            mask_f16,
            dst_f32,
            head_dim,
            head_dim,
            n_head_q,
            n_head_kv,
            n_tokens,
            n_kv_aligned,
            scale,
            logit_softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_f16_hetero(
        &mut self,
        q_f32: CpuBufferSlice<'_>,
        k_f16: CpuBufferSlice<'_>,
        v_f16: CpuBufferSlice<'_>,
        mask_f16: Option<CpuBufferSlice<'_>>,
        dst_f32: CpuBufferSlice<'_>,
        head_dim_k: i32,
        head_dim_v: i32,
        n_head_q: i32,
        n_head_kv: i32,
        n_tokens: i32,
        n_kv_aligned: i32,
        scale: f32,
        logit_softcap: f32,
    ) -> Result<()> {
        let dk = head_dim_k as usize;
        let dv = head_dim_v as usize;
        let hq = n_head_q as usize;
        let hkv = n_head_kv as usize;
        let nt = n_tokens as usize;
        let nkv = n_kv_aligned as usize;
        let gqa = hq / hkv.max(1);

        let q = q_f32.read_f32(nt * hq * dk)?;
        let k = k_f16.read_f16(nkv * hkv * dk)?;
        let v = v_f16.read_f16(nkv * hkv * dv)?;
        let mask = mask_f16.map(|m| m.read_f16(nt * nkv)).transpose()?;

        let mut out = vec![0.0f32; nt * hq * dv];
        let mut scores = vec![0.0f32; nkv];

        for t in 0..nt {
            for h in 0..hq {
                let kv_h = h / gqa;
                let q_row = &q[(t * hq + h) * dk..(t * hq + h + 1) * dk];
                let mut max_s = f32::NEG_INFINITY;

                for kv_t in 0..nkv {
                    let m_val = mask
                        .as_ref()
                        .map_or(0.0f32, |mv| mv[t * nkv + kv_t].to_f32());
                    if m_val.is_infinite() && m_val.is_sign_negative() {
                        scores[kv_t] = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_row = &k[(kv_t * hkv + kv_h) * dk..(kv_t * hkv + kv_h + 1) * dk];
                    let mut dot = 0.0f32;
                    for d in 0..dk {
                        dot += q_row[d] * k_row[d].to_f32();
                    }
                    let mut s = dot * scale;
                    if logit_softcap > 0.0 {
                        s = (s / logit_softcap).tanh() * logit_softcap;
                    }
                    s += m_val;
                    scores[kv_t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                if !max_s.is_finite() {
                    continue;
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let out_row = &mut out[(t * hq + h) * dv..(t * hq + h + 1) * dv];
                for kv_t in 0..nkv {
                    let w = scores[kv_t] * inv_sum;
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = &v[(kv_t * hkv + kv_h) * dv..(kv_t * hkv + kv_h + 1) * dv];
                    for d in 0..dv {
                        out_row[d] += w * v_row[d].to_f32();
                    }
                }
            }
        }
        dst_f32.write_f32(&out)
    }

    pub fn cast_contiguous(
        &mut self,
        src: CpuBufferSlice<'_>,
        src_dtype: GgmlDType,
        dst: CpuBufferSlice<'_>,
        dst_dtype: GgmlDType,
        n_elems: i32,
    ) -> Result<()> {
        let n = n_elems as usize;
        let vals: Vec<f32> = match src_dtype {
            GgmlDType::F32 => src.read_f32(n)?,
            GgmlDType::F16 => src.read_f16(n)?.into_iter().map(f16::to_f32).collect(),
            GgmlDType::BF16 => src.buf.with_bytes(src.byte_offset, n * 2, |b| {
                b.chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect()
            })?,
            other => bail!("CpuEncoder::cast_contiguous unsupported src dtype {other:?}"),
        };

        match dst_dtype {
            GgmlDType::F32 => dst.write_f32(&vals),
            GgmlDType::F16 => {
                let mut raw = Vec::with_capacity(n * 2);
                for v in vals {
                    raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
                dst.buf.write_bytes(dst.byte_offset, &raw)
            }
            GgmlDType::BF16 => {
                let mut raw = Vec::with_capacity(n * 2);
                for v in vals {
                    raw.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                dst.buf.write_bytes(dst.byte_offset, &raw)
            }
            other => bail!("CpuEncoder::cast_contiguous unsupported dst dtype {other:?}"),
        }
    }

    pub fn unary_f32(
        &mut self,
        op: UnaryOp,
        src_f32: CpuBufferSlice<'_>,
        dst_f32: CpuBufferSlice<'_>,
        n_elems: i32,
    ) -> Result<()> {
        let mut vals = src_f32.read_f32(n_elems as usize)?;
        for x in &mut vals {
            *x = eval_unary(op, *x);
        }
        dst_f32.write_f32(&vals)
    }

    pub fn scale_bias_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        dst_f32: CpuBufferSlice<'_>,
        n_elems: i32,
        scale: f32,
        bias: f32,
    ) -> Result<()> {
        let mut vals = src_f32.read_f32(n_elems as usize)?;
        for x in &mut vals {
            *x = *x * scale + bias;
        }
        dst_f32.write_f32(&vals)
    }

    pub fn clamp_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        dst_f32: CpuBufferSlice<'_>,
        n_elems: i32,
        min_val: f32,
        max_val: f32,
    ) -> Result<()> {
        let mut vals = src_f32.read_f32(n_elems as usize)?;
        for x in &mut vals {
            *x = x.clamp(min_val, max_val);
        }
        dst_f32.write_f32(&vals)
    }

    pub fn glu_f32(
        &mut self,
        op: GluOp,
        gate_f32: CpuBufferSlice<'_>,
        up_f32: CpuBufferSlice<'_>,
        dst_f32: CpuBufferSlice<'_>,
        d_ff: i32,
        n_rows: i32,
    ) -> Result<()> {
        let total = (d_ff as usize) * (n_rows as usize);
        let gate = gate_f32.read_f32(total)?;
        let up = up_f32.read_f32(total)?;
        let mut out = Vec::with_capacity(total);
        for (&g, &u) in gate.iter().zip(up.iter()) {
            let act = match op {
                GluOp::Reglu => g.max(0.0),
                GluOp::Geglu => eval_unary(UnaryOp::Gelu, g),
                GluOp::Swiglu => eval_unary(UnaryOp::Silu, g),
                GluOp::GegluErf => eval_unary(UnaryOp::GeluErf, g),
                GluOp::GegluQuick => eval_unary(UnaryOp::GeluQuick, g),
            };
            out.push(act * u);
        }
        dst_f32.write_f32(&out)
    }

    pub fn bin_f32(
        &mut self,
        op: BinOp,
        src0_f32: CpuBufferSlice<'_>,
        ne0: [i32; 3],
        src1_f32: CpuBufferSlice<'_>,
        ne1: [i32; 3],
        dst_f32: CpuBufferSlice<'_>,
    ) -> Result<()> {
        let d0 = ne0[0] as usize;
        let d1 = ne0[1] as usize;
        let d2 = ne0[2] as usize;
        let s10 = ne1[0] as usize;
        let s11 = ne1[1] as usize;
        let s12 = ne1[2] as usize;

        let a = src0_f32.read_f32(d0 * d1 * d2)?;
        let b = src1_f32.read_f32(s10 * s11 * s12)?;
        let mut out = vec![0.0f32; d0 * d1 * d2];

        for i2 in 0..d2 {
            let b2 = i2 % s12;
            for i1 in 0..d1 {
                let b1 = i1 % s11;
                for i0 in 0..d0 {
                    let b0 = i0 % s10;
                    let lhs = a[(i2 * d1 + i1) * d0 + i0];
                    let rhs = b[(b2 * s11 + b1) * s10 + b0];
                    out[(i2 * d1 + i1) * d0 + i0] = match op {
                        BinOp::Add => lhs + rhs,
                        BinOp::Sub => lhs - rhs,
                        BinOp::Mul => lhs * rhs,
                        BinOp::Div => lhs / rhs,
                    };
                }
            }
        }
        dst_f32.write_f32(&out)
    }

    pub fn softmax_f32(
        &mut self,
        src_f32: CpuBufferSlice<'_>,
        dst_f32: CpuBufferSlice<'_>,
        ne: [i32; 3],
        scale: f32,
    ) -> Result<()> {
        let cols = ne[0] as usize;
        let rows = (ne[1] as usize) * (ne[2] as usize);
        let mut vals = src_f32.read_f32(rows * cols)?;
        for row in vals.chunks_exact_mut(cols) {
            let max_v = row
                .iter()
                .map(|&v| v * scale)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v * scale - max_v).exp();
                sum += *v;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        dst_f32.write_f32(&vals)
    }

    pub fn qcm_logits_softcap_f32(
        &mut self,
        x_f32: CpuBufferSlice<'_>,
        out_f32: CpuBufferSlice<'_>,
        n_elems: u32,
        cap: f32,
    ) -> Result<()> {
        let mut vals = x_f32.read_f32(n_elems as usize)?;
        if cap > 0.0 {
            for v in &mut vals {
                *v = (*v / cap).tanh() * cap;
            }
        }
        out_f32.write_f32(&vals)
    }

    pub fn qcm_argmax_f32(
        &mut self,
        logits_f32: CpuBufferSlice<'_>,
        out_i32: CpuBufferSlice<'_>,
        rows: i32,
        vocab_size: i32,
    ) -> Result<()> {
        let r = rows as usize;
        let v = vocab_size as usize;
        let logits = logits_f32.read_f32(r * v)?;
        let mut argmax = vec![0i32; r];
        for (row_idx, row) in logits.chunks_exact(v).enumerate() {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = idx;
                }
            }
            argmax[row_idx] = best_idx as i32;
        }
        out_i32.write_i32(&argmax)
    }

    /// Time-major `[B, T, C]` Conv1D matching `qcm_audio_conv1d_f32` (`weight` layout `[O, C, K]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qcm_audio_conv1d_f32(
        &mut self,
        x_f32: CpuBufferSlice<'_>,
        weight_f32: CpuBufferSlice<'_>,
        bias_f32: Option<CpuBufferSlice<'_>>,
        out_f32: CpuBufferSlice<'_>,
        b: i32,
        t: i32,
        c: i32,
        ot: i32,
        o: i32,
        k: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
    ) -> Result<()> {
        let (b_sz, t_sz, c_sz, ot_sz, o_sz, k_sz) = (
            b as usize,
            t as usize,
            c as usize,
            ot as usize,
            o as usize,
            k as usize,
        );
        let x = x_f32.read_f32(b_sz * t_sz * c_sz)?;
        let w = weight_f32.read_f32(o_sz * c_sz * k_sz)?;
        let bias = bias_f32.map(|bs| bs.read_f32(o_sz)).transpose()?;
        let mut out = vec![0.0f32; b_sz * ot_sz * o_sz];

        for bi in 0..b_sz {
            for ti in 0..ot_sz {
                let in_base = (ti as isize) * (stride as isize) - (padding as isize);
                for oi in 0..o_sz {
                    let mut acc = bias.as_ref().map_or(0.0, |bv| bv[oi]);
                    let w_oc = &w[oi * c_sz * k_sz..(oi + 1) * c_sz * k_sz];
                    for ki in 0..k_sz {
                        let src_t = in_base + (ki as isize) * (dilation as isize);
                        if src_t >= 0 && (src_t as usize) < t_sz {
                            let x_tc = &x[(bi * t_sz + (src_t as usize)) * c_sz
                                ..(bi * t_sz + (src_t as usize) + 1) * c_sz];
                            for ci in 0..c_sz {
                                acc += x_tc[ci] * w_oc[ci * k_sz + ki];
                            }
                        }
                    }
                    out[(bi * ot_sz + ti) * o_sz + oi] = acc;
                }
            }
        }
        out_f32.write_f32(&out)
    }

    /// Time-major `[B, T, C]` depthwise Conv1D matching `qcm_audio_depthwise_conv1d_f32` (`weight` `[C, K]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qcm_audio_depthwise_conv1d_f32(
        &mut self,
        x_f32: CpuBufferSlice<'_>,
        weight_f32: CpuBufferSlice<'_>,
        bias_f32: Option<CpuBufferSlice<'_>>,
        out_f32: CpuBufferSlice<'_>,
        b: i32,
        t: i32,
        c: i32,
        ot: i32,
        k: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        activation: i32,
    ) -> Result<()> {
        let (b_sz, t_sz, c_sz, ot_sz, k_sz) =
            (b as usize, t as usize, c as usize, ot as usize, k as usize);
        let x = x_f32.read_f32(b_sz * t_sz * c_sz)?;
        let w = weight_f32.read_f32(c_sz * k_sz)?;
        let bias = bias_f32.map(|bs| bs.read_f32(c_sz)).transpose()?;
        let mut out = vec![0.0f32; b_sz * ot_sz * c_sz];

        for bi in 0..b_sz {
            for ti in 0..ot_sz {
                let in_base = (ti as isize) * (stride as isize) - (padding as isize);
                for ci in 0..c_sz {
                    let mut acc = bias.as_ref().map_or(0.0, |bv| bv[ci]);
                    for ki in 0..k_sz {
                        let src_t = in_base + (ki as isize) * (dilation as isize);
                        if src_t >= 0 && (src_t as usize) < t_sz {
                            acc += x[(bi * t_sz + (src_t as usize)) * c_sz + ci]
                                * w[ci * k_sz + ki];
                        }
                    }
                    if activation == 1 {
                        // SiLU
                        acc = eval_unary(UnaryOp::Silu, acc);
                    } else if activation == 2 {
                        // ReLU
                        acc = acc.max(0.0);
                    }
                    out[(bi * ot_sz + ti) * c_sz + ci] = acc;
                }
            }
        }
        out_f32.write_f32(&out)
    }
}

fn eval_unary(op: UnaryOp, x: f32) -> f32 {
    match op {
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Gelu => {
            // `tanh(sqrt(2/pi) * (x + 0.044715 * x^3))`
            let c = 0.797_884_6f32 * (x + 0.044_715f32 * x * x * x);
            0.5 * x * (1.0 + c.tanh())
        }
        UnaryOp::GeluErf => {
            // Abramowitz-Stegun erf approximation (< 1.5e-7 max error)
            0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
        }
        UnaryOp::GeluQuick => x * (1.0 / (1.0 + (-1.702 * x).exp())),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Neg => -x,
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Scale | UnaryOp::Clamp => x,
    }
}

fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn decode_f32_le(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_f16_le(raw: &[u8]) -> Vec<f16> {
    raw.chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_i32_le(raw: &[u8]) -> Vec<i32> {
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
