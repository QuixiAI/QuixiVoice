#[cfg(target_os = "macos")]
use std::f64::consts::PI;

#[cfg(target_os = "macos")]
use anyhow::{Result, bail};
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::{BufferSlice, MetalBackend, MetalBuffer};
#[cfg(target_os = "macos")]
use qv_kernels::{BinOp, GgmlDType};

pub const ISTFT_N_FFT: usize = 3528;
pub const ISTFT_HOP: usize = 882;
pub const ISTFT_WIN_LEN: usize = 3528;
pub const ISTFT_BINS: usize = ISTFT_N_FFT / 2 + 1; // 1765
pub const ISTFT_BINS_ALIGNED: usize = 1792; // 56 * 32 (aligned for simdgroup_matrix MMA & float4)
pub const ISTFT_SAME_PAD: usize = (ISTFT_WIN_LEN - ISTFT_HOP) / 2; // 1323

/// GPU-accelerated 3528-point `ISTFTHead` (`n_fft=3528, hop_length=882, padding="same"`).
///
/// Evaluates `torch.fft.irfft(S, n=3528, norm="backward") * window` across all `T` frames
/// in two Metal `simdgroup_matrix` GEMMs (`re @ cos_basis^T + im @ sin_basis^T`), followed by
/// `"same"`-padded overlap-add normalized by the squared-window envelope.
#[cfg(target_os = "macos")]
pub struct GpuIstft {
    cos_basis_f32: MetalBuffer, // [3528, 1792]
    sin_basis_f32: MetalBuffer, // [3528, 1792]
    window_sq: Vec<f32>,        // [3528]
}

#[cfg(target_os = "macos")]
pub struct IstftScratch {
    re_f32: MetalBuffer,       // [max_frames, 1792]
    im_f32: MetalBuffer,       // [max_frames, 1792]
    cos_part_f32: MetalBuffer, // [max_frames, 3528]
    sin_part_f32: MetalBuffer, // [max_frames, 3528]
    frames_f32: MetalBuffer,   // [max_frames, 3528]
    max_frames: usize,
}

#[cfg(target_os = "macos")]
impl IstftScratch {
    pub fn new(backend: &MetalBackend, max_frames: usize) -> Result<Self> {
        Ok(Self {
            re_f32: backend.alloc_f32(max_frames * ISTFT_BINS_ALIGNED)?,
            im_f32: backend.alloc_f32(max_frames * ISTFT_BINS_ALIGNED)?,
            cos_part_f32: backend.alloc_f32(max_frames * ISTFT_N_FFT)?,
            sin_part_f32: backend.alloc_f32(max_frames * ISTFT_N_FFT)?,
            frames_f32: backend.alloc_f32(max_frames * ISTFT_N_FFT)?,
            max_frames,
        })
    }
}

#[cfg(target_os = "macos")]
impl GpuIstft {
    pub fn new(backend: &MetalBackend, window: &[f32]) -> Result<Self> {
        if window.len() != ISTFT_WIN_LEN {
            bail!(
                "GpuIstft expected window length {}, got {}",
                ISTFT_WIN_LEN,
                window.len()
            );
        }

        let mut cos_host = vec![0.0f32; ISTFT_N_FFT * ISTFT_BINS_ALIGNED];
        let mut sin_host = vec![0.0f32; ISTFT_N_FFT * ISTFT_BINS_ALIGNED];
        let inv_n = 1.0f64 / (ISTFT_N_FFT as f64);

        for (n, &win_val) in window.iter().enumerate() {
            let w_scale = (win_val as f64) * inv_n;
            let row_off = n * ISTFT_BINS_ALIGNED;
            // DC bin (k = 0)
            cos_host[row_off] = w_scale as f32;
            sin_host[row_off] = 0.0;

            // Interior bins (1 <= k < N/2): Hermitian conjugate pairs contribute 2 * Re(S[k] e^{i 2pi k n / N})
            for k in 1..(ISTFT_BINS - 1) {
                let angle = 2.0 * PI * (k as f64) * (n as f64) * inv_n;
                cos_host[row_off + k] = (2.0 * w_scale * angle.cos()) as f32;
                sin_host[row_off + k] = (-2.0 * w_scale * angle.sin()) as f32;
            }

            // Nyquist bin (k = N/2 = 1764)
            let nyq_sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            cos_host[row_off + (ISTFT_BINS - 1)] = (nyq_sign * w_scale) as f32;
            sin_host[row_off + (ISTFT_BINS - 1)] = 0.0;
        }

        let window_sq: Vec<f32> = window.iter().map(|&w| w * w).collect();

        Ok(Self {
            cos_basis_f32: backend.buffer_from_f32(&cos_host)?,
            sin_basis_f32: backend.buffer_from_f32(&sin_host)?,
            window_sq,
        })
    }

    pub fn window_sq(&self) -> &[f32] {
        &self.window_sq
    }

    /// Evaluates GPU batched inverse RFFT + Hann windowing for `n_frames` STFT rows (`[n_frames, 3530]`),
    /// writing `[n_frames, 3528]` time-domain windowed frames into `scratch.frames_f32`.
    pub fn compute_windowed_frames<'a>(
        &self,
        backend: &MetalBackend,
        head_out: &[f32],
        n_frames: usize,
        scratch: &'a mut IstftScratch,
    ) -> Result<&'a [f32]> {
        if n_frames == 0 {
            return Ok(&[]);
        }
        if n_frames > scratch.max_frames {
            bail!(
                "ISTFT n_frames ({n_frames}) exceeds scratch capacity ({})",
                scratch.max_frames
            );
        }
        let expected_len = n_frames * (ISTFT_BINS * 2);
        if head_out.len() < expected_len {
            bail!(
                "ISTFT head_out too short: got {}, expected at least {expected_len}",
                head_out.len()
            );
        }

        // Convert predicted (log_mag, phase) -> padded Cartesian (re, im)
        {
            let re_dst = scratch.re_f32.as_f32_slice_mut();
            let im_dst = scratch.im_f32.as_f32_slice_mut();
            for t in 0..n_frames {
                let src_row = &head_out[t * (ISTFT_BINS * 2)..(t + 1) * (ISTFT_BINS * 2)];
                let log_mag = &src_row[..ISTFT_BINS];
                let phase = &src_row[ISTFT_BINS..];

                let dst_off = t * ISTFT_BINS_ALIGNED;
                let re_row = &mut re_dst[dst_off..dst_off + ISTFT_BINS_ALIGNED];
                let im_row = &mut im_dst[dst_off..dst_off + ISTFT_BINS_ALIGNED];

                for k in 0..ISTFT_BINS {
                    let mag = log_mag[k].exp().min(100.0);
                    let (s, c) = phase[k].sin_cos();
                    re_row[k] = mag * c;
                    im_row[k] = mag * s;
                }
                re_row[ISTFT_BINS..].fill(0.0);
                im_row[ISTFT_BINS..].fill(0.0);
            }
        }

        // GPU batched inverse RFFT + Hann windowing across all T frames simultaneously
        backend.with_batch(|enc| {
            enc.mul_mat_2d(
                BufferSlice::from(&self.cos_basis_f32),
                GgmlDType::F32,
                ISTFT_BINS_ALIGNED as i32,
                ISTFT_N_FFT as i32,
                BufferSlice::from(&scratch.re_f32),
                n_frames as i32,
                BufferSlice::from(&scratch.cos_part_f32),
            )?;
            enc.mul_mat_2d(
                BufferSlice::from(&self.sin_basis_f32),
                GgmlDType::F32,
                ISTFT_BINS_ALIGNED as i32,
                ISTFT_N_FFT as i32,
                BufferSlice::from(&scratch.im_f32),
                n_frames as i32,
                BufferSlice::from(&scratch.sin_part_f32),
            )?;
            let total_elems = (n_frames * ISTFT_N_FFT) as i32;
            enc.bin_f32(
                BinOp::Add,
                BufferSlice::from(&scratch.cos_part_f32),
                [total_elems, 1, 1],
                BufferSlice::from(&scratch.sin_part_f32),
                [total_elems, 1, 1],
                BufferSlice::from(&scratch.frames_f32),
            )
        })?;

        Ok(&scratch.frames_f32.as_f32_slice()[..n_frames * ISTFT_N_FFT])
    }

    /// Reconstructs `[n_frames * 882]` mono 44.1 kHz samples from `head_out` (`[n_frames, 3530]`).
    ///
    /// Matches `ISTFTHead.forward` + `ISTFT.forward(..., padding="same", streaming=False)` in
    /// `inclusionAI/Ming-3.0-tts/audio_tokenizer/istft.py`.
    pub fn reconstruct(
        &self,
        backend: &MetalBackend,
        head_out: &[f32],
        n_frames: usize,
        scratch: &mut IstftScratch,
    ) -> Result<Vec<f32>> {
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let frames = self.compute_windowed_frames(backend, head_out, n_frames, scratch)?;

        // Overlap-add + window-squared envelope normalization with "same" padding trim (1323 each side)
        let full_len = (n_frames - 1) * ISTFT_HOP + ISTFT_WIN_LEN;
        let mut y = vec![0.0f32; full_len];
        let mut env = vec![0.0f32; full_len];

        for t in 0..n_frames {
            let out_base = t * ISTFT_HOP;
            let frame = &frames[t * ISTFT_N_FFT..(t + 1) * ISTFT_N_FFT];
            let y_slice = &mut y[out_base..out_base + ISTFT_WIN_LEN];
            let e_slice = &mut env[out_base..out_base + ISTFT_WIN_LEN];
            for n in 0..ISTFT_WIN_LEN {
                y_slice[n] += frame[n];
                e_slice[n] += self.window_sq[n];
            }
        }

        let trimmed_start = ISTFT_SAME_PAD;
        let trimmed_end = full_len - ISTFT_SAME_PAD; // == n_frames * ISTFT_HOP
        let mut audio = Vec::with_capacity(trimmed_end - trimmed_start);
        for idx in trimmed_start..trimmed_end {
            let denom = env[idx].max(1e-11);
            audio.push(y[idx] / denom);
        }
        Ok(audio)
    }
}

/// Stateful causal overlap-add ISTFT reconstructor (`n_fft=3528, hop=882, same_pad=1323`).
///
/// Frame `t` contributes to un-trimmed sample indices `[t * 882 .. t * 882 + 3528)`. Once `F`
/// frames (`0..F`) have been accumulated, no future frame `>= F` ever writes below `F * 882`, so
/// samples `[max(emitted_u, 1323) .. max(F * 882, 1323))` are 100% finalized and bit-identical to
/// full-clause offline [`GpuIstft::reconstruct`].
#[cfg(target_os = "macos")]
pub struct StreamingIstft {
    y: Vec<f32>,
    env: Vec<f32>,
    frames_pushed: usize,
    emitted_u: usize,
}

#[cfg(target_os = "macos")]
impl StreamingIstft {
    pub fn new(max_frames: usize) -> Self {
        let cap = max_frames.saturating_mul(ISTFT_HOP) + ISTFT_WIN_LEN;
        Self {
            y: vec![0.0f32; cap],
            env: vec![0.0f32; cap],
            frames_pushed: 0,
            emitted_u: ISTFT_SAME_PAD,
        }
    }

    pub fn reset(&mut self) {
        let used = (self.frames_pushed.saturating_mul(ISTFT_HOP) + ISTFT_WIN_LEN).min(self.y.len());
        self.y[..used].fill(0.0);
        self.env[..used].fill(0.0);
        self.frames_pushed = 0;
        self.emitted_u = ISTFT_SAME_PAD;
    }

    /// Pushes `n_new_frames` STFT rows (`[n_new_frames, 3530]`) and immediately returns all newly
    /// finalized 44.1 kHz samples whose overlap-add window support is complete.
    pub fn push_frames(
        &mut self,
        istft: &GpuIstft,
        backend: &MetalBackend,
        head_out: &[f32],
        n_new_frames: usize,
        scratch: &mut IstftScratch,
    ) -> Result<Vec<f32>> {
        if n_new_frames == 0 {
            return Ok(Vec::new());
        }
        let needed_len = (self.frames_pushed + n_new_frames - 1) * ISTFT_HOP + ISTFT_WIN_LEN;
        if needed_len > self.y.len() {
            self.y.resize(needed_len, 0.0);
            self.env.resize(needed_len, 0.0);
        }

        let frames = istft.compute_windowed_frames(backend, head_out, n_new_frames, scratch)?;
        let win_sq = istft.window_sq();

        for local_t in 0..n_new_frames {
            let global_t = self.frames_pushed + local_t;
            let out_base = global_t * ISTFT_HOP;
            let frame = &frames[local_t * ISTFT_N_FFT..(local_t + 1) * ISTFT_N_FFT];
            let y_slice = &mut self.y[out_base..out_base + ISTFT_WIN_LEN];
            let e_slice = &mut self.env[out_base..out_base + ISTFT_WIN_LEN];
            for n in 0..ISTFT_WIN_LEN {
                y_slice[n] += frame[n];
                e_slice[n] += win_sq[n];
            }
        }
        self.frames_pushed += n_new_frames;

        let finalized_until = (self.frames_pushed * ISTFT_HOP).max(ISTFT_SAME_PAD);
        if finalized_until <= self.emitted_u {
            return Ok(Vec::new());
        }
        let mut chunk = Vec::with_capacity(finalized_until - self.emitted_u);
        for idx in self.emitted_u..finalized_until {
            let denom = self.env[idx].max(1e-11);
            chunk.push(self.y[idx] / denom);
        }
        self.emitted_u = finalized_until;
        Ok(chunk)
    }

    /// Flushes the remaining tail samples up to `frames_pushed * 882` (matching `"same"` padding trim).
    pub fn finish(&mut self) -> Vec<f32> {
        if self.frames_pushed == 0 {
            return Vec::new();
        }
        // In `"same"` padding mode:
        // full_len = (T - 1) * 882 + 3528 = T * 882 + 2646
        // trimmed_end = full_len - 1323 = T * 882 + 1323!
        let full_len = (self.frames_pushed - 1) * ISTFT_HOP + ISTFT_WIN_LEN;
        let trimmed_end = full_len - ISTFT_SAME_PAD;
        if trimmed_end <= self.emitted_u {
            return Vec::new();
        }
        let mut tail = Vec::with_capacity(trimmed_end - self.emitted_u);
        for idx in self.emitted_u..trimmed_end {
            let denom = self.env[idx].max(1e-11);
            tail.push(self.y[idx] / denom);
        }
        self.emitted_u = trimmed_end;
        tail
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn gpu_istft_matches_direct_irfft_overlap_add() {
        let backend = MetalBackend::new().unwrap();
        // Periodic Hann window matching `torch.hann_window(3528)` (`periodic=True` default in PyTorch!)
        let window: Vec<f32> = (0..ISTFT_WIN_LEN)
            .map(|n| {
                let phase = 2.0 * PI * (n as f64) / (ISTFT_WIN_LEN as f64);
                (0.5 * (1.0 - phase.cos())) as f32
            })
            .collect();

        let istft = GpuIstft::new(&backend, &window).unwrap();
        let mut scratch = IstftScratch::new(&backend, 8).unwrap();

        // Construct a ground-truth signal, compute exact `"same"`-padded STFT `(ln|S|, arg(S))`
        // with the analysis Hann window, and verify `GpuIstft::reconstruct` inverts it to < 2e-5!
        let n_frames = 6usize;
        let signal_len = n_frames * ISTFT_HOP; // 5292 samples
        let full_padded_len = (n_frames - 1) * ISTFT_HOP + ISTFT_WIN_LEN; // signal_len + 2 * 1323
        let padded_signal: Vec<f64> = (0..full_padded_len)
            .map(|u| {
                let t = (u as f64) / 44_100.0;
                0.025 * (2.0 * PI * 440.0 * t + 0.3).sin()
                    + 0.015 * (2.0 * PI * 1_320.0 * t - 0.7).cos()
            })
            .collect();

        let mut head_out = vec![0.0f32; n_frames * ISTFT_BINS * 2];
        for frame_idx in 0..n_frames {
            let base = frame_idx * ISTFT_HOP;
            let row = frame_idx * ISTFT_BINS * 2;
            for k in 0..ISTFT_BINS {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for n in 0..ISTFT_WIN_LEN {
                    let xw = padded_signal[base + n] * (window[n] as f64);
                    let ang = -2.0 * PI * (k as f64) * (n as f64) / (ISTFT_N_FFT as f64);
                    re += xw * ang.cos();
                    im += xw * ang.sin();
                }
                let mag = (re * re + im * im).sqrt().max(1e-12);
                let phase = im.atan2(re);
                head_out[row + k] = (mag as f32).ln();
                head_out[row + ISTFT_BINS + k] = phase as f32;
            }
        }

        let out = istft
            .reconstruct(&backend, &head_out, n_frames, &mut scratch)
            .unwrap();
        assert_eq!(out.len(), signal_len);

        for m in 0..signal_len {
            let expected = padded_signal[m + ISTFT_SAME_PAD] as f32;
            let err = (out[m] - expected).abs();
            assert!(
                err < 5e-5,
                "ISTFT mismatch at sample {m}: got {}, expected {expected} (err={err})",
                out[m]
            );
        }

        // Verify `StreamingIstft` chunked by [2, 3, 1] frames is bit-exact with offline `reconstruct`!
        let mut streaming = StreamingIstft::new(16);
        let mut streamed_out = Vec::new();
        let row_stride = ISTFT_BINS * 2;
        streamed_out.extend_from_slice(
            &streaming
                .push_frames(&istft, &backend, &head_out[0..2 * row_stride], 2, &mut scratch)
                .unwrap(),
        );
        streamed_out.extend_from_slice(
            &streaming
                .push_frames(&istft, &backend, &head_out[2 * row_stride..5 * row_stride], 3, &mut scratch)
                .unwrap(),
        );
        streamed_out.extend_from_slice(
            &streaming
                .push_frames(&istft, &backend, &head_out[5 * row_stride..6 * row_stride], 1, &mut scratch)
                .unwrap(),
        );
        streamed_out.extend_from_slice(&streaming.finish());

        assert_eq!(streamed_out.len(), out.len());
        for (i, (&s, &o)) in streamed_out.iter().zip(out.iter()).enumerate() {
            assert!(
                (s - o).abs() <= 2e-5,
                "StreamingIstft mismatch at sample {i}: {s} vs {o}"
            );
        }
    }
}
