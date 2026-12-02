use std::f32::consts::PI;

pub const ASR_SAMPLE_RATE_HZ: u32 = 16_000;
pub const N_FFT: usize = 512;
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1; // 257
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const PREEMPH: f32 = 0.97;
/// NeMo default `log_zero_guard_value = 2^-24`.
pub const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;
const CENTER_PAD: usize = N_FFT / 2; // 256
const WIN_OFFSET: usize = (N_FFT - WIN_LENGTH) / 2; // 56

/// Streaming 16 kHz raw log-mel feature extractor (`normalize = NA`) matching
/// NeMo's `AudioToMelSpectrogramPreprocessor` and `NeMo-Speech.cpp` `fe.cpp`.
#[derive(Clone)]
pub struct MelFrontend {
    /// Mel filterbank `[N_MELS, N_FREQ_BINS]` (`[128, 257]`, row-major per mel bin).
    fb: Vec<f32>,
    /// Symmetric 400-sample Hann window (`hann_periodic = false`).
    hann: [f32; WIN_LENGTH],
    /// Precomputed radix-2 bit-reversal table for `N_FFT = 512`.
    bit_rev: [usize; N_FFT],
    /// Precomputed twiddle factors `(cos, -sin)` for `k in 0..N_FFT/2`.
    twiddles: [(f32, f32); N_FFT / 2],
    /// Total raw 16 kHz samples observed since `reset()`.
    raw_seen: usize,
    /// Last raw sample for stateful `x[t] - 0.97 * x[t - 1]`.
    prev_raw: f32,
    /// Left-padded pre-emphasized samples starting at `padded_base_frame * HOP_LENGTH`.
    padded_preemph: Vec<f32>,
    /// Global mel frame index corresponding to `padded_preemph[0]`.
    padded_base_frame: usize,
    /// Total mel frames emitted since `reset()`.
    frames_emitted: usize,
}

impl MelFrontend {
    pub fn new(fb_128x257: Vec<f32>) -> Self {
        assert_eq!(
            fb_128x257.len(),
            N_MELS * N_FREQ_BINS,
            "preprocessor.fb must have 128 * 257 = 32896 elements"
        );

        let mut hann = [0.0f32; WIN_LENGTH];
        let denom = (WIN_LENGTH - 1) as f32;
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / denom).cos());
        }

        let bits = N_FFT.trailing_zeros() as usize; // 9
        let mut bit_rev = [0usize; N_FFT];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS as usize - bits);
        }

        let mut twiddles = [(0.0f32, 0.0f32); N_FFT / 2];
        for (k, tw) in twiddles.iter_mut().enumerate() {
            let angle = -2.0 * PI * (k as f32) / (N_FFT as f32);
            *tw = (angle.cos(), angle.sin());
        }

        let mut fe = Self {
            fb: fb_128x257,
            hann,
            bit_rev,
            twiddles,
            raw_seen: 0,
            prev_raw: 0.0,
            padded_preemph: Vec::with_capacity(CENTER_PAD + 16_000),
            padded_base_frame: 0,
            frames_emitted: 0,
        };
        fe.reset();
        fe
    }

    pub fn reset(&mut self) {
        self.raw_seen = 0;
        self.prev_raw = 0.0;
        self.padded_preemph.clear();
        // `torch.stft(..., center=True, pad_mode='constant')` left-pads `N_FFT / 2 = 256` zeros
        // AFTER pre-emphasis on the raw waveform.
        self.padded_preemph.resize(CENTER_PAD, 0.0);
        self.padded_base_frame = 0;
        self.frames_emitted = 0;
    }

    pub fn frames_emitted(&self) -> usize {
        self.frames_emitted
    }

    /// Feeds 16 kHz mono `f32` PCM samples and appends newly ready `[N_MELS]` log-mel frames
    /// to `out_mel` (`out_mel.len()` grows by `n_new_frames * 128`).
    pub fn push_samples(&mut self, pcm_16k: &[f32], out_mel: &mut Vec<f32>) -> usize {
        if pcm_16k.is_empty() {
            return 0;
        }

        self.padded_preemph.reserve(pcm_16k.len());
        for &s in pcm_16k {
            let pre = if self.raw_seen == 0 {
                s
            } else {
                s - PREEMPH * self.prev_raw
            };
            self.prev_raw = s;
            self.raw_seen += 1;
            self.padded_preemph.push(pre);
        }

        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        let mut power = [0.0f32; N_FREQ_BINS];
        let mut produced = 0usize;

        // Frame `f` has its STFT window centered at raw sample `f * HOP_LENGTH`, so it needs
        // raw samples up to `f * HOP_LENGTH + N_FFT / 2` (`f * 160 + 256 <= raw_seen`).
        while self.frames_emitted * HOP_LENGTH + CENTER_PAD <= self.raw_seen {
            let local_frame = self.frames_emitted - self.padded_base_frame;
            let frame_start = local_frame * HOP_LENGTH;

            re.fill(0.0);
            im.fill(0.0);
            let win_src =
                &self.padded_preemph[frame_start + WIN_OFFSET..frame_start + WIN_OFFSET + WIN_LENGTH];
            for i in 0..WIN_LENGTH {
                re[WIN_OFFSET + i] = win_src[i] * self.hann[i];
            }

            self.fft_512_in_place(&mut re, &mut im);
            for k in 0..N_FREQ_BINS {
                power[k] = re[k].mul_add(re[k], im[k] * im[k]);
            }

            let base_out = out_mel.len();
            out_mel.resize(base_out + N_MELS, 0.0);
            let dst = &mut out_mel[base_out..base_out + N_MELS];
            for (m, out_val) in dst.iter_mut().enumerate() {
                let fb_row = &self.fb[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
                let mut acc = 0.0f32;
                for k in 0..N_FREQ_BINS {
                    acc = fb_row[k].mul_add(power[k], acc);
                }
                *out_val = (acc + LOG_ZERO_GUARD).ln();
            }

            self.frames_emitted += 1;
            produced += 1;
        }

        // Periodically compact consumed samples so long sessions run in bounded memory.
        let consumed_local = self.frames_emitted - self.padded_base_frame;
        if consumed_local >= 100 {
            let drop_samples = consumed_local * HOP_LENGTH;
            if drop_samples <= self.padded_preemph.len() {
                self.padded_preemph.drain(..drop_samples);
                self.padded_base_frame = self.frames_emitted;
            }
        }

        produced
    }

    fn fft_512_in_place(&self, re: &mut [f32; N_FFT], im: &mut [f32; N_FFT]) {
        for i in 0..N_FFT {
            let j = self.bit_rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut len = 2usize;
        while len <= N_FFT {
            let half_len = len / 2;
            let step = N_FFT / len;
            let mut base = 0usize;
            while base < N_FFT {
                for k in 0..half_len {
                    let (wr, wi) = self.twiddles[k * step];
                    let u_idx = base + k;
                    let v_idx = u_idx + half_len;
                    let vr = re[v_idx] * wr - im[v_idx] * wi;
                    let vi = re[v_idx] * wi + im[v_idx] * wr;
                    let ur = re[u_idx];
                    let ui = im[u_idx];
                    re[u_idx] = ur + vr;
                    im[u_idx] = ui + vi;
                    re[v_idx] = ur - vr;
                    im[v_idx] = ui - vi;
                }
                base += len;
            }
            len <<= 1;
        }
    }
}
