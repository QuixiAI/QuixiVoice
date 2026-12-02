use std::f32::consts::FRAC_PI_2;

/// Stateful streaming resampler using 4-point Catmull-Rom cubic interpolation.
/// Handles both `44,100 Hz -> 48,000 Hz` (Ming 3.0 TTS -> WebRTC Opus egress)
/// and `48,000 Hz -> 16,000 Hz` (WebRTC Opus ingress -> Silero VAD / Nemotron ASR).
#[derive(Debug, Clone)]
pub struct StreamingResampler {
    in_rate_hz: u32,
    out_rate_hz: u32,
    step: f64,
    pos: f64,
    history: [f32; 4],
    primed: usize,
}

impl StreamingResampler {
    pub fn new(in_rate_hz: u32, out_rate_hz: u32) -> Self {
        assert!(in_rate_hz > 0 && out_rate_hz > 0);
        Self {
            in_rate_hz,
            out_rate_hz,
            step: f64::from(in_rate_hz) / f64::from(out_rate_hz),
            pos: 0.0,
            history: [0.0; 4],
            primed: 0,
        }
    }

    pub fn ming_to_webrtc() -> Self {
        Self::new(44_100, 48_000)
    }

    pub fn webrtc_to_asr() -> Self {
        Self::new(48_000, 16_000)
    }

    #[inline]
    fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
        let a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
        let a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let a2 = -0.5 * p0 + 0.5 * p2;
        let a3 = p1;
        ((a0 * t + a1) * t + a2) * t + a3
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.in_rate_hz == self.out_rate_hz {
            return input.to_vec();
        }
        let est_cap =
            ((input.len() as u64 * u64::from(self.out_rate_hz)) / u64::from(self.in_rate_hz))
                as usize
                + 4;
        let mut out = Vec::with_capacity(est_cap);

        for &sample in input {
            self.history[0] = self.history[1];
            self.history[1] = self.history[2];
            self.history[2] = self.history[3];
            self.history[3] = sample;

            if self.primed < 3 {
                self.primed += 1;
                continue;
            }

            while self.pos < 1.0 {
                let t = self.pos as f32;
                let y = Self::catmull_rom(
                    self.history[0],
                    self.history[1],
                    self.history[2],
                    self.history[3],
                    t,
                );
                out.push(y.clamp(-1.0, 1.0));
                self.pos += self.step;
            }
            self.pos -= 1.0;
        }
        out
    }
}

/// Applies a smooth equal-power (`sin`/`cos`) crossfade between the tail of an already-playing
/// clause and the head of a revised continuation clause (typically 15–20 ms, e.g. 720–960 samples @ 48 kHz)
/// to eliminate boundary clicks during mid-turn speech revisions (§5.4 / §12).
pub fn crossfade_clauses(prev: &[f32], next: &[f32], crossfade_samples: usize) -> Vec<f32> {
    let fade = crossfade_samples.min(prev.len()).min(next.len());
    if fade == 0 {
        let mut combined = Vec::with_capacity(prev.len() + next.len());
        combined.extend_from_slice(prev);
        combined.extend_from_slice(next);
        return combined;
    }

    let prev_keep = prev.len() - fade;
    let mut out = Vec::with_capacity(prev.len() + next.len() - fade);
    out.extend_from_slice(&prev[..prev_keep]);

    for i in 0..fade {
        let phase = (i as f32 / fade as f32) * FRAC_PI_2;
        let gain_prev = phase.cos();
        let gain_next = phase.sin();
        out.push(prev[prev_keep + i] * gain_prev + next[i] * gain_next);
    }
    out.extend_from_slice(&next[fade..]);
    out
}
