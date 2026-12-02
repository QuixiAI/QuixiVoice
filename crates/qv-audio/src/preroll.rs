use std::collections::VecDeque;

/// Fixed-capacity ring buffer preserving pre-onset audio (e.g. 256 ms = 4,096 samples @ 16 kHz)
/// so VAD gating never clips initial unvoiced consonants when flushing into Nemotron ASR (§5.2).
#[derive(Debug, Clone)]
pub struct PreRollBuffer {
    capacity_samples: usize,
    ring: VecDeque<f32>,
}

impl PreRollBuffer {
    pub fn new(capacity_samples: usize) -> Self {
        let cap = capacity_samples.max(1);
        Self {
            capacity_samples: cap,
            ring: VecDeque::with_capacity(cap),
        }
    }

    /// Default 256 ms pre-roll at 16 kHz (`4,096` samples = 8 Silero 32ms windows).
    pub fn default_16khz() -> Self {
        Self::new(4_096)
    }

    pub fn push(&mut self, samples: &[f32]) {
        if samples.len() >= self.capacity_samples {
            self.ring.clear();
            let start = samples.len() - self.capacity_samples;
            self.ring.extend(samples[start..].iter().copied());
            return;
        }
        let overflow = (self.ring.len() + samples.len()).saturating_sub(self.capacity_samples);
        if overflow > 0 {
            self.ring.drain(0..overflow);
        }
        self.ring.extend(samples.iter().copied());
    }

    /// Drains all buffered pre-roll samples in chronological order when speech onset triggers.
    pub fn drain_all(&mut self) -> Vec<f32> {
        self.ring.drain(..).collect()
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }
}
