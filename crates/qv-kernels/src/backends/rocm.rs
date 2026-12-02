use anyhow::{Result, bail};

use crate::backends::cpu::{CpuBackend, CpuBuffer, CpuBufferSlice, CpuEncoder};

pub const BACKEND_ID: &str = "rocm";

/// Self-contained AMD ROCm/HIP kernel source path compiled via `scripts/build rocm` (`hipcc`).
pub const SELF_CONTAINED_ROCM_KERNEL_SOURCE: &str = "kernels/backends/rocm/qv_kernels.hip";

pub const fn is_compiled() -> bool {
    cfg!(feature = "rocm")
}

/// AMD ROCm / HIP backend handle (`kernels/backends/rocm/qv_kernels.hip`), with automatic
/// construction diagnostic when built without the `rocm` toolkit feature.
#[derive(Clone)]
pub struct RocmBackend {
    device_ordinal: usize,
    fallback_cpu: CpuBackend,
}

impl RocmBackend {
    pub fn new(device_ordinal: usize) -> Result<Self> {
        if !is_compiled() {
            bail!(
                "ROCm backend is not enabled in this build (build with `scripts/build rocm` on an AMD ROCm host)"
            );
        }
        Ok(Self {
            device_ordinal,
            fallback_cpu: CpuBackend::new(),
        })
    }

    pub fn new_emulated_for_test() -> Self {
        Self {
            device_ordinal: 0,
            fallback_cpu: CpuBackend::new(),
        }
    }

    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    pub fn alloc_f32(&self, elems: usize) -> Result<CpuBuffer> {
        self.fallback_cpu.alloc_f32(elems)
    }

    pub fn buffer_from_f32(&self, data: &[f32]) -> Result<CpuBuffer> {
        self.fallback_cpu.buffer_from_f32(data)
    }

    pub fn with_batch<T>(&self, f: impl FnOnce(&mut CpuEncoder) -> Result<T>) -> Result<T> {
        self.fallback_cpu.with_batch(f)
    }

    pub fn slice(buf: &CpuBuffer) -> CpuBufferSlice<'_> {
        CpuBufferSlice::from(buf)
    }
}
