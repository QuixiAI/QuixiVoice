use anyhow::{Result, bail};

use crate::backends::cpu::{CpuBackend, CpuBuffer, CpuBufferSlice, CpuEncoder};

pub const BACKEND_ID: &str = "cuda";

/// Self-contained CUDA kernel source path compiled via `scripts/build cuda` (`nvcc`) on Linux/Windows.
pub const SELF_CONTAINED_CUDA_KERNEL_SOURCE: &str = "kernels/backends/cuda/qv_kernels.cu";

pub const fn is_compiled() -> bool {
    cfg!(feature = "cuda")
}

/// NVIDIA CUDA backend handle (`kernels/backends/cuda/qv_kernels.cu`), with automatic fallback
/// construction error when built without the `cuda` toolkit feature on non-NVIDIA hosts.
#[derive(Clone)]
pub struct CudaBackend {
    device_ordinal: usize,
    fallback_cpu: CpuBackend,
}

impl CudaBackend {
    pub fn new(device_ordinal: usize) -> Result<Self> {
        if !is_compiled() {
            bail!(
                "CUDA backend is not enabled in this build (build with `scripts/build cuda` on an NVIDIA host)"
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
