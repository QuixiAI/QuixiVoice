// Self-contained QuixiVoice AMD ROCm / HIP kernels (`MIT OR Apache-2.0`).
// Compiled via `scripts/build rocm` (`hipcc -O3`) on Linux & Windows ROCm targets.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

struct __attribute__((packed)) qv_hip_block_q4_0 {
    __half d;
    uint8_t qs[16];
};

struct __attribute__((packed)) qv_hip_block_q8_0 {
    __half d;
    int8_t qs[32];
};

__device__ __forceinline__ float qv_wave_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset);
    }
    return v;
}

extern "C" __global__ void qv_rocm_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int cols,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_in = x + static_cast<size_t>(row) * cols;
    float* row_out = out + static_cast<size_t>(row) * cols;

    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = row_in[c];
        sum_sq += v * v;
    }
    sum_sq = qv_wave_reduce_sum(sum_sq);

    __shared__ float shared_sums[32];
    const int lane = tid % warpSize;
    const int wid = tid / warpSize;
    if (lane == 0) {
        shared_sums[wid] = sum_sq;
    }
    __syncthreads();

    float total = (tid < (blockDim.x / warpSize)) ? shared_sums[lane] : 0.0f;
    if (wid == 0) {
        total = qv_wave_reduce_sum(total);
        if (tid == 0) {
            shared_sums[0] = rsqrtf(total / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = shared_sums[0];

    for (int c = tid; c < cols; c += blockDim.x) {
        const float w = weight ? weight[c] : 1.0f;
        row_out[c] = row_in[c] * inv_rms * w;
    }
}

extern "C" __global__ void qv_rocm_gemv_q8_0_f32(
    const qv_hip_block_q8_0* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int k_in,
    int n_out
) {
    const int row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const int tid = threadIdx.x;
    const int n_blocks = k_in / 32;
    const qv_hip_block_q8_0* w_row = weights + static_cast<size_t>(row) * n_blocks;

    float acc = 0.0f;
    for (int b = tid; b < n_blocks; b += blockDim.x) {
        const float d = __half2float(w_row[b].d);
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            bsum += static_cast<float>(w_row[b].qs[j]) * xb[j];
        }
        acc += d * bsum;
    }
    acc = qv_wave_reduce_sum(acc);
    if (tid == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void qv_rocm_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        const float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}
