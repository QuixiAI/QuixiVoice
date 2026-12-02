// Self-contained QuixiVoice CUDA kernels (`MIT OR Apache-2.0`).
// Compiled via `scripts/build cuda` (`nvcc -O3 --use_fast_math -ptx/-cubin`) on Linux & Windows.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct __align__(2) qv_block_q4_0 {
    __half d;
    uint8_t qs[16];
};

struct __align__(2) qv_block_q8_0 {
    __half d;
    int8_t qs[32];
};

__device__ __forceinline__ float qv_warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

extern "C" __global__ void qv_cuda_rms_norm_f32(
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
        float v = row_in[c];
        sum_sq += v * v;
    }
    sum_sq = qv_warp_reduce_sum(sum_sq);

    __shared__ float shared_sums[32];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        shared_sums[wid] = sum_sq;
    }
    __syncthreads();

    float total = (tid < (blockDim.x >> 5)) ? shared_sums[lane] : 0.0f;
    if (wid == 0) {
        total = qv_warp_reduce_sum(total);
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

extern "C" __global__ void qv_cuda_gemv_q8_0_f32(
    const qv_block_q8_0* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int k_in,
    int n_out
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_out) {
        return;
    }
    const int lane = threadIdx.x;
    const int n_blocks = k_in / 32;
    const qv_block_q8_0* w_row = weights + static_cast<size_t>(row) * n_blocks;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float d = __half2float(w_row[b].d);
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            bsum += static_cast<float>(w_row[b].qs[j]) * xb[j];
        }
        acc += d * bsum;
    }
    acc = qv_warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void qv_cuda_gemv_q4_0_f32(
    const qv_block_q4_0* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int k_in,
    int n_out
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_out) {
        return;
    }
    const int lane = threadIdx.x;
    const int n_blocks = k_in / 32;
    const qv_block_q4_0* w_row = weights + static_cast<size_t>(row) * n_blocks;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float d = __half2float(w_row[b].d);
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t packed = w_row[b].qs[j];
            const float lo = static_cast<float>(static_cast<int>(packed & 0x0Fu) - 8);
            const float hi = static_cast<float>(static_cast<int>(packed >> 4) - 8);
            bsum += lo * xb[j] + hi * xb[j + 16];
        }
        acc += d * bsum;
    }
    acc = qv_warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void qv_cuda_swiglu_f32(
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

extern "C" __global__ void qv_cuda_logits_softcap_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t n_elems,
    float cap
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        out[idx] = tanhf(x[idx] / cap) * cap;
    }
}
