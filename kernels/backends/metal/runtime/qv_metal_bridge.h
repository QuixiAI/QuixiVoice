#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QvMetalContext QvMetalContext;
typedef struct QvMetalBuffer  QvMetalBuffer;

// Matches GGUF tensor dtypes supported by QuixiVoice kernels.
typedef enum QvGgmlType {
    QV_GGML_F32  = 0,
    QV_GGML_F16  = 1,
    QV_GGML_Q4_0 = 2,
    QV_GGML_Q8_0 = 8,
    QV_GGML_Q6_K = 14,
    QV_GGML_I32  = 26,
    QV_GGML_BF16 = 30,
} QvGgmlType;

typedef enum QvUnaryOp {
    QV_UNARY_TANH       = 0,
    QV_UNARY_RELU       = 1,
    QV_UNARY_SIGMOID    = 2,
    QV_UNARY_GELU       = 3,
    QV_UNARY_GELU_ERF   = 4,
    QV_UNARY_GELU_QUICK = 5,
    QV_UNARY_SILU       = 6,
    QV_UNARY_EXP        = 7,
    QV_UNARY_NEG        = 8,
    QV_UNARY_SQRT       = 9,
    QV_UNARY_SCALE      = 10, // scale * x + bias
    QV_UNARY_CLAMP      = 11, // clamp(x, min_val, max_val)
} QvUnaryOp;

typedef enum QvGluOp {
    QV_GLU_REGLU      = 0,
    QV_GLU_GEGLU      = 1,
    QV_GLU_SWIGLU     = 2,
    QV_GLU_GEGLU_ERF  = 3,
    QV_GLU_GEGLU_QUICK = 4,
} QvGluOp;

typedef enum QvBinOp {
    QV_BIN_ADD = 0,
    QV_BIN_SUB = 1,
    QV_BIN_MUL = 2,
    QV_BIN_DIV = 3,
} QvBinOp;

// ---- Context lifecycle ----
QvMetalContext * qv_metal_context_create(
    const uint8_t * metallib_bytes,
    size_t          metallib_len,
    char *          err_buf,
    size_t          err_cap);

void qv_metal_context_destroy(QvMetalContext * ctx);

const char * qv_metal_device_name(const QvMetalContext * ctx);
uint64_t     qv_metal_recommended_max_working_set(const QvMetalContext * ctx);
size_t       qv_metal_max_threadgroup_memory(const QvMetalContext * ctx);

// ---- Unified-memory buffers ----
QvMetalBuffer * qv_metal_buffer_alloc(QvMetalContext * ctx, size_t byte_len);

// Wraps page-aligned memory (such as an mmap'd GGUF file on Apple Silicon) with zero copy.
// Falls back to shared allocation + memcpy if ptr/len are not page-aligned.
QvMetalBuffer * qv_metal_buffer_from_host_no_copy(
    QvMetalContext * ctx,
    void *           page_aligned_ptr,
    size_t           page_aligned_len,
    bool *           out_is_zero_copy);

void   qv_metal_buffer_destroy(QvMetalBuffer * buf);
void * qv_metal_buffer_contents(QvMetalBuffer * buf);
size_t qv_metal_buffer_len(const QvMetalBuffer * buf);

// ---- Command batching ----
// Begins recording onto a serial MTLComputeCommandEncoder. Nested calls are ref-counted
// so callers can group an entire model forward pass into a single GPU submission.
bool qv_metal_cmd_begin(QvMetalContext * ctx, char * err_buf, size_t err_cap);
bool qv_metal_cmd_commit(QvMetalContext * ctx, bool wait_until_completed, char * err_buf, size_t err_cap);

// ---- QuixiCore-Metal (tk_launch.h) operations ----
bool qv_metal_qcm_quantized_embedding(
    QvMetalContext * ctx,
    QvMetalBuffer *  table_buf, size_t table_off,
    QvMetalBuffer *  ids_buf,   size_t ids_off,
    QvMetalBuffer *  add_buf,   size_t add_off,
    QvMetalBuffer *  out_buf,   size_t out_off,
    int32_t          vocab_rows,
    int32_t          cols,
    int32_t          n_tokens,
    float            scale,
    bool             use_add,
    QvGgmlType       table_type,
    char *           err_buf, size_t err_cap);

bool qv_metal_qcm_q4_0_up_gate_gelu(
    QvMetalContext * ctx,
    QvMetalBuffer *  out_buf,  size_t out_off,
    QvMetalBuffer *  up_buf,   size_t up_off,
    QvMetalBuffer *  gate_buf, size_t gate_off,
    QvMetalBuffer *  x_buf,    size_t x_off,
    int32_t          n_out,
    int32_t          k_in,
    char *           err_buf, size_t err_cap);

bool qv_metal_qcm_q4_0_qkv(
    QvMetalContext * ctx,
    QvMetalBuffer *  q_out, size_t q_off,
    QvMetalBuffer *  k_out, size_t k_off,
    QvMetalBuffer *  v_out, size_t v_off,
    QvMetalBuffer *  qw,    size_t qw_off,
    QvMetalBuffer *  kw,    size_t kw_off,
    QvMetalBuffer *  vw,    size_t vw_off,
    QvMetalBuffer *  x_buf, size_t x_off,
    int32_t          n_q,
    int32_t          n_kv,
    int32_t          k_in,
    char *           err_buf, size_t err_cap);

bool qv_metal_qcm_logits_softcap_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,   size_t x_off,
    QvMetalBuffer *  out_buf, size_t out_off,
    uint32_t         n_elems,
    float            cap,
    char *           err_buf, size_t err_cap);

bool qv_metal_qcm_argmax_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  logits_buf, size_t logits_off,
    QvMetalBuffer *  out_i32,    size_t out_off,
    int32_t          rows,
    int32_t          vocab_size,
    char *           err_buf, size_t err_cap);

bool qv_metal_qcm_audio_conv1d_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,      size_t x_off,      // (B, T, C) NWC f32
    QvMetalBuffer *  weight_buf, size_t weight_off, // (O, K, C) f32
    QvMetalBuffer *  bias_buf,   size_t bias_off,   // (O) f32 (ignored if !has_bias, pass x_buf)
    QvMetalBuffer *  out_buf,    size_t out_off,    // (B, OT, O) NWC f32
    int32_t B, int32_t T, int32_t C, int32_t OT, int32_t O, int32_t K,
    int32_t stride, int32_t padding, int32_t dilation, bool has_bias,
    char * err_buf, size_t err_cap);

bool qv_metal_qcm_audio_depthwise_conv1d_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,      size_t x_off,      // (B, T, C) NWC f32
    QvMetalBuffer *  weight_buf, size_t weight_off, // (C, K) f32
    QvMetalBuffer *  bias_buf,   size_t bias_off,   // (C) f32
    QvMetalBuffer *  out_buf,    size_t out_off,    // (B, OT, C) NWC f32
    int32_t B, int32_t T, int32_t C, int32_t OT, int32_t K,
    int32_t stride, int32_t padding, int32_t dilation,
    bool has_bias, int32_t activation, // 0=none, 1=silu/swish, 2=gelu
    char * err_buf, size_t err_cap);

bool qv_metal_qcm_audio_relative_attention_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  q_buf,       size_t q_off,       // (B, T, H, D) f32
    QvMetalBuffer *  k_buf,       size_t k_off,       // (B, T, H, D) f32
    QvMetalBuffer *  v_buf,       size_t v_off,       // (B, T, H, D) f32
    QvMetalBuffer *  rel_k_buf,   size_t rel_k_off,   // (P, H, D) f32
    QvMetalBuffer *  scale_buf,   size_t scale_off,   // (D) f32 per_dim_scale
    QvMetalBuffer *  lengths_buf, size_t lengths_off, // (B) i32 valid lengths
    QvMetalBuffer *  out_buf,     size_t out_off,     // (B, T, H, D) f32
    int32_t B, int32_t T, int32_t H, int32_t D, int32_t P,
    int32_t chunk_size, int32_t left_context, int32_t right_context,
    float q_scale, float k_scale, float softcap,
    char * err_buf, size_t err_cap);

// ---- llama.cpp (ggml-metal) operations ----
// Dequantize & gather rows: weight [ne00, ne01] (any QvGgmlType), indices [n_tokens] i32 -> dst [ne00, n_tokens] f32.
bool qv_metal_get_rows(
    QvMetalContext * ctx,
    QvMetalBuffer *  weight_buf, size_t weight_off,
    QvGgmlType       weight_type,
    int32_t          ne00,
    int32_t          ne01,
    QvMetalBuffer *  idx_i32_buf, size_t idx_off,
    int32_t          n_tokens,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    char *           err_buf, size_t err_cap);

// General quantized/float matmul:
// src0 (weights): [ne00=K, ne01=N, ne02, ne03] of weight_type (contiguous rows)
// src1 (input):   [ne10=K, ne11=M, ne12, ne13] of F32 (contiguous rows)
// dst  (output):  [ne0=N,  ne1=M,  ne12, ne13] of F32 (contiguous)
// Automatically selects mul_mv (M==1), mul_mv_ext (2<=M<=8), or mul_mm (M>=2).
bool qv_metal_mul_mat(
    QvMetalContext * ctx,
    QvMetalBuffer *  src0_buf, size_t src0_off,
    QvGgmlType       src0_type,
    int32_t ne00, int32_t ne01, int32_t ne02, int32_t ne03,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off,
    int32_t ne11, int32_t ne12, int32_t ne13,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    char *           err_buf, size_t err_cap);

// RMSNorm on F32 tensor [ne00, ne01, ne02].
// If weight_f32_buf is non-null, multiplies by weight [ne00] (broadcast across ne01, ne02).
// If weight_f32_buf is null, performs unweighted RMSNorm (used on Gemma 4 Vcur!).
bool qv_metal_rms_norm_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,    size_t src_off,
    QvMetalBuffer *  weight_f32_buf, size_t weight_off, // nullable
    QvMetalBuffer *  dst_f32_buf,    size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   eps,
    char *  err_buf, size_t err_cap);

// LayerNorm on F32 tensor [ne00, ne01, ne02] with optional weight [ne00] and optional bias [ne00].
bool qv_metal_layer_norm_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,    size_t src_off,
    QvMetalBuffer *  weight_f32_buf, size_t weight_off, // nullable
    QvMetalBuffer *  bias_f32_buf,   size_t bias_off,   // nullable (requires weight_f32_buf)
    QvMetalBuffer *  dst_f32_buf,    size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   eps,
    char *  err_buf, size_t err_cap);

// RoPE on F32 tensor [ne00=head_dim, ne01=n_heads, ne02=n_tokens].
// pos_i32_buf holds [n_tokens] int32 positions.
// freq_factors_f32_buf is optional ([head_dim/2] float32, used for Gemma 4 full-attention proportional RoPE).
bool qv_metal_rope_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,          size_t src_off,
    QvMetalBuffer *  pos_i32_buf,          size_t pos_off,
    QvMetalBuffer *  freq_factors_f32_buf, size_t freq_factors_off, // nullable
    QvMetalBuffer *  dst_f32_buf,          size_t dst_off,
    int32_t head_dim, int32_t n_heads, int32_t n_tokens,
    int32_t n_dims, bool is_neox,
    int32_t n_ctx_orig, float freq_base, float freq_scale,
    float ext_factor, float attn_factor, float beta_fast, float beta_slow,
    char * err_buf, size_t err_cap);

// Contiguous / strided type conversion & slice copy (e.g. F32 -> F16 KV cache write, BF16 -> F32, F16 -> F32).
bool qv_metal_cpy(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_buf, size_t src_off, QvGgmlType src_type,
    int32_t ne00, int32_t ne01, int32_t ne02,
    uint64_t nb00, uint64_t nb01, uint64_t nb02,
    QvMetalBuffer *  dst_buf, size_t dst_off, QvGgmlType dst_type,
    int32_t ne0, int32_t ne1, int32_t ne2,
    uint64_t nb0, uint64_t nb1, uint64_t nb2,
    char * err_buf, size_t err_cap);

// FlashAttention (F16 KV cache, F32 Q, F16 mask, F32 output):
// Q:    row-major [n_tokens, n_head_q, head_dim] F32
// K, V: row-major [n_kv_aligned, n_head_kv, head_dim] F16 (n_kv_aligned MUST be a multiple of 32!)
// Mask: row-major [n_tokens, n_kv_aligned] F16 (0.0h for valid positions, -INF for masked/padded)
// Dst:  row-major [n_tokens, n_head_q * head_dim] F32 (directly ready for wo projection!)
bool qv_metal_flash_attn_f16(
    QvMetalContext * ctx,
    QvMetalBuffer *  q_f32_buf,    size_t q_off,
    QvMetalBuffer *  k_f16_buf,    size_t k_off,
    QvMetalBuffer *  v_f16_buf,    size_t v_off,
    QvMetalBuffer *  mask_f16_buf, size_t mask_off, // nullable if no mask & n_kv % 32 == 0
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    int32_t head_dim_k,
    int32_t head_dim_v,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t n_tokens,
    int32_t n_kv_aligned,
    float   scale,
    float   logit_softcap,
    char *  err_buf, size_t err_cap);

// Elementwise unary on contiguous F32 buffer of n_elems.
bool qv_metal_unary_f32(
    QvMetalContext * ctx,
    QvUnaryOp        op,
    QvMetalBuffer *  src_f32_buf, size_t src_off,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    int32_t          n_elems,
    float            scale,
    float            bias,
    float            min_val,
    float            max_val,
    char *           err_buf, size_t err_cap);

// Gated Linear Unit (GEGLU / SWIGLU / GEGLU_ERF) on F32:
// Either split-input (src1_f32_buf == NULL, src0 is [2*d_ff, n_tokens], swapped controls gate/up half)
// or two-input (src0 = gate [d_ff, n_tokens], src1 = up [d_ff, n_tokens]) -> dst [d_ff, n_tokens].
bool qv_metal_glu_f32(
    QvMetalContext * ctx,
    QvGluOp          op,
    QvMetalBuffer *  src0_f32_buf, size_t src0_off, int32_t ne00,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off, // nullable
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    int32_t          d_ff,
    int32_t          n_rows,
    bool             swapped,
    char *           err_buf, size_t err_cap);

// Binary elementwise / broadcast op on F32:
// src0: [ne00, ne01, ne02], src1: [ne10, ne11, ne12] (broadcasts along dims where ne1k < ne0k), dst: [ne00, ne01, ne02].
bool qv_metal_bin_f32(
    QvMetalContext * ctx,
    QvBinOp          op,
    QvMetalBuffer *  src0_f32_buf, size_t src0_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off,
    int32_t ne10, int32_t ne11, int32_t ne12,
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    char *           err_buf, size_t err_cap);

// Row-wise Softmax on F32 [ne00, ne01, ne02].
bool qv_metal_softmax_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf, size_t src_off,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   scale,
    char *  err_buf, size_t err_cap);

// Direct Conv2D (weight F16 or F32 [KW, KH, IC, OC], input F32 [IW, IH, IC, N] -> dst F32 [OW, OH, OC, N]).
bool qv_metal_conv2d(
    QvMetalContext * ctx,
    QvMetalBuffer *  kernel_buf, size_t kernel_off, QvGgmlType kernel_type,
    QvMetalBuffer *  input_f32,  size_t input_off,
    QvMetalBuffer *  dst_f32,    size_t dst_off,
    int32_t IW, int32_t IH, int32_t KW, int32_t KH,
    int32_t IC, int32_t OC, int32_t N,
    int32_t s0, int32_t s1, int32_t p0, int32_t p1, int32_t d0, int32_t d1,
    char * err_buf, size_t err_cap);

// Direct ConvTranspose1D (weight F16 or F32 [K, OC, IC], input F32 [IL, IC] -> dst F32 [OL, OC]).
bool qv_metal_conv_transpose_1d(
    QvMetalContext * ctx,
    QvMetalBuffer *  kernel_buf, size_t kernel_off, QvGgmlType kernel_type,
    QvMetalBuffer *  input_f32,  size_t input_off,
    QvMetalBuffer *  dst_f32,    size_t dst_off,
    int32_t IC, int32_t OC, int32_t IL, int32_t OL, int32_t K, int32_t stride,
    char * err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
