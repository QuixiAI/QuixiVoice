#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/vm_page_size.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "qv_metal_bridge.h"
#include "ggml-metal-impl.h"
#include "tk_launch.h"

namespace {

void set_err(char * buf, size_t cap, const char * msg) {
    if (buf && cap > 0) {
        std::snprintf(buf, cap, "%s", msg ? msg : "unknown Metal error");
    }
}

void set_err_str(char * buf, size_t cap, const std::string & msg) {
    set_err(buf, cap, msg.c_str());
}

const char * ggml_type_str(QvGgmlType t) {
    switch (t) {
        case QV_GGML_F32:  return "f32";
        case QV_GGML_F16:  return "f16";
        case QV_GGML_BF16: return "bf16";
        case QV_GGML_Q4_0: return "q4_0";
        case QV_GGML_Q8_0: return "q8_0";
        case QV_GGML_Q6_K: return "q6_K";
        case QV_GGML_I32:  return "i32";
    }
    return "unknown";
}

bool ggml_is_quant(QvGgmlType t) {
    return t == QV_GGML_Q4_0 || t == QV_GGML_Q8_0 || t == QV_GGML_Q6_K;
}

uint64_t ggml_blck_size(QvGgmlType t) {
    switch (t) {
        case QV_GGML_Q4_0:
        case QV_GGML_Q8_0: return 32;
        case QV_GGML_Q6_K: return 256;
        default:           return 1;
    }
}

uint64_t ggml_type_bytes(QvGgmlType t) {
    switch (t) {
        case QV_GGML_F32:
        case QV_GGML_I32:  return 4;
        case QV_GGML_F16:
        case QV_GGML_BF16: return 2;
        case QV_GGML_Q4_0: return 18;
        case QV_GGML_Q8_0: return 34;
        case QV_GGML_Q6_K: return 210;
    }
    return 0;
}

uint64_t ggml_row_bytes(QvGgmlType t, int64_t ne00) {
    const uint64_t bs = ggml_blck_size(t);
    return (static_cast<uint64_t>(ne00) / bs) * ggml_type_bytes(t);
}

struct QvBufSlice {
    id<MTLBuffer> buf;
    NSUInteger    off;
};

} // namespace

struct QvMetalBuffer {
    id<MTLBuffer> mtl_buf;
    size_t        byte_len;
};

struct QvMetalContext {
    id<MTLDevice>        device;
    id<MTLCommandQueue>  queue;
    id<MTLLibrary>       library;
    std::string          device_name;
    size_t               max_tg_mem;
    uint64_t             max_working_set;

    std::mutex                                                  pso_mu;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    id<MTLCommandBuffer>         active_cb;
    id<MTLComputeCommandEncoder> active_enc;
    int                          batch_depth = 0;

    id<MTLBuffer> fa_tmp_buf = nil;
    size_t        fa_tmp_cap = 0;

    id<MTLComputePipelineState> get_pso(
        const std::string & base_fn,
        const std::string & cache_key,
        MTLFunctionConstantValues * cv,
        std::string * out_err)
    {
        std::lock_guard<std::mutex> lock(pso_mu);
        auto it = pipelines.find(cache_key);
        if (it != pipelines.end()) {
            return it->second;
        }

        NSError * err = nil;
        NSString * ns_base = [NSString stringWithUTF8String:base_fn.c_str()];
        id<MTLFunction> fn = nil;
        if (cv != nil) {
            fn = [library newFunctionWithName:ns_base constantValues:cv error:&err];
        } else {
            fn = [library newFunctionWithName:ns_base];
        }
        if (fn == nil) {
            if (out_err) {
                *out_err = "Metal kernel function not found: " + base_fn +
                           (err ? std::string(" (") + err.localizedDescription.UTF8String + ")" : "");
            }
            return nil;
        }

        id<MTLComputePipelineState> pso =
            [device newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            if (out_err) {
                *out_err = "Failed to build compute pipeline for " + cache_key +
                           (err ? std::string(": ") + err.localizedDescription.UTF8String : "");
            }
            return nil;
        }
        pipelines.emplace(cache_key, pso);
        return pso;
    }

    id<MTLBuffer> ensure_fa_tmp(size_t bytes) {
        if (fa_tmp_cap >= bytes && fa_tmp_buf != nil) {
            return fa_tmp_buf;
        }
        size_t alloc_sz = std::max<size_t>(bytes, 64 * 1024);
        fa_tmp_buf = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        fa_tmp_cap = fa_tmp_buf ? alloc_sz : 0;
        return fa_tmp_buf;
    }
};

namespace {

// Auto-begins a one-shot command buffer if the caller did not open an explicit batch.
struct ScopedEncode {
    QvMetalContext *             ctx;
    id<MTLComputeCommandEncoder> enc = nil;
    bool                         auto_batch = false;

    bool begin(QvMetalContext * c, char * err_buf, size_t err_cap) {
        ctx = c;
        if (ctx->batch_depth == 0) {
            if (!qv_metal_cmd_begin(ctx, err_buf, err_cap)) {
                return false;
            }
            auto_batch = true;
        }
        enc = ctx->active_enc;
        return enc != nil;
    }

    bool finish(char * err_buf, size_t err_cap) {
        if (auto_batch) {
            auto_batch = false;
            return qv_metal_cmd_commit(ctx, true, err_buf, err_cap);
        }
        return true;
    }

    ~ScopedEncode() {
        if (auto_batch && ctx) {
            qv_metal_cmd_commit(ctx, false, nullptr, 0);
        }
    }
};

// Adapter matching QuixiCore-Metal's TorchEncoder concept for tk::launch_* templates.
struct QvTkEncoder {
    using in_t  = const QvBufSlice &;
    using out_t = const QvBufSlice &;

    QvMetalContext *             ctx;
    id<MTLComputeCommandEncoder> enc;
    bool                         ok = true;
    std::string                  err_msg;

    QvTkEncoder(QvMetalContext * c, id<MTLComputeCommandEncoder> e)
        : ctx(c), enc(e), ok(true), err_msg() {}

    void pipeline(const std::string & name) {
        if (!ok) return;
        id<MTLComputePipelineState> pso = ctx->get_pso(name, name, nil, &err_msg);
        if (pso == nil) {
            ok = false;
            return;
        }
        [enc setComputePipelineState:pso];
    }

    void in(const QvBufSlice & s, int i) {
        if (!ok) return;
        [enc setBuffer:s.buf offset:s.off atIndex:static_cast<NSUInteger>(i)];
    }

    void out(const QvBufSlice & s, int i) {
        if (!ok) return;
        [enc setBuffer:s.buf offset:s.off atIndex:static_cast<NSUInteger>(i)];
    }

    template <class T>
    void bytes(const T & v, int i) {
        if (!ok) return;
        [enc setBytes:&v length:sizeof(T) atIndex:static_cast<NSUInteger>(i)];
    }

    void dispatch(int gx, int gy, int gz, int tx, int ty, int tz) {
        if (!ok) return;
        if (gx <= 0 || gy <= 0 || gz <= 0) return;
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gx),
                                              static_cast<NSUInteger>(gy),
                                              static_cast<NSUInteger>(gz))
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tx),
                                              static_cast<NSUInteger>(ty),
                                              static_cast<NSUInteger>(tz))];
    }
};

inline QvBufSlice slice_of(QvMetalBuffer * b, size_t off) {
    return QvBufSlice{ b ? b->mtl_buf : nil, static_cast<NSUInteger>(off) };
}

} // namespace

extern "C" {

QvMetalContext * qv_metal_context_create(
    const uint8_t * metallib_bytes,
    size_t          metallib_len,
    char *          err_buf,
    size_t          err_cap)
{
    @autoreleasepool {
        if (!metallib_bytes || metallib_len == 0) {
            set_err(err_buf, err_cap, "metallib_bytes is empty");
            return nullptr;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            return nullptr;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            set_err(err_buf, err_cap, "Failed to create Metal command queue");
            return nullptr;
        }

        // Copy embedded slice metadata into dispatch_data without freeing static Rust bytes.
        dispatch_data_t data = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^{ /* static embedded bytes in Rust binary */ });

        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        if (lib == nil) {
            std::string msg = "Failed to load embedded quixivoice.metallib";
            if (err) {
                msg += ": ";
                msg += err.localizedDescription.UTF8String;
            }
            set_err_str(err_buf, err_cap, msg);
            return nullptr;
        }

        auto * ctx = new QvMetalContext();
        ctx->device          = dev;
        ctx->queue           = q;
        ctx->library         = lib;
        ctx->device_name     = dev.name ? dev.name.UTF8String : "Apple Metal GPU";
        ctx->max_tg_mem      = static_cast<size_t>(dev.maxThreadgroupMemoryLength);
        ctx->max_working_set = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
        return ctx;
    }
}

void qv_metal_context_destroy(QvMetalContext * ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->active_enc != nil) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        ctx->active_cb = nil;
        delete ctx;
    }
}

const char * qv_metal_device_name(const QvMetalContext * ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

uint64_t qv_metal_recommended_max_working_set(const QvMetalContext * ctx) {
    return ctx ? ctx->max_working_set : 0;
}

size_t qv_metal_max_threadgroup_memory(const QvMetalContext * ctx) {
    return ctx ? ctx->max_tg_mem : 0;
}

QvMetalBuffer * qv_metal_buffer_alloc(QvMetalContext * ctx, size_t byte_len) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        size_t alloc_len = std::max<size_t>(byte_len, 16);
        id<MTLBuffer> b = [ctx->device newBufferWithLength:alloc_len
                                                   options:MTLResourceStorageModeShared];
        if (b == nil) return nullptr;
        auto * out = new QvMetalBuffer();
        out->mtl_buf  = b;
        out->byte_len = byte_len;
        return out;
    }
}

QvMetalBuffer * qv_metal_buffer_from_host_no_copy(
    QvMetalContext * ctx,
    void *           page_aligned_ptr,
    size_t           page_aligned_len,
    bool *           out_is_zero_copy)
{
    if (!ctx || !page_aligned_ptr || page_aligned_len == 0) return nullptr;
    @autoreleasepool {
        const size_t page_sz = static_cast<size_t>(vm_page_size);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(page_aligned_ptr);
        id<MTLBuffer> b = nil;
        bool zero_copy = false;

        if ((addr % page_sz == 0) && (page_aligned_len % page_sz == 0)) {
            b = [ctx->device newBufferWithBytesNoCopy:page_aligned_ptr
                                               length:page_aligned_len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
            if (b != nil) {
                zero_copy = true;
            }
        }
        if (b == nil) {
            b = [ctx->device newBufferWithBytes:page_aligned_ptr
                                         length:page_aligned_len
                                        options:MTLResourceStorageModeShared];
            zero_copy = false;
        }
        if (b == nil) return nullptr;
        if (out_is_zero_copy) *out_is_zero_copy = zero_copy;

        auto * out = new QvMetalBuffer();
        out->mtl_buf  = b;
        out->byte_len = page_aligned_len;
        return out;
    }
}

void qv_metal_buffer_destroy(QvMetalBuffer * buf) {
    if (!buf) return;
    @autoreleasepool {
        buf->mtl_buf = nil;
        delete buf;
    }
}

void * qv_metal_buffer_contents(QvMetalBuffer * buf) {
    return (buf && buf->mtl_buf) ? [buf->mtl_buf contents] : nullptr;
}

size_t qv_metal_buffer_len(const QvMetalBuffer * buf) {
    return buf ? buf->byte_len : 0;
}

bool qv_metal_cmd_begin(QvMetalContext * ctx, char * err_buf, size_t err_cap) {
    if (!ctx) {
        set_err(err_buf, err_cap, "null QvMetalContext");
        return false;
    }
    @autoreleasepool {
        if (ctx->batch_depth == 0) {
            ctx->active_cb = [ctx->queue commandBuffer];
            if (ctx->active_cb == nil) {
                set_err(err_buf, err_cap, "Failed to allocate MTLCommandBuffer");
                return false;
            }
            ctx->active_enc = [ctx->active_cb computeCommandEncoder];
            if (ctx->active_enc == nil) {
                ctx->active_cb = nil;
                set_err(err_buf, err_cap, "Failed to allocate MTLComputeCommandEncoder");
                return false;
            }
        }
        ctx->batch_depth += 1;
        return true;
    }
}

bool qv_metal_cmd_commit(
    QvMetalContext * ctx,
    bool             wait_until_completed,
    char *           err_buf,
    size_t           err_cap)
{
    if (!ctx || ctx->batch_depth <= 0) {
        set_err(err_buf, err_cap, "qv_metal_cmd_commit called with no active batch");
        return false;
    }
    @autoreleasepool {
        ctx->batch_depth -= 1;
        if (ctx->batch_depth > 0) {
            return true;
        }
        id<MTLComputeCommandEncoder> enc = ctx->active_enc;
        id<MTLCommandBuffer> cb          = ctx->active_cb;
        ctx->active_enc = nil;
        ctx->active_cb  = nil;

        [enc endEncoding];
        [cb commit];
        if (wait_until_completed) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                std::string msg = "Metal command buffer execution failed";
                if (cb.error) {
                    msg += ": ";
                    msg += cb.error.localizedDescription.UTF8String;
                }
                set_err_str(err_buf, err_cap, msg);
                return false;
            }
        }
        return true;
    }
}

// ============================================================================
// QuixiCore-Metal (tk_launch.h) operations
// ============================================================================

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
    char *           err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        QvBufSlice s_table = slice_of(table_buf, table_off);
        QvBufSlice s_ids   = slice_of(ids_buf, ids_off);
        QvBufSlice s_add   = use_add ? slice_of(add_buf, add_off) : s_table;
        QvBufSlice s_out   = slice_of(out_buf, out_off);

        tk::launch_quantized_embedding(
            e, s_table, s_ids, s_add, s_out,
            vocab_rows, cols, n_tokens, scale, use_add,
            ggml_type_str(table_type), "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_q4_0_up_gate_gelu(
    QvMetalContext * ctx,
    QvMetalBuffer *  out_buf,  size_t out_off,
    QvMetalBuffer *  up_buf,   size_t up_off,
    QvMetalBuffer *  gate_buf, size_t gate_off,
    QvMetalBuffer *  x_buf,    size_t x_off,
    int32_t          n_out,
    int32_t          k_in,
    char *           err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        tk::launch_qgemv_q4_0_f32_up_gate_gelu(
            e,
            slice_of(out_buf, out_off),
            slice_of(up_buf, up_off),
            slice_of(gate_buf, gate_off),
            slice_of(x_buf, x_off),
            n_out, k_in);
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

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
    char *           err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        tk::launch_qgemv_q4_0_f32_qkv(
            e,
            slice_of(q_out, q_off),
            slice_of(k_out, k_off),
            slice_of(v_out, v_off),
            slice_of(qw, qw_off),
            slice_of(kw, kw_off),
            slice_of(vw, vw_off),
            slice_of(x_buf, x_off),
            n_q, n_kv, k_in);
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_logits_softcap_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,   size_t x_off,
    QvMetalBuffer *  out_buf, size_t out_off,
    uint32_t         n_elems,
    float            cap,
    char *           err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        tk::launch_logits_softcap(
            e, slice_of(x_buf, x_off), slice_of(out_buf, out_off),
            n_elems, cap, "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_argmax_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  logits_buf, size_t logits_off,
    QvMetalBuffer *  out_i32,    size_t out_off,
    int32_t          rows,
    int32_t          vocab_size,
    char *           err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        tk::launch_argmax(
            e, slice_of(logits_buf, logits_off), slice_of(out_i32, out_off),
            rows, vocab_size, "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_audio_conv1d_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,      size_t x_off,
    QvMetalBuffer *  weight_buf, size_t weight_off,
    QvMetalBuffer *  bias_buf,   size_t bias_off,
    QvMetalBuffer *  out_buf,    size_t out_off,
    int32_t B, int32_t T, int32_t C, int32_t OT, int32_t O, int32_t K,
    int32_t stride, int32_t padding, int32_t dilation, bool has_bias,
    char * err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        QvBufSlice s_x = slice_of(x_buf, x_off);
        QvBufSlice s_w = slice_of(weight_buf, weight_off);
        QvBufSlice s_b = has_bias ? slice_of(bias_buf, bias_off) : s_x;
        QvBufSlice s_o = slice_of(out_buf, out_off);

        tk::launch_audio_conv1d(
            e, s_x, s_w, s_b, s_o,
            B, T, C, OT, O, K, stride, padding, dilation, has_bias ? 1 : 0, "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_audio_depthwise_conv1d_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  x_buf,      size_t x_off,
    QvMetalBuffer *  weight_buf, size_t weight_off,
    QvMetalBuffer *  bias_buf,   size_t bias_off,
    QvMetalBuffer *  out_buf,    size_t out_off,
    int32_t B, int32_t T, int32_t C, int32_t OT, int32_t K,
    int32_t stride, int32_t padding, int32_t dilation,
    bool has_bias, int32_t activation,
    char * err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        QvBufSlice s_x = slice_of(x_buf, x_off);
        QvBufSlice s_w = slice_of(weight_buf, weight_off);
        QvBufSlice s_b = has_bias ? slice_of(bias_buf, bias_off) : s_x;
        QvBufSlice s_o = slice_of(out_buf, out_off);

        tk::launch_audio_depthwise_conv1d(
            e, s_x, s_w, s_b, s_o,
            B, T, C, OT, K, stride, padding, dilation, has_bias ? 1 : 0, activation, "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_qcm_audio_relative_attention_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  q_buf,       size_t q_off,
    QvMetalBuffer *  k_buf,       size_t k_off,
    QvMetalBuffer *  v_buf,       size_t v_off,
    QvMetalBuffer *  rel_k_buf,   size_t rel_k_off,
    QvMetalBuffer *  scale_buf,   size_t scale_off,
    QvMetalBuffer *  lengths_buf, size_t lengths_off,
    QvMetalBuffer *  out_buf,     size_t out_off,
    int32_t B, int32_t T, int32_t H, int32_t D, int32_t P,
    int32_t chunk_size, int32_t left_context, int32_t right_context,
    float q_scale, float k_scale, float softcap,
    char * err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        QvTkEncoder e(ctx, se.enc);
        tk::launch_audio_relative_attention(
            e,
            slice_of(q_buf, q_off),
            slice_of(k_buf, k_off),
            slice_of(v_buf, v_off),
            slice_of(rel_k_buf, rel_k_off),
            slice_of(scale_buf, scale_off),
            slice_of(lengths_buf, lengths_off),
            slice_of(out_buf, out_off),
            B, T, H, D, P, chunk_size, left_context, right_context,
            q_scale, k_scale, softcap, "float32");
        if (!e.ok) {
            set_err_str(err_buf, err_cap, e.err_msg);
            return false;
        }
        return se.finish(err_buf, err_cap);
    }
}

// ============================================================================
// llama.cpp (ggml-metal) operations
// ============================================================================

bool qv_metal_get_rows(
    QvMetalContext * ctx,
    QvMetalBuffer *  weight_buf, size_t weight_off,
    QvGgmlType       weight_type,
    int32_t          ne00,
    int32_t          ne01,
    QvMetalBuffer *  idx_i32_buf, size_t idx_off,
    int32_t          n_tokens,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    char *           err_buf, size_t err_cap)
{
    if (n_tokens <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = std::string("kernel_get_rows_") + ggml_type_str(weight_type);
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb01 = ggml_row_bytes(weight_type, ne00);
        const uint64_t nb02 = nb01 * static_cast<uint64_t>(ne01);
        const uint64_t nb1  = static_cast<uint64_t>(ne00) * sizeof(float);

        ggml_metal_kargs_get_rows args = {
            /*.ne00t =*/ ggml_is_quant(weight_type) ? (ne00 / 16) : ne00,
            /*.ne00  =*/ ne00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb02,
            /*.ne10  =*/ n_tokens,
            /*.nb10  =*/ sizeof(int32_t),
            /*.nb11  =*/ static_cast<uint64_t>(n_tokens) * sizeof(int32_t),
            /*.nb12  =*/ static_cast<uint64_t>(n_tokens) * sizeof(int32_t),
            /*.nb1   =*/ nb1,
            /*.nb2   =*/ nb1 * static_cast<uint64_t>(n_tokens),
            /*.nb3   =*/ nb1 * static_cast<uint64_t>(n_tokens),
        };

        const int max_th = static_cast<int>(pso.maxTotalThreadsPerThreadgroup);
        const int nth    = std::max(1, std::min(args.ne00t, max_th));
        const int nw0    = (args.ne00t + nth - 1) / nth;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:weight_buf->mtl_buf offset:weight_off atIndex:1];
        [se.enc setBuffer:idx_i32_buf->mtl_buf offset:idx_off atIndex:2];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(nw0 * n_tokens), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_mul_mat(
    QvMetalContext * ctx,
    QvMetalBuffer *  src0_buf, size_t src0_off,
    QvGgmlType       src0_type,
    int32_t ne00, int32_t ne01, int32_t ne02, int32_t ne03,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off,
    int32_t ne11, int32_t ne12, int32_t ne13,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    char *           err_buf, size_t err_cap)
{
    if (ne11 <= 0 || ne01 <= 0 || ne00 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        const uint64_t nb00 = ggml_type_bytes(src0_type);
        const uint64_t nb01 = ggml_row_bytes(src0_type, ne00);
        const uint64_t nb02 = nb01 * static_cast<uint64_t>(ne01);
        const uint64_t nb03 = nb02 * static_cast<uint64_t>(ne02);

        const int32_t  ne10 = ne00;
        const uint64_t nb10 = sizeof(float);
        const uint64_t nb11 = static_cast<uint64_t>(ne10) * sizeof(float);
        const uint64_t nb12 = nb11 * static_cast<uint64_t>(ne11);
        const uint64_t nb13 = nb12 * static_cast<uint64_t>(ne12);

        const int32_t ne0 = ne01;
        const int32_t ne1 = ne11;
        const int16_t r2  = static_cast<int16_t>(ne12 / ne02);
        const int16_t r3  = static_cast<int16_t>(ne13 / ne03);

        // Use simdgroup MMA mat-mat for larger token batches when K is 32-element block aligned
        const bool can_use_mm = (ne11 >= 2) &&
            (ne00 % 32 == 0) &&
            (ne00 >= 64) &&
            (src0_type == QV_GGML_F32 || src0_type == QV_GGML_F16 || src0_type == QV_GGML_BF16 ||
             src0_type == QV_GGML_Q4_0 || src0_type == QV_GGML_Q8_0 || src0_type == QV_GGML_Q6_K);

        if (can_use_mm) {
            const bool bc_inp = (ne00 % 32 != 0);
            const bool bc_out = (ne0 % 64 != 0) || (ne1 % 32 != 0);
            const int16_t ne12_s = static_cast<int16_t>(ne12);
            const int16_t ne13_s = static_cast<int16_t>(ne13);

            std::string base = std::string("kernel_mul_mm_") + ggml_type_str(src0_type) + "_f32";
            char key_buf[256];
            std::snprintf(key_buf, sizeof(key_buf),
                          "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d",
                          base.c_str(), bc_inp ? 1 : 0, bc_out ? 1 : 0,
                          ne12_s, ne13_s, r2, r3);

            MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&bc_inp type:MTLDataTypeBool  atIndex:(FC_MUL_MM + 0)];
            [cv setConstantValue:&bc_out type:MTLDataTypeBool  atIndex:(FC_MUL_MM + 1)];
            [cv setConstantValue:&ne12_s type:MTLDataTypeShort atIndex:(FC_MUL_MM + 2)];
            [cv setConstantValue:&ne13_s type:MTLDataTypeShort atIndex:(FC_MUL_MM + 3)];
            [cv setConstantValue:&r2     type:MTLDataTypeShort atIndex:(FC_MUL_MM + 4)];
            [cv setConstantValue:&r3     type:MTLDataTypeShort atIndex:(FC_MUL_MM + 5)];

            std::string pso_err;
            id<MTLComputePipelineState> pso = ctx->get_pso(base, key_buf, cv, &pso_err);
            if (pso == nil) {
                set_err_str(err_buf, err_cap, pso_err);
                return false;
            }

            ggml_metal_kargs_mul_mm args = {
                /*.ne00 =*/ ne00,
                /*.ne02 =*/ ne02,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.ne12 =*/ ne12,
                /*.nb10 =*/ nb10,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nb13 =*/ nb13,
                /*.ne0  =*/ ne0,
                /*.ne1  =*/ ne1,
                /*.r2   =*/ r2,
                /*.r3   =*/ r3,
            };

            const int nr0 = 64;
            const int nr1 = 32;
            const int nsg = 4;
            const size_t smem = bc_out ? 8192 : (4096 + 2048);

            [se.enc setComputePipelineState:pso];
            [se.enc setBytes:&args length:sizeof(args) atIndex:0];
            [se.enc setBuffer:src0_buf->mtl_buf offset:src0_off atIndex:1];
            [se.enc setBuffer:src1_f32_buf->mtl_buf offset:src1_off atIndex:2];
            [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:3];
            [se.enc setThreadgroupMemoryLength:smem atIndex:0];
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ne11 + nr1 - 1) / nr1),
                                                     static_cast<NSUInteger>((ne01 + nr0 - 1) / nr0),
                                                     static_cast<NSUInteger>(ne12 * ne13))
                   threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(nsg), 1)];

            return se.finish(err_buf, err_cap);
        }

        // Mat-vec kernel (handles M == 1 and arbitrary M fallback cleanly)
        int nsg = 2;
        int nr0 = 4;
        int nr1 = 1;
        size_t smem = 0;
        const char * suffix = "";
        bool split = false;

        switch (src0_type) {
            case QV_GGML_F32:
            case QV_GGML_F16:
            case QV_GGML_BF16:
                if (ne00 < 32) {
                    nsg = 1; nr0 = 32; nr1 = 1; suffix = "_short";
                } else {
                    nsg = std::min(4, (ne00 + 127) / 128);
                    nr0 = 2; nr1 = 1;
                    smem = 32 * sizeof(float) * static_cast<size_t>(nr0);
                    suffix = (ne00 % 4 == 0) ? "_4" : "";
                }
                break;
            case QV_GGML_Q4_0:
                nsg = N_SG_Q4_0; nr0 = N_R0_Q4_0;
                break;
            case QV_GGML_Q8_0:
                nsg = N_SG_Q8_0; nr0 = N_R0_Q8_0;
                smem = 32 * sizeof(float) * N_R0_Q8_0;
                break;
            case QV_GGML_Q6_K:
                nsg = N_SG_Q6_K; nr0 = N_R0_Q6_K;
                break;
            default:
                set_err(err_buf, err_cap, "Unsupported src0_type in qv_metal_mul_mat");
                return false;
        }

        const int16_t nsg_s  = static_cast<int16_t>(nsg);
        const int16_t ne12_s = static_cast<int16_t>(ne12);

        std::string base = std::string("kernel_mul_mv_") + ggml_type_str(src0_type) + "_f32" + suffix;
        char key_buf[256];
        std::snprintf(key_buf, sizeof(key_buf),
                      "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d",
                      base.c_str(), nsg, ne12, r2, r3, split ? 1 : 0);

        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&nsg_s  type:MTLDataTypeShort atIndex:(FC_MUL_MV + 0)];
        [cv setConstantValue:&ne12_s type:MTLDataTypeShort atIndex:(FC_MUL_MV + 2)];
        [cv setConstantValue:&r2     type:MTLDataTypeShort atIndex:(FC_MUL_MV + 3)];
        [cv setConstantValue:&r3     type:MTLDataTypeShort atIndex:(FC_MUL_MV + 4)];
        [cv setConstantValue:&split  type:MTLDataTypeBool  atIndex:(FC_MUL_MV + 5)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, key_buf, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        ggml_metal_kargs_mul_mv args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nr0  =*/ nr0,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src0_buf->mtl_buf offset:src0_off atIndex:1];
        [se.enc setBuffer:src1_f32_buf->mtl_buf offset:src1_off atIndex:2];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:3];
        if (smem > 0) {
            [se.enc setThreadgroupMemoryLength:smem atIndex:0];
        }

        int gx = 0;
        if (src0_type == QV_GGML_F32 || src0_type == QV_GGML_F16 ||
            src0_type == QV_GGML_BF16 || src0_type == QV_GGML_Q8_0) {
            gx = (ne01 + nr0 - 1) / nr0;
        } else {
            gx = (ne01 + nr0 * nsg - 1) / (nr0 * nsg);
        }
        const int gy = (ne11 + nr1 - 1) / nr1;
        const int gz = ne12 * ne13;

        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gx),
                                                 static_cast<NSUInteger>(gy),
                                                 static_cast<NSUInteger>(gz))
               threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(nsg), 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_rms_norm_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,    size_t src_off,
    QvMetalBuffer *  weight_f32_buf, size_t weight_off,
    QvMetalBuffer *  dst_f32_buf,    size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   eps,
    char *  err_buf, size_t err_cap)
{
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        const bool has_weight = (weight_f32_buf != nullptr);
        const char * suffix   = (ne00 % 4 == 0) ? "_4" : "";
        std::string base      = has_weight
            ? (std::string("kernel_rms_norm_mul_f32") + suffix)
            : (std::string("kernel_rms_norm_f32") + suffix);

        const bool use_scale = false;
        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&use_scale type:MTLDataTypeBool atIndex:(FC_NORM + 0)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb1 = static_cast<uint64_t>(ne00) * sizeof(float);
        const uint64_t nb2 = nb1 * static_cast<uint64_t>(ne01);
        const uint64_t nb3 = nb2 * static_cast<uint64_t>(ne02);

        ggml_metal_kargs_norm args = {};
        args.ne00   = ne00;
        args.ne00_t = (ne00 % 4 == 0) ? (ne00 / 4) : ne00;
        args.nb1    = nb1;
        args.nb2    = nb2;
        args.nb3    = nb3;
        args.eps    = eps;
        args.nef1[0] = ne01; args.nef2[0] = ne02; args.nef3[0] = 1;
        args.nbf1[0] = nb1;  args.nbf2[0] = nb2;  args.nbf3[0] = nb3;
        args.scale  = 1.0f;

        if (has_weight) {
            // Weight is 1D [ne00] -> broadcast across ne01, ne02
            args.nef1[1] = 1; args.nef2[1] = 1; args.nef3[1] = 1;
            args.nbf1[1] = nb1; args.nbf2[1] = nb1; args.nbf3[1] = nb1;
        }

        const int max_th = static_cast<int>(pso.maxTotalThreadsPerThreadgroup);
        int nth = 32;
        while (nth < args.ne00_t && nth < max_th) {
            nth *= 2;
        }
        nth = std::min(nth, max_th);
        nth = std::min(nth, ((args.ne00_t + 31) / 32) * 32);

        id<MTLBuffer> w_mtl = has_weight ? weight_f32_buf->mtl_buf : src_f32_buf->mtl_buf;
        size_t        w_off = has_weight ? weight_off : src_off;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:w_mtl offset:w_off atIndex:2];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:3];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:4];
        [se.enc setThreadgroupMemoryLength:(32 * sizeof(float)) atIndex:0];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ne01),
                                                 static_cast<NSUInteger>(ne02),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_layer_norm_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,    size_t src_off,
    QvMetalBuffer *  weight_f32_buf, size_t weight_off,
    QvMetalBuffer *  bias_f32_buf,   size_t bias_off,
    QvMetalBuffer *  dst_f32_buf,    size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   eps,
    char *  err_buf, size_t err_cap)
{
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        const bool has_w = (weight_f32_buf != nullptr);
        const bool has_b = (has_w && bias_f32_buf != nullptr);
        const char * suffix = (ne00 % 4 == 0) ? "_4" : "";

        std::string base;
        if (has_b) {
            base = std::string("kernel_norm_mul_add_f32") + suffix;
        } else if (has_w) {
            base = std::string("kernel_norm_mul_f32") + suffix;
        } else {
            base = std::string("kernel_norm_f32") + suffix;
        }

        const bool use_scale = false;
        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&use_scale type:MTLDataTypeBool atIndex:(FC_NORM + 0)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb1 = static_cast<uint64_t>(ne00) * sizeof(float);
        const uint64_t nb2 = nb1 * static_cast<uint64_t>(ne01);
        const uint64_t nb3 = nb2 * static_cast<uint64_t>(ne02);

        ggml_metal_kargs_norm args = {};
        args.ne00   = ne00;
        args.ne00_t = (ne00 % 4 == 0) ? (ne00 / 4) : ne00;
        args.nb1    = nb1;
        args.nb2    = nb2;
        args.nb3    = nb3;
        args.eps    = eps;
        args.nef1[0] = ne01; args.nef2[0] = ne02; args.nef3[0] = 1;
        args.nbf1[0] = nb1;  args.nbf2[0] = nb2;  args.nbf3[0] = nb3;
        args.scale  = 1.0f;

        if (has_w) {
            args.nef1[1] = 1; args.nef2[1] = 1; args.nef3[1] = 1;
            args.nbf1[1] = nb1; args.nbf2[1] = nb1; args.nbf3[1] = nb1;
        }
        if (has_b) {
            args.nef1[2] = 1; args.nef2[2] = 1; args.nef3[2] = 1;
            args.nbf1[2] = nb1; args.nbf2[2] = nb1; args.nbf3[2] = nb1;
        }

        const int max_th = static_cast<int>(pso.maxTotalThreadsPerThreadgroup);
        int nth = 32;
        while (nth < args.ne00_t && nth < max_th) {
            nth *= 2;
        }
        nth = std::min(nth, max_th);
        nth = std::min(nth, ((args.ne00_t + 31) / 32) * 32);

        id<MTLBuffer> w_mtl = has_w ? weight_f32_buf->mtl_buf : src_f32_buf->mtl_buf;
        size_t        w_off = has_w ? weight_off : src_off;
        id<MTLBuffer> b_mtl = has_b ? bias_f32_buf->mtl_buf : src_f32_buf->mtl_buf;
        size_t        b_off = has_b ? bias_off : src_off;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:w_mtl offset:w_off atIndex:2];
        [se.enc setBuffer:b_mtl offset:b_off atIndex:3];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:4];
        [se.enc setThreadgroupMemoryLength:(32 * sizeof(float)) atIndex:0];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ne01),
                                                 static_cast<NSUInteger>(ne02),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_rope_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf,          size_t src_off,
    QvMetalBuffer *  pos_i32_buf,          size_t pos_off,
    QvMetalBuffer *  freq_factors_f32_buf, size_t freq_factors_off,
    QvMetalBuffer *  dst_f32_buf,          size_t dst_off,
    int32_t head_dim, int32_t n_heads, int32_t n_tokens,
    int32_t n_dims, bool is_neox,
    int32_t n_ctx_orig, float freq_base, float freq_scale,
    float ext_factor, float attn_factor, float beta_fast, float beta_slow,
    char * err_buf, size_t err_cap)
{
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = is_neox ? "kernel_rope_neox_f32" : "kernel_rope_norm_f32";
        std::string key  = base + "_imrope=0_is_back=0";

        const bool is_imrope = false;
        const bool is_back   = false;
        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&is_imrope type:MTLDataTypeBool atIndex:(FC_ROPE + 0)];
        [cv setConstantValue:&is_back   type:MTLDataTypeBool atIndex:(FC_ROPE + 1)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, key, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb0 = sizeof(float);
        const uint64_t nb1 = static_cast<uint64_t>(head_dim) * sizeof(float);
        const uint64_t nb2 = nb1 * static_cast<uint64_t>(n_heads);
        const uint64_t nb3 = nb2 * static_cast<uint64_t>(n_tokens);

        const bool inplace  = (src_f32_buf->mtl_buf == dst_f32_buf->mtl_buf) && (src_off == dst_off);
        const bool has_src2 = (freq_factors_f32_buf != nullptr);

        ggml_metal_kargs_rope args = {
            /*.ne00        =*/ head_dim,
            /*.ne01        =*/ n_heads,
            /*.ne02        =*/ n_tokens,
            /*.ne03        =*/ 1,
            /*.nb00        =*/ nb0,
            /*.nb01        =*/ nb1,
            /*.nb02        =*/ nb2,
            /*.nb03        =*/ nb3,
            /*.ne0         =*/ head_dim,
            /*.ne1         =*/ n_heads,
            /*.ne2         =*/ n_tokens,
            /*.ne3         =*/ 1,
            /*.nb0         =*/ nb0,
            /*.nb1         =*/ nb1,
            /*.nb2         =*/ nb2,
            /*.nb3         =*/ nb3,
            /*.n_past      =*/ 0,
            /*.n_dims      =*/ n_dims,
            /*.n_offs      =*/ 0,
            /*.n_ctx_orig  =*/ n_ctx_orig,
            /*.freq_base   =*/ freq_base,
            /*.freq_scale  =*/ freq_scale,
            /*.ext_factor  =*/ ext_factor,
            /*.attn_factor =*/ attn_factor,
            /*.beta_fast   =*/ beta_fast,
            /*.beta_slow   =*/ beta_slow,
            /*.sect_0      =*/ 0,
            /*.sect_1      =*/ 0,
            /*.sect_2      =*/ 0,
            /*.sect_3      =*/ 0,
            /*.src2        =*/ has_src2,
            /*.inplace     =*/ inplace,
        };

        const int nth = std::min(1024, head_dim);
        id<MTLBuffer> s2_mtl = has_src2 ? freq_factors_f32_buf->mtl_buf : src_f32_buf->mtl_buf;
        size_t        s2_off = has_src2 ? freq_factors_off : src_off;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:pos_i32_buf->mtl_buf offset:pos_off atIndex:2];
        [se.enc setBuffer:s2_mtl offset:s2_off atIndex:3];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_heads),
                                                 static_cast<NSUInteger>(n_tokens),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_cpy(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_buf, size_t src_off, QvGgmlType src_type,
    int32_t ne00, int32_t ne01, int32_t ne02,
    uint64_t nb00, uint64_t nb01, uint64_t nb02,
    QvMetalBuffer *  dst_buf, size_t dst_off, QvGgmlType dst_type,
    int32_t ne0, int32_t ne1, int32_t ne2,
    uint64_t nb0, uint64_t nb1, uint64_t nb2,
    char * err_buf, size_t err_cap)
{
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = std::string("kernel_cpy_") + ggml_type_str(src_type) + "_" + ggml_type_str(dst_type);
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        int64_t nk0 = ne00;
        if (ggml_is_quant(src_type)) {
            nk0 = ne00 / 16;
        } else if (ggml_is_quant(dst_type)) {
            nk0 = ne00 / static_cast<int64_t>(ggml_blck_size(dst_type));
        }

        int nth   = static_cast<int>(std::min<int64_t>(nk0 * ne01, 256));
        int nrptg = 1;
        if (!ggml_is_quant(src_type) && !ggml_is_quant(dst_type)) {
            if (nth > nk0) {
                nrptg = static_cast<int>((nth + nk0 - 1) / nk0);
                nth   = static_cast<int>(nk0);
                if (nrptg * nth > 256) {
                    nrptg--;
                }
            }
        }
        nth = std::max(1, std::min<int>(nth, static_cast<int>(nk0)));

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ nk0,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ 1,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb02 * static_cast<uint64_t>(ne02),
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ 1,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb2 * static_cast<uint64_t>(ne2),
        };

        const int nw0 = (nrptg == 1) ? static_cast<int>((nk0 + nth - 1) / nth) : 1;
        const int gx  = nw0 * ((ne01 + nrptg - 1) / nrptg);

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:dst_buf->mtl_buf offset:dst_off atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gx),
                                                 static_cast<NSUInteger>(ne02),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth),
                                                 static_cast<NSUInteger>(nrptg),
                                                 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_flash_attn_f16(
    QvMetalContext * ctx,
    QvMetalBuffer *  q_f32_buf,    size_t q_off,
    QvMetalBuffer *  k_f16_buf,    size_t k_off,
    QvMetalBuffer *  v_f16_buf,    size_t v_off,
    QvMetalBuffer *  mask_f16_buf, size_t mask_off,
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    int32_t head_dim_k,
    int32_t head_dim_v,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t n_tokens,
    int32_t n_kv_aligned,
    float   scale,
    float   logit_softcap,
    char *  err_buf, size_t err_cap)
{
    if (n_tokens <= 0) return true;
    if (n_kv_aligned <= 0 || (n_kv_aligned % 32 != 0)) {
        set_err(err_buf, err_cap, "qv_metal_flash_attn_f16 requires n_kv_aligned > 0 and divisible by 32");
        return false;
    }

    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        // Baseline Q=1 un-suffixed instantiation in fa_vec_f16.metal
        char base_buf[128];
        std::snprintf(base_buf, sizeof(base_buf),
                      "kernel_flash_attn_ext_vec_f16_dk%d_dv%d",
                      head_dim_k, head_dim_v);

        const bool has_mask   = (mask_f16_buf != nullptr);
        const bool has_sinks  = false;
        const bool has_bias   = false;
        const bool has_scap   = (logit_softcap > 0.0f);
        const bool has_kvpad  = false; // n_kv_aligned % 32 == 0
        const bool has_sparse = false;
        const bool has_rows   = false;

        const uint64_t nb01 = static_cast<uint64_t>(n_head_q) * static_cast<uint64_t>(head_dim_k) * sizeof(float);
        const uint64_t nb02 = static_cast<uint64_t>(head_dim_k) * sizeof(float);
        const uint64_t nb03 = nb01 * static_cast<uint64_t>(n_tokens);

        const uint64_t nb11 = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim_k) * sizeof(uint16_t);
        const uint64_t nb12 = static_cast<uint64_t>(head_dim_k) * sizeof(uint16_t);
        const uint64_t nb13 = nb11 * static_cast<uint64_t>(n_kv_aligned);

        const uint64_t nb21 = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim_v) * sizeof(uint16_t);
        const uint64_t nb22 = static_cast<uint64_t>(head_dim_v) * sizeof(uint16_t);
        const uint64_t nb23 = nb21 * static_cast<uint64_t>(n_kv_aligned);

        const int32_t ns10 = n_head_kv * head_dim_k;
        const int32_t ns20 = n_head_kv * head_dim_v;

        // Use single workgroup (`nsg <= 4`) for short/medium KV caches (< 2048, zero temp buffer, zero reduce pass),
        // or 32 workgroups + parallel SIMD reduce (`NWG == 32 == simdgroup_size`) when n_kv_aligned >= 2048.
        const int32_t nwg = (n_kv_aligned >= 2048) ? 32 : 1;
        int32_t       nsg = 1;
        while (2 * nwg * nsg * OP_FLASH_ATTN_EXT_VEC_NCPSG < n_kv_aligned && nsg < 4) {
            nsg *= 2;
        }

        char key_buf[256];
        std::snprintf(key_buf, sizeof(key_buf),
                      "%s_m=%d_sc=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
                      base_buf, has_mask ? 1 : 0, has_scap ? 1 : 0,
                      ns10, ns20, nsg, nwg);

        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&has_mask   type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 0)];
        [cv setConstantValue:&has_sinks  type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 1)];
        [cv setConstantValue:&has_bias   type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 2)];
        [cv setConstantValue:&has_scap   type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 3)];
        [cv setConstantValue:&has_kvpad  type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 4)];
        [cv setConstantValue:&has_sparse type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 5)];
        [cv setConstantValue:&has_rows   type:MTLDataTypeBool atIndex:(FC_FLASH_ATTN_EXT_VEC + 6)];
        [cv setConstantValue:&ns10       type:MTLDataTypeInt  atIndex:(FC_FLASH_ATTN_EXT_VEC + 20)];
        [cv setConstantValue:&ns20       type:MTLDataTypeInt  atIndex:(FC_FLASH_ATTN_EXT_VEC + 21)];
        [cv setConstantValue:&nsg        type:MTLDataTypeInt  atIndex:(FC_FLASH_ATTN_EXT_VEC + 22)];
        [cv setConstantValue:&nwg        type:MTLDataTypeInt  atIndex:(FC_FLASH_ATTN_EXT_VEC + 23)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base_buf, key_buf, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb31 = static_cast<uint64_t>(n_kv_aligned) * sizeof(uint16_t);
        const uint64_t nb32 = nb31 * static_cast<uint64_t>(n_tokens);

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01            =*/ n_tokens,
            /*.ne02            =*/ n_head_q,
            /*.ne03            =*/ 1,
            /*.nb01            =*/ nb01,
            /*.nb02            =*/ nb02,
            /*.nb03            =*/ nb03,
            /*.ne11            =*/ n_kv_aligned,
            /*.ne_12_2         =*/ n_head_kv,
            /*.ne_12_3         =*/ 1,
            /*.ns10            =*/ ns10,
            /*.nb11            =*/ nb11,
            /*.nb12            =*/ nb12,
            /*.nb13            =*/ nb13,
            /*.ns20            =*/ ns20,
            /*.nb21            =*/ nb21,
            /*.nb22            =*/ nb22,
            /*.nb23            =*/ nb23,
            /*.ne31            =*/ n_tokens,
            /*.ne32            =*/ 1,
            /*.ne33            =*/ 1,
            /*.nb31            =*/ nb31,
            /*.nb32            =*/ nb32,
            /*.nb33            =*/ nb32,
            /*.ne1             =*/ n_head_q,
            /*.ne2             =*/ n_tokens,
            /*.ne3             =*/ 1,
            /*.scale           =*/ scale,
            /*.max_bias        =*/ 0.0f,
            /*.m0              =*/ 0.0f,
            /*.m1              =*/ 0.0f,
            /*.n_head_log2     =*/ 0,
            /*.logit_softcap   =*/ logit_softcap,
            /*.n_kv_max_padded =*/ n_kv_aligned,
        };

        const size_t dk_pad = static_cast<size_t>(((head_dim_k + 127) / 128) * 128);
        const size_t dv_pad = static_cast<size_t>(((head_dim_v + 127) / 128) * 128);
        const size_t smem_half = (dk_pad + 4 * OP_FLASH_ATTN_EXT_VEC_NCPSG + 2 * dv_pad) * static_cast<size_t>(nsg);
        const size_t smem = ((smem_half * sizeof(uint16_t) + 15) / 16) * 16;

        id<MTLBuffer> m_mtl = has_mask ? mask_f16_buf->mtl_buf : q_f32_buf->mtl_buf;
        size_t        m_off = has_mask ? mask_off : q_off;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:q_f32_buf->mtl_buf offset:q_off atIndex:1];
        [se.enc setBuffer:k_f16_buf->mtl_buf offset:k_off atIndex:2];
        [se.enc setBuffer:v_f16_buf->mtl_buf offset:v_off atIndex:3];
        [se.enc setBuffer:m_mtl offset:m_off atIndex:4];
        [se.enc setBuffer:q_f32_buf->mtl_buf offset:q_off atIndex:5]; // sinks unused
        [se.enc setBuffer:q_f32_buf->mtl_buf offset:q_off atIndex:6]; // pad unused
        [se.enc setBuffer:q_f32_buf->mtl_buf offset:q_off atIndex:8]; // idx unused

        if (nwg == 1) {
            [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:7];
            [se.enc setThreadgroupMemoryLength:smem atIndex:0];
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tokens),
                                                     static_cast<NSUInteger>(n_head_q),
                                                     1)
                   threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(nsg), 1)];
        } else {
            const int32_t nrows = n_head_q * n_tokens;
            const size_t tmp_bytes =
                static_cast<size_t>(nrows) * static_cast<size_t>(nwg) *
                (static_cast<size_t>(head_dim_v) + 2) * sizeof(float);
            id<MTLBuffer> tmp_buf = ctx->ensure_fa_tmp(tmp_bytes);
            if (tmp_buf == nil) {
                set_err(err_buf, err_cap, "Failed to allocate FA reduce scratch buffer");
                return false;
            }

            [se.enc setBuffer:tmp_buf offset:0 atIndex:7];
            [se.enc setThreadgroupMemoryLength:smem atIndex:0];
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tokens),
                                                     static_cast<NSUInteger>(n_head_q),
                                                     static_cast<NSUInteger>(nwg))
                   threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(nsg), 1)];

            char red_key[128];
            std::snprintf(red_key, sizeof(red_key),
                          "kernel_flash_attn_ext_vec_reduce_dv=%d_nwg=%d",
                          head_dim_v, nwg);
            MTLFunctionConstantValues * rcv = [[MTLFunctionConstantValues alloc] init];
            [rcv setConstantValue:&head_dim_v type:MTLDataTypeInt atIndex:(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)];
            [rcv setConstantValue:&nwg        type:MTLDataTypeInt atIndex:(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)];

            id<MTLComputePipelineState> rpso =
                ctx->get_pso("kernel_flash_attn_ext_vec_reduce", red_key, rcv, &pso_err);
            if (rpso == nil) {
                set_err_str(err_buf, err_cap, pso_err);
                return false;
            }

            ggml_metal_kargs_flash_attn_ext_vec_reduce rargs = { nrows };
            [se.enc setComputePipelineState:rpso];
            [se.enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [se.enc setBuffer:tmp_buf offset:0 atIndex:1];
            [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:2];
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(nrows), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * nwg), 1, 1)];
        }

        return se.finish(err_buf, err_cap);
    }
}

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
    char *           err_buf, size_t err_cap)
{
    if (n_elems <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        int16_t op_num = OP_UNARY_NUM_GELU;
        switch (op) {
            case QV_UNARY_TANH:       op_num = OP_UNARY_NUM_TANH;       break;
            case QV_UNARY_RELU:       op_num = OP_UNARY_NUM_RELU;       break;
            case QV_UNARY_SIGMOID:    op_num = OP_UNARY_NUM_SIGMOID;    break;
            case QV_UNARY_GELU:       op_num = OP_UNARY_NUM_GELU;       break;
            case QV_UNARY_GELU_ERF:   op_num = OP_UNARY_NUM_GELU_ERF;   break;
            case QV_UNARY_GELU_QUICK: op_num = OP_UNARY_NUM_GELU_QUICK; break;
            case QV_UNARY_SILU:       op_num = OP_UNARY_NUM_SILU;       break;
            case QV_UNARY_EXP:        op_num = OP_UNARY_NUM_EXP;        break;
            case QV_UNARY_NEG:        op_num = OP_UNARY_NUM_NEG;        break;
            case QV_UNARY_SQRT:       op_num = OP_UNARY_NUM_SQRT;       break;
            case QV_UNARY_SCALE:      op_num = OP_UNARY_NUM_SCALE;      break;
            case QV_UNARY_CLAMP:      op_num = OP_UNARY_NUM_CLAMP;      break;
        }

        const bool is_c4  = (n_elems % 4 == 0);
        const bool is_cnt = (n_elems < 32768);
        std::string base  = std::string("kernel_unary_f32_f32") + (is_c4 ? "_4" : "");
        char key_buf[128];
        std::snprintf(key_buf, sizeof(key_buf), "%s_op=%d_cnt=%d", base.c_str(), op_num, is_cnt ? 1 : 0);

        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&op_num type:MTLDataTypeShort atIndex:(FC_UNARY + 0)];
        [cv setConstantValue:&is_cnt type:MTLDataTypeBool  atIndex:(FC_UNARY + 1)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, key_buf, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const int32_t  n_vec = is_c4 ? (n_elems / 4) : n_elems;
        const uint64_t row_b = static_cast<uint64_t>(n_elems) * sizeof(float);

        ggml_metal_kargs_unary args = {
            /*.ne00  =*/ n_vec,
            /*.ne01  =*/ 1,
            /*.ne02  =*/ 1,
            /*.ne03  =*/ 1,
            /*.nb00  =*/ sizeof(float),
            /*.nb01  =*/ row_b,
            /*.nb02  =*/ row_b,
            /*.nb03  =*/ row_b,
            /*.ne0   =*/ n_vec,
            /*.ne1   =*/ 1,
            /*.ne2   =*/ 1,
            /*.ne3   =*/ 1,
            /*.nb0   =*/ sizeof(float),
            /*.nb1   =*/ row_b,
            /*.nb2   =*/ row_b,
            /*.nb3   =*/ row_b,
            /*.slope =*/ 0.0f,
            /*.scale =*/ scale,
            /*.bias  =*/ bias,
            /*.val   =*/ 0.0f,
            /*.min   =*/ min_val,
            /*.max   =*/ max_val,
        };

        const int nth = std::max(1, std::min(256, n_vec));
        const int gx  = (n_vec + nth - 1) / nth;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gx), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_glu_f32(
    QvMetalContext * ctx,
    QvGluOp          op,
    QvMetalBuffer *  src0_f32_buf, size_t src0_off, int32_t ne00,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off,
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    int32_t          d_ff,
    int32_t          n_rows,
    bool             swapped,
    char *           err_buf, size_t err_cap)
{
    if (d_ff <= 0 || n_rows <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        const char * op_str = "geglu";
        switch (op) {
            case QV_GLU_REGLU:       op_str = "reglu";       break;
            case QV_GLU_GEGLU:       op_str = "geglu";       break;
            case QV_GLU_SWIGLU:      op_str = "swiglu";      break;
            case QV_GLU_GEGLU_ERF:   op_str = "geglu_erf";   break;
            case QV_GLU_GEGLU_QUICK: op_str = "geglu_quick"; break;
        }

        std::string base = std::string("kernel_") + op_str + "_f32";
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const bool has_src1  = (src1_f32_buf != nullptr);
        const uint64_t nb01  = static_cast<uint64_t>(ne00) * sizeof(float);
        const uint64_t nb1   = static_cast<uint64_t>(d_ff) * sizeof(float);

        ggml_metal_kargs_glu args = {
            /*.ne00  =*/ ne00,
            /*.nb01  =*/ nb01,
            /*.ne10  =*/ has_src1 ? d_ff : ne00,
            /*.nb11  =*/ has_src1 ? nb1  : nb01,
            /*.ne0   =*/ d_ff,
            /*.nb1   =*/ nb1,
            /*.i00   =*/ has_src1 ? 0 : (swapped ? d_ff : 0),
            /*.i10   =*/ has_src1 ? 0 : (swapped ? 0 : d_ff),
            /*.alpha =*/ 0.0f,
            /*.limit =*/ 0.0f,
        };

        const int max_th = static_cast<int>(pso.maxTotalThreadsPerThreadgroup);
        const int nth    = std::max(1, std::min(max_th, std::min(256, d_ff)));
        const int nk     = (d_ff + nth - 1) / nth;

        id<MTLBuffer> s1_mtl = has_src1 ? src1_f32_buf->mtl_buf : src0_f32_buf->mtl_buf;
        size_t        s1_off = has_src1 ? src1_off : src0_off;

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src0_f32_buf->mtl_buf offset:src0_off atIndex:1];
        [se.enc setBuffer:s1_mtl offset:s1_off atIndex:2];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(nk),
                                                 static_cast<NSUInteger>(n_rows),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_bin_f32(
    QvMetalContext * ctx,
    QvBinOp          op,
    QvMetalBuffer *  src0_f32_buf, size_t src0_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    QvMetalBuffer *  src1_f32_buf, size_t src1_off,
    int32_t ne10, int32_t ne11, int32_t ne12,
    QvMetalBuffer *  dst_f32_buf,  size_t dst_off,
    char *           err_buf, size_t err_cap)
{
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        const int16_t op_num = static_cast<int16_t>(op);
        const int16_t n_fuse = 1;
        const int64_t n_elem = static_cast<int64_t>(ne00) * ne01 * ne02;
        const bool    is_c4  = (ne00 % 4 == 0) && (ne10 % 4 == 0);
        const bool    is_cb  = (ne00 != ne10);
        const bool    is_rb  = (ne11 == 1 && ne12 == 1) && (n_elem < 65536);

        std::string base = std::string("kernel_bin_fuse_f32_f32_f32") + (is_c4 ? "_4" : "");
        char key_buf[128];
        std::snprintf(key_buf, sizeof(key_buf),
                      "%s_op=%d_nf=1_rb=%d_cb=%d",
                      base.c_str(), op_num, is_rb ? 1 : 0, is_cb ? 1 : 0);

        MTLFunctionConstantValues * cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&op_num type:MTLDataTypeShort atIndex:(FC_BIN + 0)];
        [cv setConstantValue:&n_fuse type:MTLDataTypeShort atIndex:(FC_BIN + 1)];
        [cv setConstantValue:&is_rb  type:MTLDataTypeBool  atIndex:(FC_BIN + 2)];
        [cv setConstantValue:&is_cb  type:MTLDataTypeBool  atIndex:(FC_BIN + 3)];

        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, key_buf, cv, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb00 = sizeof(float);
        const uint64_t nb01 = static_cast<uint64_t>(ne00) * sizeof(float);
        const uint64_t nb02 = nb01 * static_cast<uint64_t>(ne01);
        const uint64_t nb03 = nb02 * static_cast<uint64_t>(ne02);

        const uint64_t nb10 = sizeof(float);
        const uint64_t nb11 = static_cast<uint64_t>(ne10) * sizeof(float);
        const uint64_t nb12 = nb11 * static_cast<uint64_t>(ne11);
        const uint64_t nb13 = nb12 * static_cast<uint64_t>(ne12);

        ggml_metal_kargs_bin args = {};
        args.ne00 = is_c4 ? (ne00 / 4) : ne00;
        args.ne01 = ne01;
        args.ne02 = ne02;
        args.ne03 = 1;
        args.nb00 = nb00; args.nb01 = nb01; args.nb02 = nb02; args.nb03 = nb03;

        args.ne10 = is_c4 ? (ne10 / 4) : ne10;
        args.ne11 = ne11;
        args.ne12 = ne12;
        args.ne13 = 1;
        args.nb10 = nb10; args.nb11 = nb11; args.nb12 = nb12; args.nb13 = nb13;

        args.ne0  = args.ne00;
        args.ne1  = ne01;
        args.ne2  = ne02;
        args.ne3  = 1;
        args.nb0  = nb00; args.nb1  = nb01; args.nb2  = nb02; args.nb3  = nb03;
        args.offs = 0;
        args.o1[0] = static_cast<uint64_t>(src1_off);

        // NOTE: kernel_bin_fuse adds args.o1[0] inside the shader, so bind src1 at offset 0!
        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src0_f32_buf->mtl_buf offset:src0_off atIndex:1];
        [se.enc setBuffer:src1_f32_buf->mtl_buf offset:0 atIndex:2];
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:3];

        if (is_rb) {
            const int nth = std::max(1, std::min(256, args.ne0));
            const int gx  = (args.ne0 + nth - 1) / nth;
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gx),
                                                     static_cast<NSUInteger>(ne01 * ne02),
                                                     1)
                   threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];
        } else {
            const int max_th = std::min(256, static_cast<int>(pso.maxTotalThreadsPerThreadgroup));
            int nth = 1;
            while (2 * nth < args.ne0 && nth < max_th) {
                nth *= 2;
            }
            [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ne01),
                                                     static_cast<NSUInteger>(ne02),
                                                     1)
                   threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];
        }

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_softmax_f32(
    QvMetalContext * ctx,
    QvMetalBuffer *  src_f32_buf, size_t src_off,
    QvMetalBuffer *  dst_f32_buf, size_t dst_off,
    int32_t ne00, int32_t ne01, int32_t ne02,
    float   scale,
    char *  err_buf, size_t err_cap)
{
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0) return true;
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = (ne00 % 4 == 0) ? "kernel_soft_max_f32_4" : "kernel_soft_max_f32";
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb01 = static_cast<uint64_t>(ne00) * sizeof(float);
        const uint64_t nb02 = nb01 * static_cast<uint64_t>(ne01);
        const uint64_t nb03 = nb02 * static_cast<uint64_t>(ne02);

        ggml_metal_kargs_soft_max args = {
            /*.ne00        =*/ ne00,
            /*.ne01        =*/ ne01,
            /*.ne02        =*/ ne02,
            /*.nb01        =*/ nb01,
            /*.nb02        =*/ nb02,
            /*.nb03        =*/ nb03,
            /*.ne11        =*/ ne01,
            /*.ne12        =*/ ne02,
            /*.ne13        =*/ 1,
            /*.nb11        =*/ nb01,
            /*.nb12        =*/ nb02,
            /*.nb13        =*/ nb03,
            /*.nb1         =*/ nb01,
            /*.nb2         =*/ nb02,
            /*.nb3         =*/ nb03,
            /*.scale       =*/ scale,
            /*.max_bias    =*/ 0.0f,
            /*.m0          =*/ 0.0f,
            /*.m1          =*/ 0.0f,
            /*.n_head_log2 =*/ 0,
        };

        const int max_th = static_cast<int>(pso.maxTotalThreadsPerThreadgroup);
        int nth = 32;
        const int vec_len = (ne00 % 4 == 0) ? (ne00 / 4) : ne00;
        while (nth < vec_len && nth < max_th) {
            nth *= 2;
        }
        nth = std::min(nth, max_th);

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:1];
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:2]; // no mask (src1 == src0)
        [se.enc setBuffer:src_f32_buf->mtl_buf offset:src_off atIndex:3]; // no sinks (src2 == src0)
        [se.enc setBuffer:dst_f32_buf->mtl_buf offset:dst_off atIndex:4];
        [se.enc setThreadgroupMemoryLength:(32 * sizeof(float)) atIndex:0];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ne01),
                                                 static_cast<NSUInteger>(ne02),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_conv2d(
    QvMetalContext * ctx,
    QvMetalBuffer *  kernel_buf, size_t kernel_off, QvGgmlType kernel_type,
    QvMetalBuffer *  input_f32,  size_t input_off,
    QvMetalBuffer *  dst_f32,    size_t dst_off,
    int32_t IW, int32_t IH, int32_t KW, int32_t KH,
    int32_t IC, int32_t OC, int32_t N,
    int32_t s0, int32_t s1, int32_t p0, int32_t p1, int32_t d0, int32_t d1,
    char * err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = std::string("kernel_conv_2d_") + ggml_type_str(kernel_type) + "_f32";
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const int32_t OW = (IW + 2 * p0 - d0 * (KW - 1) - 1) / s0 + 1;
        const int32_t OH = (IH + 2 * p1 - d1 * (KH - 1) - 1) / s1 + 1;
        if (OW <= 0 || OH <= 0) {
            set_err(err_buf, err_cap, "qv_metal_conv2d computed non-positive output dimensions");
            return false;
        }

        const uint64_t k_elem = ggml_type_bytes(kernel_type);
        const uint64_t nb00 = k_elem;
        const uint64_t nb01 = nb00 * static_cast<uint64_t>(KW);
        const uint64_t nb02 = nb01 * static_cast<uint64_t>(KH);
        const uint64_t nb03 = nb02 * static_cast<uint64_t>(IC);

        const uint64_t nb10 = sizeof(float);
        const uint64_t nb11 = nb10 * static_cast<uint64_t>(IW);
        const uint64_t nb12 = nb11 * static_cast<uint64_t>(IH);
        const uint64_t nb13 = nb12 * static_cast<uint64_t>(IC);

        const uint64_t nb0  = sizeof(float);
        const uint64_t nb1  = nb0 * static_cast<uint64_t>(OW);
        const uint64_t nb2  = nb1 * static_cast<uint64_t>(OH);
        const uint64_t nb3  = nb2 * static_cast<uint64_t>(OC);

        ggml_metal_kargs_conv_2d args = {
            nb00, nb01, nb02, nb03,
            nb10, nb11, nb12, nb13,
            nb0,  nb1,  nb2,  nb3,
            IW, IH, KW, KH, IC, OC, OW, OH, N,
            s0, s1, p0, p1, d0, d1,
        };

        const int nth = std::max(1, std::min(256, static_cast<int>(pso.maxTotalThreadsPerThreadgroup)));
        const uint64_t n_out = static_cast<uint64_t>(OW) * OH * OC * N;
        const uint64_t tg    = std::max<uint64_t>(1, (n_out + nth - 1) / nth);

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:kernel_buf->mtl_buf offset:kernel_off atIndex:1];
        [se.enc setBuffer:input_f32->mtl_buf offset:input_off atIndex:2];
        [se.enc setBuffer:dst_f32->mtl_buf offset:dst_off atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tg), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(nth), 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

bool qv_metal_conv_transpose_1d(
    QvMetalContext * ctx,
    QvMetalBuffer *  kernel_buf, size_t kernel_off, QvGgmlType kernel_type,
    QvMetalBuffer *  input_f32,  size_t input_off,
    QvMetalBuffer *  dst_f32,    size_t dst_off,
    int32_t IC, int32_t OC, int32_t IL, int32_t OL, int32_t K, int32_t stride,
    char * err_buf, size_t err_cap)
{
    @autoreleasepool {
        ScopedEncode se;
        if (!se.begin(ctx, err_buf, err_cap)) return false;

        std::string base = std::string("kernel_conv_transpose_1d_") + ggml_type_str(kernel_type) + "_f32";
        std::string pso_err;
        id<MTLComputePipelineState> pso = ctx->get_pso(base, base, nil, &pso_err);
        if (pso == nil) {
            set_err_str(err_buf, err_cap, pso_err);
            return false;
        }

        const uint64_t nb0 = sizeof(float);
        const uint64_t nb1 = nb0 * static_cast<uint64_t>(OL);

        ggml_metal_kargs_conv_transpose_1d args = {
            IC, IL, K, stride, nb0, nb1,
        };

        [se.enc setComputePipelineState:pso];
        [se.enc setBytes:&args length:sizeof(args) atIndex:0];
        [se.enc setBuffer:kernel_buf->mtl_buf offset:kernel_off atIndex:1];
        [se.enc setBuffer:input_f32->mtl_buf offset:input_off atIndex:2];
        [se.enc setBuffer:dst_f32->mtl_buf offset:dst_off atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(OL),
                                                 static_cast<NSUInteger>(OC),
                                                 1)
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        return se.finish(err_buf, err_cap);
    }
}

} // extern "C"
