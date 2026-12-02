use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use half::f16;

use crate::gguf::{GgufFile, GgufTensorInfo};
use crate::{BinOp, GgmlDType, GluOp, UnaryOp};

/// Precompiled self-contained Metal shader library (`QuixiCore-Metal` + `llama.cpp` kernels).
static EMBEDDED_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/quixivoice.metallib"));

#[repr(C)]
struct QvMetalContextOpaque {
    _priv: [u8; 0],
}

#[repr(C)]
struct QvMetalBufferOpaque {
    _priv: [u8; 0],
}

unsafe extern "C" {
    fn qv_metal_context_create(
        metallib_bytes: *const u8,
        metallib_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut QvMetalContextOpaque;
    fn qv_metal_context_destroy(ctx: *mut QvMetalContextOpaque);
    fn qv_metal_device_name(ctx: *const QvMetalContextOpaque) -> *const c_char;
    fn qv_metal_recommended_max_working_set(ctx: *const QvMetalContextOpaque) -> u64;
    fn qv_metal_max_threadgroup_memory(ctx: *const QvMetalContextOpaque) -> usize;

    fn qv_metal_buffer_alloc(
        ctx: *mut QvMetalContextOpaque,
        byte_len: usize,
    ) -> *mut QvMetalBufferOpaque;
    fn qv_metal_buffer_from_host_no_copy(
        ctx: *mut QvMetalContextOpaque,
        page_aligned_ptr: *mut c_void,
        page_aligned_len: usize,
        out_is_zero_copy: *mut bool,
    ) -> *mut QvMetalBufferOpaque;
    fn qv_metal_buffer_destroy(buf: *mut QvMetalBufferOpaque);
    fn qv_metal_buffer_contents(buf: *mut QvMetalBufferOpaque) -> *mut c_void;

    fn qv_metal_cmd_begin(
        ctx: *mut QvMetalContextOpaque,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;
    fn qv_metal_cmd_commit(
        ctx: *mut QvMetalContextOpaque,
        wait_until_completed: bool,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    // QuixiCore-Metal (tk_launch.h)
    fn qv_metal_qcm_quantized_embedding(
        ctx: *mut QvMetalContextOpaque,
        table_buf: *mut QvMetalBufferOpaque,
        table_off: usize,
        ids_buf: *mut QvMetalBufferOpaque,
        ids_off: usize,
        add_buf: *mut QvMetalBufferOpaque,
        add_off: usize,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        vocab_rows: i32,
        cols: i32,
        n_tokens: i32,
        scale: f32,
        use_add: bool,
        table_type: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_q4_0_up_gate_gelu(
        ctx: *mut QvMetalContextOpaque,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        up_buf: *mut QvMetalBufferOpaque,
        up_off: usize,
        gate_buf: *mut QvMetalBufferOpaque,
        gate_off: usize,
        x_buf: *mut QvMetalBufferOpaque,
        x_off: usize,
        n_out: i32,
        k_in: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_q4_0_qkv(
        ctx: *mut QvMetalContextOpaque,
        q_out: *mut QvMetalBufferOpaque,
        q_off: usize,
        k_out: *mut QvMetalBufferOpaque,
        k_off: usize,
        v_out: *mut QvMetalBufferOpaque,
        v_off: usize,
        qw: *mut QvMetalBufferOpaque,
        qw_off: usize,
        kw: *mut QvMetalBufferOpaque,
        kw_off: usize,
        vw: *mut QvMetalBufferOpaque,
        vw_off: usize,
        x_buf: *mut QvMetalBufferOpaque,
        x_off: usize,
        n_q: i32,
        n_kv: i32,
        k_in: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_logits_softcap_f32(
        ctx: *mut QvMetalContextOpaque,
        x_buf: *mut QvMetalBufferOpaque,
        x_off: usize,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        n_elems: u32,
        cap: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_argmax_f32(
        ctx: *mut QvMetalContextOpaque,
        logits_buf: *mut QvMetalBufferOpaque,
        logits_off: usize,
        out_i32: *mut QvMetalBufferOpaque,
        out_off: usize,
        rows: i32,
        vocab_size: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_audio_conv1d_f32(
        ctx: *mut QvMetalContextOpaque,
        x_buf: *mut QvMetalBufferOpaque,
        x_off: usize,
        weight_buf: *mut QvMetalBufferOpaque,
        weight_off: usize,
        bias_buf: *mut QvMetalBufferOpaque,
        bias_off: usize,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        b: i32,
        t: i32,
        c: i32,
        ot: i32,
        o: i32,
        k: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        has_bias: bool,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_audio_depthwise_conv1d_f32(
        ctx: *mut QvMetalContextOpaque,
        x_buf: *mut QvMetalBufferOpaque,
        x_off: usize,
        weight_buf: *mut QvMetalBufferOpaque,
        weight_off: usize,
        bias_buf: *mut QvMetalBufferOpaque,
        bias_off: usize,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        b: i32,
        t: i32,
        c: i32,
        ot: i32,
        k: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        has_bias: bool,
        activation: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_qcm_audio_relative_attention_f32(
        ctx: *mut QvMetalContextOpaque,
        q_buf: *mut QvMetalBufferOpaque,
        q_off: usize,
        k_buf: *mut QvMetalBufferOpaque,
        k_off: usize,
        v_buf: *mut QvMetalBufferOpaque,
        v_off: usize,
        rel_k_buf: *mut QvMetalBufferOpaque,
        rel_k_off: usize,
        scale_buf: *mut QvMetalBufferOpaque,
        scale_off: usize,
        lengths_buf: *mut QvMetalBufferOpaque,
        lengths_off: usize,
        out_buf: *mut QvMetalBufferOpaque,
        out_off: usize,
        b: i32,
        t: i32,
        h: i32,
        d: i32,
        p: i32,
        chunk_size: i32,
        left_context: i32,
        right_context: i32,
        q_scale: f32,
        k_scale: f32,
        softcap: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    // llama.cpp (ggml-metal)
    fn qv_metal_get_rows(
        ctx: *mut QvMetalContextOpaque,
        weight_buf: *mut QvMetalBufferOpaque,
        weight_off: usize,
        weight_type: i32,
        ne00: i32,
        ne01: i32,
        idx_i32_buf: *mut QvMetalBufferOpaque,
        idx_off: usize,
        n_tokens: i32,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_mul_mat(
        ctx: *mut QvMetalContextOpaque,
        src0_buf: *mut QvMetalBufferOpaque,
        src0_off: usize,
        src0_type: i32,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        ne03: i32,
        src1_f32_buf: *mut QvMetalBufferOpaque,
        src1_off: usize,
        ne11: i32,
        ne12: i32,
        ne13: i32,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_rms_norm_f32(
        ctx: *mut QvMetalContextOpaque,
        src_f32_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        weight_f32_buf: *mut QvMetalBufferOpaque,
        weight_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        eps: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_layer_norm_f32(
        ctx: *mut QvMetalContextOpaque,
        src_f32_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        weight_f32_buf: *mut QvMetalBufferOpaque,
        weight_off: usize,
        bias_f32_buf: *mut QvMetalBufferOpaque,
        bias_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        eps: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_rope_f32(
        ctx: *mut QvMetalContextOpaque,
        src_f32_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        pos_i32_buf: *mut QvMetalBufferOpaque,
        pos_off: usize,
        freq_factors_f32_buf: *mut QvMetalBufferOpaque,
        freq_factors_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        head_dim: i32,
        n_heads: i32,
        n_tokens: i32,
        n_dims: i32,
        is_neox: bool,
        n_ctx_orig: i32,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_cpy(
        ctx: *mut QvMetalContextOpaque,
        src_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        src_type: i32,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        nb00: u64,
        nb01: u64,
        nb02: u64,
        dst_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        dst_type: i32,
        ne0: i32,
        ne1: i32,
        ne2: i32,
        nb0: u64,
        nb1: u64,
        nb2: u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_flash_attn_f16(
        ctx: *mut QvMetalContextOpaque,
        q_f32_buf: *mut QvMetalBufferOpaque,
        q_off: usize,
        k_f16_buf: *mut QvMetalBufferOpaque,
        k_off: usize,
        v_f16_buf: *mut QvMetalBufferOpaque,
        v_off: usize,
        mask_f16_buf: *mut QvMetalBufferOpaque,
        mask_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        head_dim_k: i32,
        head_dim_v: i32,
        n_head_q: i32,
        n_head_kv: i32,
        n_tokens: i32,
        n_kv_aligned: i32,
        scale: f32,
        logit_softcap: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_unary_f32(
        ctx: *mut QvMetalContextOpaque,
        op: i32,
        src_f32_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        n_elems: i32,
        scale: f32,
        bias: f32,
        min_val: f32,
        max_val: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_glu_f32(
        ctx: *mut QvMetalContextOpaque,
        op: i32,
        src0_f32_buf: *mut QvMetalBufferOpaque,
        src0_off: usize,
        ne00: i32,
        src1_f32_buf: *mut QvMetalBufferOpaque,
        src1_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        d_ff: i32,
        n_rows: i32,
        swapped: bool,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_bin_f32(
        ctx: *mut QvMetalContextOpaque,
        op: i32,
        src0_f32_buf: *mut QvMetalBufferOpaque,
        src0_off: usize,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        src1_f32_buf: *mut QvMetalBufferOpaque,
        src1_off: usize,
        ne10: i32,
        ne11: i32,
        ne12: i32,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_softmax_f32(
        ctx: *mut QvMetalContextOpaque,
        src_f32_buf: *mut QvMetalBufferOpaque,
        src_off: usize,
        dst_f32_buf: *mut QvMetalBufferOpaque,
        dst_off: usize,
        ne00: i32,
        ne01: i32,
        ne02: i32,
        scale: f32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_conv2d(
        ctx: *mut QvMetalContextOpaque,
        kernel_buf: *mut QvMetalBufferOpaque,
        kernel_off: usize,
        kernel_type: i32,
        input_f32: *mut QvMetalBufferOpaque,
        input_off: usize,
        dst_f32: *mut QvMetalBufferOpaque,
        dst_off: usize,
        iw: i32,
        ih: i32,
        kw: i32,
        kh: i32,
        ic: i32,
        oc: i32,
        n: i32,
        s0: i32,
        s1: i32,
        p0: i32,
        p1: i32,
        d0: i32,
        d1: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn qv_metal_conv_transpose_1d(
        ctx: *mut QvMetalContextOpaque,
        kernel_buf: *mut QvMetalBufferOpaque,
        kernel_off: usize,
        kernel_type: i32,
        input_f32: *mut QvMetalBufferOpaque,
        input_off: usize,
        dst_f32: *mut QvMetalBufferOpaque,
        dst_off: usize,
        ic: i32,
        oc: i32,
        il: i32,
        ol: i32,
        k: i32,
        stride: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;
}

fn read_err_buf(buf: &[c_char]) -> String {
    // SAFETY: `buf` is always NUL-terminated by `snprintf` in `qv_metal_bridge.mm`.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

struct RawContext(NonNull<QvMetalContextOpaque>);
// SAFETY: Access to `RawContext` command encoding is serialized through `Mutex<RawContext>`
// in `MetalBackend`, and `MTLDevice` / `MTLBuffer` objects are thread-safe on Apple Silicon.
unsafe impl Send for RawContext {}

impl Drop for RawContext {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `qv_metal_context_create` and is uniquely owned here.
        unsafe { qv_metal_context_destroy(self.0.as_ptr()) };
    }
}

/// Shared-memory unified GPU/CPU buffer on Apple Silicon.
pub struct MetalBuffer {
    ptr: NonNull<QvMetalBufferOpaque>,
    byte_len: usize,
}

// SAFETY: `MTLBuffer` with `MTLResourceStorageModeShared` can be safely sent across threads.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `qv_metal_buffer_*` and is uniquely owned.
        unsafe { qv_metal_buffer_destroy(self.ptr.as_ptr()) };
    }
}

impl MetalBuffer {
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn raw(&self) -> *mut QvMetalBufferOpaque {
        self.ptr.as_ptr()
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `MTLResourceStorageModeShared` buffer provides a valid host pointer for `byte_len`.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *const u8;
            std::slice::from_raw_parts(p, self.byte_len)
        }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return &mut [];
        }
        // SAFETY: Unique `&mut self` guarantees exclusive host access to shared buffer bytes.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *mut u8;
            std::slice::from_raw_parts_mut(p, self.byte_len)
        }
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &[];
        }
        // SAFETY: `MTLBuffer` base pointers are at least 16-byte aligned; `n * 4 <= byte_len`.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *const f32;
            std::slice::from_raw_parts(p, n)
        }
    }

    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &mut [];
        }
        // SAFETY: `MTLBuffer` base pointers are at least 16-byte aligned; `&mut self` is exclusive.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *mut f32;
            std::slice::from_raw_parts_mut(p, n)
        }
    }

    pub fn as_i32_slice(&self) -> &[i32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &[];
        }
        // SAFETY: `MTLBuffer` base pointers are at least 16-byte aligned.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *const i32;
            std::slice::from_raw_parts(p, n)
        }
    }

    pub fn write_f32(&mut self, offset_elems: usize, src: &[f32]) {
        let dst = self.as_f32_slice_mut();
        dst[offset_elems..offset_elems + src.len()].copy_from_slice(src);
    }

    pub fn write_f16(&mut self, offset_elems: usize, src: &[f16]) {
        let n = self.byte_len / 2;
        assert!(offset_elems + src.len() <= n);
        // SAFETY: `MTLBuffer` is 16-byte aligned and `offset_elems + src.len() <= n`.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *mut u16;
            let dst = std::slice::from_raw_parts_mut(p, n);
            for (d, &s) in dst[offset_elems..offset_elems + src.len()]
                .iter_mut()
                .zip(src.iter())
            {
                *d = s.to_bits();
            }
        }
    }

    pub fn write_i32(&mut self, offset_elems: usize, src: &[i32]) {
        let n = self.byte_len / 4;
        assert!(offset_elems + src.len() <= n);
        // SAFETY: `MTLBuffer` is 16-byte aligned and `offset_elems + src.len() <= n`.
        unsafe {
            let p = qv_metal_buffer_contents(self.ptr.as_ptr()) as *mut i32;
            let dst = std::slice::from_raw_parts_mut(p, n);
            dst[offset_elems..offset_elems + src.len()].copy_from_slice(src);
        }
    }
}

/// Borrowed `(MetalBuffer, byte_offset)` view passed to GPU kernels.
#[derive(Clone, Copy)]
pub struct BufferSlice<'a> {
    pub buf: &'a MetalBuffer,
    pub byte_offset: usize,
}

impl<'a> BufferSlice<'a> {
    pub const fn new(buf: &'a MetalBuffer, byte_offset: usize) -> Self {
        Self { buf, byte_offset }
    }
}

impl<'a> From<&'a MetalBuffer> for BufferSlice<'a> {
    fn from(buf: &'a MetalBuffer) -> Self {
        Self {
            buf,
            byte_offset: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RopeParams {
    pub n_dims: i32,
    pub is_neox: bool,
    pub n_ctx_orig: i32,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            n_dims: 128,
            is_neox: true,
            n_ctx_orig: 8192,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Self-contained Apple Metal compute backend driving both `QuixiCore-Metal` and `llama.cpp` kernels.
#[derive(Clone)]
pub struct MetalBackend {
    inner: Arc<Mutex<RawContext>>,
    device_name: String,
    max_working_set_bytes: u64,
    max_threadgroup_memory_bytes: usize,
}

impl MetalBackend {
    pub fn new() -> Result<Self> {
        let mut err = [0 as c_char; 512];
        // SAFETY: `EMBEDDED_METALLIB` is a valid `'static` byte slice compiled by `build.rs`.
        let raw = unsafe {
            qv_metal_context_create(
                EMBEDDED_METALLIB.as_ptr(),
                EMBEDDED_METALLIB.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(nn) = NonNull::new(raw) else {
            bail!("MetalBackend::new failed: {}", read_err_buf(&err));
        };

        // SAFETY: `nn` is a valid `QvMetalContextOpaque`.
        let (device_name, max_working_set_bytes, max_threadgroup_memory_bytes) = unsafe {
            let c_name = qv_metal_device_name(nn.as_ptr());
            let name = CStr::from_ptr(c_name).to_string_lossy().into_owned();
            let ws = qv_metal_recommended_max_working_set(nn.as_ptr());
            let tg = qv_metal_max_threadgroup_memory(nn.as_ptr());
            (name, ws, tg)
        };

        Ok(Self {
            inner: Arc::new(Mutex::new(RawContext(nn))),
            device_name,
            max_working_set_bytes,
            max_threadgroup_memory_bytes,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn max_working_set_bytes(&self) -> u64 {
        self.max_working_set_bytes
    }

    pub fn max_threadgroup_memory_bytes(&self) -> usize {
        self.max_threadgroup_memory_bytes
    }

    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer> {
        let guard = self.inner.lock().unwrap();
        // SAFETY: `guard.0` is valid while locked.
        let raw = unsafe { qv_metal_buffer_alloc(guard.0.as_ptr(), byte_len) };
        let Some(ptr) = NonNull::new(raw) else {
            bail!("failed to allocate Metal buffer of {byte_len} bytes");
        };
        Ok(MetalBuffer { ptr, byte_len })
    }

    pub fn alloc_f32(&self, elems: usize) -> Result<MetalBuffer> {
        self.alloc_buffer(elems * std::mem::size_of::<f32>())
    }

    pub fn alloc_f16(&self, elems: usize) -> Result<MetalBuffer> {
        self.alloc_buffer(elems * std::mem::size_of::<u16>())
    }

    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        buf.as_bytes_mut().copy_from_slice(bytes);
        Ok(buf)
    }

    pub fn buffer_from_f32(&self, data: &[f32]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_f32(data.len())?;
        buf.write_f32(0, data);
        Ok(buf)
    }

    pub fn buffer_from_f16(&self, data: &[f16]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_f16(data.len())?;
        buf.write_f16(0, data);
        Ok(buf)
    }

    pub fn buffer_from_i32(&self, data: &[i32]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_buffer(data.len() * 4)?;
        buf.write_i32(0, data);
        Ok(buf)
    }

    /// Groups all kernel dispatches executed inside `f` into a single `MTLCommandBuffer` +
    /// serial `MTLComputeCommandEncoder`, committing and waiting on completion once at the end.
    pub fn with_batch<T>(&self, f: impl FnOnce(&mut MetalEncoder<'_>) -> Result<T>) -> Result<T> {
        let guard = self.inner.lock().unwrap();
        let mut err = [0 as c_char; 512];
        // SAFETY: `guard.0` is valid and exclusively locked.
        let started =
            unsafe { qv_metal_cmd_begin(guard.0.as_ptr(), err.as_mut_ptr(), err.len()) };
        if !started {
            bail!("qv_metal_cmd_begin failed: {}", read_err_buf(&err));
        }

        let mut enc = MetalEncoder {
            ctx: guard.0.as_ptr(),
            _marker: std::marker::PhantomData,
        };
        let res = f(&mut enc);

        match res {
            Ok(val) => {
                // SAFETY: Matching commit for `qv_metal_cmd_begin`.
                let ok = unsafe {
                    qv_metal_cmd_commit(guard.0.as_ptr(), true, err.as_mut_ptr(), err.len())
                };
                if !ok {
                    bail!("qv_metal_cmd_commit failed: {}", read_err_buf(&err));
                }
                Ok(val)
            }
            Err(e) => {
                // Always close active encoder cleanly even if `f` returned an error.
                unsafe {
                    let _ =
                        qv_metal_cmd_commit(guard.0.as_ptr(), false, std::ptr::null_mut(), 0);
                }
                Err(e)
            }
        }
    }
}

/// Active GPU command encoder inside [`MetalBackend::with_batch`].
pub struct MetalEncoder<'a> {
    ctx: *mut QvMetalContextOpaque,
    _marker: std::marker::PhantomData<&'a mut ()>,
}

#[allow(clippy::too_many_arguments)]
impl<'a> MetalEncoder<'a> {
    pub fn get_rows(
        &mut self,
        weight: BufferSlice<'_>,
        weight_type: GgmlDType,
        cols: i32,
        vocab_rows: i32,
        indices_i32: BufferSlice<'_>,
        n_tokens: i32,
        dst_f32: BufferSlice<'_>,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_get_rows(
                self.ctx,
                weight.buf.raw(),
                weight.byte_offset,
                weight_type.to_bridge_id(),
                cols,
                vocab_rows,
                indices_i32.buf.raw(),
                indices_i32.byte_offset,
                n_tokens,
                dst_f32.buf.raw(),
                dst_f32.byte_offset,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("get_rows failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_quantized_embedding(
        &mut self,
        table: BufferSlice<'_>,
        table_type: GgmlDType,
        vocab_rows: i32,
        cols: i32,
        ids_i32: BufferSlice<'_>,
        n_tokens: i32,
        scale: f32,
        add_f32: Option<BufferSlice<'_>>,
        out_f32: BufferSlice<'_>,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (add_raw, add_off, use_add) = match add_f32 {
            Some(a) => (a.buf.raw(), a.byte_offset, true),
            None => (table.buf.raw(), table.byte_offset, false),
        };
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_quantized_embedding(
                self.ctx,
                table.buf.raw(),
                table.byte_offset,
                ids_i32.buf.raw(),
                ids_i32.byte_offset,
                add_raw,
                add_off,
                out_f32.buf.raw(),
                out_f32.byte_offset,
                vocab_rows,
                cols,
                n_tokens,
                scale,
                use_add,
                table_type.to_bridge_id(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_quantized_embedding failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    /// 2D matrix multiply: `weights` `[n_out, k_in]` (`ne00=k_in, ne01=n_out`) × `input` `[m_tokens, k_in]`
    /// -> `dst` `[m_tokens, n_out]`.
    pub fn mul_mat_2d(
        &mut self,
        weights: BufferSlice<'_>,
        weight_type: GgmlDType,
        k_in: i32,
        n_out: i32,
        input_f32: BufferSlice<'_>,
        m_tokens: i32,
        dst_f32: BufferSlice<'_>,
    ) -> Result<()> {
        self.mul_mat_4d(
            weights,
            weight_type,
            [k_in, n_out, 1, 1],
            input_f32,
            [m_tokens, 1, 1],
            dst_f32,
        )
    }

    pub fn mul_mat_4d(
        &mut self,
        src0: BufferSlice<'_>,
        src0_type: GgmlDType,
        ne0: [i32; 4],
        src1_f32: BufferSlice<'_>,
        ne1_123: [i32; 3],
        dst_f32: BufferSlice<'_>,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_mul_mat(
                self.ctx,
                src0.buf.raw(),
                src0.byte_offset,
                src0_type.to_bridge_id(),
                ne0[0],
                ne0[1],
                ne0[2],
                ne0[3],
                src1_f32.buf.raw(),
                src1_f32.byte_offset,
                ne1_123[0],
                ne1_123[1],
                ne1_123[2],
                dst_f32.buf.raw(),
                dst_f32.byte_offset,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("mul_mat failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    /// Fused `QuixiCore-Metal` batch-1 `Q4_0` `gelu(gate @ x) * (up @ x)` into `out_f32`.
    pub fn qcm_q4_0_up_gate_gelu(
        &mut self,
        up_q4_0: BufferSlice<'_>,
        gate_q4_0: BufferSlice<'_>,
        x_f32: BufferSlice<'_>,
        out_f32: BufferSlice<'_>,
        n_out: i32,
        k_in: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_q4_0_up_gate_gelu(
                self.ctx,
                out_f32.buf.raw(),
                out_f32.byte_offset,
                up_q4_0.buf.raw(),
                up_q4_0.byte_offset,
                gate_q4_0.buf.raw(),
                gate_q4_0.byte_offset,
                x_f32.buf.raw(),
                x_f32.byte_offset,
                n_out,
                k_in,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_q4_0_up_gate_gelu failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_q4_0_qkv(
        &mut self,
        qw: BufferSlice<'_>,
        kw: BufferSlice<'_>,
        vw: BufferSlice<'_>,
        x_f32: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        n_q: i32,
        n_kv: i32,
        k_in: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_q4_0_qkv(
                self.ctx,
                q_out.buf.raw(),
                q_out.byte_offset,
                k_out.buf.raw(),
                k_out.byte_offset,
                v_out.buf.raw(),
                v_out.byte_offset,
                qw.buf.raw(),
                qw.byte_offset,
                kw.buf.raw(),
                kw.byte_offset,
                vw.buf.raw(),
                vw.byte_offset,
                x_f32.buf.raw(),
                x_f32.byte_offset,
                n_q,
                n_kv,
                k_in,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_q4_0_qkv failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn rms_norm_f32(
        &mut self,
        src: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        shape_3d: [i32; 3],
        eps: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (w_ptr, w_off) = match weight {
            Some(w) => (w.buf.raw(), w.byte_offset),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: Valid buffers (`w_ptr` is nullable by contract).
        let ok = unsafe {
            qv_metal_rms_norm_f32(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                w_ptr,
                w_off,
                dst.buf.raw(),
                dst.byte_offset,
                shape_3d[0],
                shape_3d[1],
                shape_3d[2],
                eps,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("rms_norm_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn layer_norm_f32(
        &mut self,
        src: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        bias: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        shape_3d: [i32; 3],
        eps: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (w_ptr, w_off) = match weight {
            Some(w) => (w.buf.raw(), w.byte_offset),
            None => (std::ptr::null_mut(), 0),
        };
        let (b_ptr, b_off) = match bias {
            Some(b) => (b.buf.raw(), b.byte_offset),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: Valid buffers (`w_ptr` and `b_ptr` are nullable by contract).
        let ok = unsafe {
            qv_metal_layer_norm_f32(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                w_ptr,
                w_off,
                b_ptr,
                b_off,
                dst.buf.raw(),
                dst.byte_offset,
                shape_3d[0],
                shape_3d[1],
                shape_3d[2],
                eps,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("layer_norm_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn rope_f32(
        &mut self,
        src: BufferSlice<'_>,
        pos_i32: BufferSlice<'_>,
        freq_factors_f32: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        head_dim: i32,
        n_heads: i32,
        n_tokens: i32,
        params: &RopeParams,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (ff_ptr, ff_off) = match freq_factors_f32 {
            Some(ff) => (ff.buf.raw(), ff.byte_offset),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: Valid buffers (`ff_ptr` is nullable by contract).
        let ok = unsafe {
            qv_metal_rope_f32(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                pos_i32.buf.raw(),
                pos_i32.byte_offset,
                ff_ptr,
                ff_off,
                dst.buf.raw(),
                dst.byte_offset,
                head_dim,
                n_heads,
                n_tokens,
                params.n_dims,
                params.is_neox,
                params.n_ctx_orig,
                params.freq_base,
                params.freq_scale,
                params.ext_factor,
                params.attn_factor,
                params.beta_fast,
                params.beta_slow,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("rope_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    /// Contiguous type conversion `src` -> `dst` over `n_elems` elements (e.g. `F32 -> F16`, `BF16 -> F32`).
    pub fn cast_contiguous(
        &mut self,
        src: BufferSlice<'_>,
        src_type: GgmlDType,
        dst: BufferSlice<'_>,
        dst_type: GgmlDType,
        n_elems: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let sb0 = src_type.element_or_block_bytes() as u64;
        let db0 = dst_type.element_or_block_bytes() as u64;
        let sb1 = src_type.byte_size_for_elements(n_elems as usize)? as u64;
        let db1 = dst_type.byte_size_for_elements(n_elems as usize)? as u64;
        // SAFETY: Valid buffers and byte strides.
        let ok = unsafe {
            qv_metal_cpy(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                src_type.to_bridge_id(),
                n_elems,
                1,
                1,
                sb0,
                sb1,
                sb1,
                dst.buf.raw(),
                dst.byte_offset,
                dst_type.to_bridge_id(),
                n_elems,
                1,
                1,
                db0,
                db1,
                db1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("cast_contiguous failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    /// General strided 3D copy/cast/permute (`ggml_cont(ggml_permute(...))`) on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn cpy_strided(
        &mut self,
        src: BufferSlice<'_>,
        src_type: GgmlDType,
        ne0_3d: [i32; 3],
        nb0_bytes: [u64; 3],
        dst: BufferSlice<'_>,
        dst_type: GgmlDType,
        ne_3d: [i32; 3],
        nb_bytes: [u64; 3],
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and caller-supplied byte strides.
        let ok = unsafe {
            qv_metal_cpy(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                src_type.to_bridge_id(),
                ne0_3d[0],
                ne0_3d[1],
                ne0_3d[2],
                nb0_bytes[0],
                nb0_bytes[1],
                nb0_bytes[2],
                dst.buf.raw(),
                dst.byte_offset,
                dst_type.to_bridge_id(),
                ne_3d[0],
                ne_3d[1],
                ne_3d[2],
                nb_bytes[0],
                nb_bytes[1],
                nb_bytes[2],
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("cpy_strided failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_f16(
        &mut self,
        q_f32: BufferSlice<'_>,
        k_f16: BufferSlice<'_>,
        v_f16: BufferSlice<'_>,
        mask_f16: Option<BufferSlice<'_>>,
        dst_f32: BufferSlice<'_>,
        head_dim: i32,
        n_head_q: i32,
        n_head_kv: i32,
        n_tokens: i32,
        n_kv_aligned: i32,
        scale: f32,
        logit_softcap: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (m_ptr, m_off) = match mask_f16 {
            Some(m) => (m.buf.raw(), m.byte_offset),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: Valid buffers (`m_ptr` is nullable by contract).
        let ok = unsafe {
            qv_metal_flash_attn_f16(
                self.ctx,
                q_f32.buf.raw(),
                q_f32.byte_offset,
                k_f16.buf.raw(),
                k_f16.byte_offset,
                v_f16.buf.raw(),
                v_f16.byte_offset,
                m_ptr,
                m_off,
                dst_f32.buf.raw(),
                dst_f32.byte_offset,
                head_dim,
                head_dim,
                n_head_q,
                n_head_kv,
                n_tokens,
                n_kv_aligned,
                scale,
                logit_softcap,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("flash_attn_f16 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn unary_f32(
        &mut self,
        op: UnaryOp,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n_elems: i32,
    ) -> Result<()> {
        self.unary_f32_params(op, src, dst, n_elems, 1.0, 0.0, 0.0, 0.0)
    }

    pub fn scale_bias_f32(
        &mut self,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n_elems: i32,
        scale: f32,
        bias: f32,
    ) -> Result<()> {
        self.unary_f32_params(UnaryOp::Scale, src, dst, n_elems, scale, bias, 0.0, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unary_f32_params(
        &mut self,
        op: UnaryOp,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n_elems: i32,
        scale: f32,
        bias: f32,
        min_val: f32,
        max_val: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_unary_f32(
                self.ctx,
                op as i32,
                src.buf.raw(),
                src.byte_offset,
                dst.buf.raw(),
                dst.byte_offset,
                n_elems,
                scale,
                bias,
                min_val,
                max_val,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("unary_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn qcm_logits_softcap_f32(
        &mut self,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n_elems: u32,
        cap: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_logits_softcap_f32(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                dst.buf.raw(),
                dst.byte_offset,
                n_elems,
                cap,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_logits_softcap_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn glu_f32(
        &mut self,
        op: GluOp,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        d_ff: i32,
        n_rows: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_glu_f32(
                self.ctx,
                op as i32,
                gate.buf.raw(),
                gate.byte_offset,
                d_ff,
                up.buf.raw(),
                up.byte_offset,
                dst.buf.raw(),
                dst.byte_offset,
                d_ff,
                n_rows,
                false,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("glu_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn bin_f32(
        &mut self,
        op: BinOp,
        src0: BufferSlice<'_>,
        ne0: [i32; 3],
        src1: BufferSlice<'_>,
        ne1: [i32; 3],
        dst: BufferSlice<'_>,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_bin_f32(
                self.ctx,
                op as i32,
                src0.buf.raw(),
                src0.byte_offset,
                ne0[0],
                ne0[1],
                ne0[2],
                src1.buf.raw(),
                src1.byte_offset,
                ne1[0],
                ne1[1],
                ne1[2],
                dst.buf.raw(),
                dst.byte_offset,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("bin_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn softmax_f32(
        &mut self,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        shape_3d: [i32; 3],
        scale: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_softmax_f32(
                self.ctx,
                src.buf.raw(),
                src.byte_offset,
                dst.buf.raw(),
                dst.byte_offset,
                shape_3d[0],
                shape_3d[1],
                shape_3d[2],
                scale,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("softmax_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    pub fn qcm_argmax_f32(
        &mut self,
        logits: BufferSlice<'_>,
        out_i32: BufferSlice<'_>,
        rows: i32,
        vocab_size: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_argmax_f32(
                self.ctx,
                logits.buf.raw(),
                logits.byte_offset,
                out_i32.buf.raw(),
                out_i32.byte_offset,
                rows,
                vocab_size,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_argmax_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_audio_conv1d_f32(
        &mut self,
        x_nwc: BufferSlice<'_>,
        weight_okc: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        out_nwc: BufferSlice<'_>,
        batch: i32,
        t_in: i32,
        c_in: i32,
        t_out: i32,
        c_out: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (b_ptr, b_off, has_bias) = match bias {
            Some(b) => (b.buf.raw(), b.byte_offset, true),
            None => (x_nwc.buf.raw(), x_nwc.byte_offset, false),
        };
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_audio_conv1d_f32(
                self.ctx,
                x_nwc.buf.raw(),
                x_nwc.byte_offset,
                weight_okc.buf.raw(),
                weight_okc.byte_offset,
                b_ptr,
                b_off,
                out_nwc.buf.raw(),
                out_nwc.byte_offset,
                batch,
                t_in,
                c_in,
                t_out,
                c_out,
                kernel_size,
                stride,
                padding,
                dilation,
                has_bias,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("qcm_audio_conv1d_f32 failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_audio_depthwise_conv1d_f32(
        &mut self,
        x_nwc: BufferSlice<'_>,
        weight_ck: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        out_nwc: BufferSlice<'_>,
        batch: i32,
        t_in: i32,
        channels: i32,
        t_out: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        activation: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let (b_ptr, b_off, has_bias) = match bias {
            Some(b) => (b.buf.raw(), b.byte_offset, true),
            None => (x_nwc.buf.raw(), x_nwc.byte_offset, false),
        };
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_audio_depthwise_conv1d_f32(
                self.ctx,
                x_nwc.buf.raw(),
                x_nwc.byte_offset,
                weight_ck.buf.raw(),
                weight_ck.byte_offset,
                b_ptr,
                b_off,
                out_nwc.buf.raw(),
                out_nwc.byte_offset,
                batch,
                t_in,
                channels,
                t_out,
                kernel_size,
                stride,
                padding,
                dilation,
                has_bias,
                activation,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!(
                "qcm_audio_depthwise_conv1d_f32 failed: {}",
                read_err_buf(&err)
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qcm_audio_relative_attention_f32(
        &mut self,
        q_bthd: BufferSlice<'_>,
        k_bthd: BufferSlice<'_>,
        v_bthd: BufferSlice<'_>,
        rel_k_phd: BufferSlice<'_>,
        per_dim_scale_d: BufferSlice<'_>,
        lengths_i32: BufferSlice<'_>,
        out_bthd: BufferSlice<'_>,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        pos_len: i32,
        chunk_size: i32,
        left_context: i32,
        right_context: i32,
        q_scale: f32,
        k_scale: f32,
        softcap: f32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_qcm_audio_relative_attention_f32(
                self.ctx,
                q_bthd.buf.raw(),
                q_bthd.byte_offset,
                k_bthd.buf.raw(),
                k_bthd.byte_offset,
                v_bthd.buf.raw(),
                v_bthd.byte_offset,
                rel_k_phd.buf.raw(),
                rel_k_phd.byte_offset,
                per_dim_scale_d.buf.raw(),
                per_dim_scale_d.byte_offset,
                lengths_i32.buf.raw(),
                lengths_i32.byte_offset,
                out_bthd.buf.raw(),
                out_bthd.byte_offset,
                batch,
                seq_len,
                n_heads,
                head_dim,
                pos_len,
                chunk_size,
                left_context,
                right_context,
                q_scale,
                k_scale,
                softcap,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!(
                "qcm_audio_relative_attention_f32 failed: {}",
                read_err_buf(&err)
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        kernel: BufferSlice<'_>,
        kernel_type: GgmlDType,
        input_f32: BufferSlice<'_>,
        dst_f32: BufferSlice<'_>,
        iw: i32,
        ih: i32,
        kw: i32,
        kh: i32,
        ic: i32,
        oc: i32,
        batch: i32,
        stride: [i32; 2],
        padding: [i32; 2],
        dilation: [i32; 2],
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_conv2d(
                self.ctx,
                kernel.buf.raw(),
                kernel.byte_offset,
                kernel_type.to_bridge_id(),
                input_f32.buf.raw(),
                input_f32.byte_offset,
                dst_f32.buf.raw(),
                dst_f32.byte_offset,
                iw,
                ih,
                kw,
                kh,
                ic,
                oc,
                batch,
                stride[0],
                stride[1],
                padding[0],
                padding[1],
                dilation[0],
                dilation[1],
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("conv2d failed: {}", read_err_buf(&err));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_1d(
        &mut self,
        kernel: BufferSlice<'_>,
        kernel_type: GgmlDType,
        input_f32: BufferSlice<'_>,
        dst_f32: BufferSlice<'_>,
        ic: i32,
        oc: i32,
        il: i32,
        ol: i32,
        k: i32,
        stride: i32,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid buffers and active `QvMetalContextOpaque`.
        let ok = unsafe {
            qv_metal_conv_transpose_1d(
                self.ctx,
                kernel.buf.raw(),
                kernel.byte_offset,
                kernel_type.to_bridge_id(),
                input_f32.buf.raw(),
                input_f32.byte_offset,
                dst_f32.buf.raw(),
                dst_f32.byte_offset,
                ic,
                oc,
                il,
                ol,
                k,
                stride,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if !ok {
            bail!("conv_transpose_1d failed: {}", read_err_buf(&err));
        }
        Ok(())
    }
}

/// Zero-copy Apple Silicon unified-memory GGUF model container.
///
/// Field declaration order guarantees `gpu_buffer` (`MTLBuffer` view) is dropped BEFORE
/// `gguf` unmaps the underlying `Mmap`.
pub struct MetalGguf {
    gpu_buffer: MetalBuffer,
    gguf: GgufFile,
    is_zero_copy: bool,
}

impl MetalGguf {
    pub fn open(backend: &MetalBackend, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufFile::open(&path)?;
        let raw = gguf.mmap_bytes();
        // macOS arm64 VM page size is 16 KiB; mmap allocations cover full pages up to `aligned_len`.
        const PAGE_SIZE: usize = 16_384;
        let aligned_len = (raw.len() + (PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);

        let guard = backend.inner.lock().unwrap();
        let mut is_zero_copy = false;
        // SAFETY: `raw.as_ptr()` is a 16 KiB page-aligned read-only `Mmap` kept alive by `self.gguf`
        // for the entire lifetime of `gpu_buffer` (enforced by struct drop order).
        let raw_buf = unsafe {
            qv_metal_buffer_from_host_no_copy(
                guard.0.as_ptr(),
                raw.as_ptr() as *mut c_void,
                aligned_len,
                &mut is_zero_copy,
            )
        };
        drop(guard);

        let Some(ptr) = NonNull::new(raw_buf) else {
            bail!(
                "failed to bind GGUF mmap into Metal unified memory for {}",
                gguf.path().display()
            );
        };

        Ok(Self {
            gpu_buffer: MetalBuffer {
                ptr,
                byte_len: raw.len(),
            },
            gguf,
            is_zero_copy,
        })
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn is_zero_copy(&self) -> bool {
        self.is_zero_copy
    }

    pub const fn slice_at(&self, byte_offset: usize) -> BufferSlice<'_> {
        BufferSlice {
            buf: &self.gpu_buffer,
            byte_offset,
        }
    }

    pub fn tensor_slice(&self, name: &str) -> Result<(BufferSlice<'_>, &GgufTensorInfo)> {
        let info = self
            .gguf
            .require_tensor(name)
            .with_context(|| format!("lookup tensor `{name}`"))?;
        Ok((
            BufferSlice {
                buf: &self.gpu_buffer,
                byte_offset: info.file_offset,
            },
            info,
        ))
    }
}
