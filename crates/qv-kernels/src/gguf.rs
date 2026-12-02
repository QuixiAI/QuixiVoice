use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use memmap2::Mmap;

use crate::GgmlDType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Bytes(Vec<u8>),
    Strings(Vec<String>),
    I32s(Vec<i32>),
    U32s(Vec<u32>),
    F32s(Vec<f32>),
    Bools(Vec<bool>),
    Values(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v as u64).ok(),
            Self::U16(v) => Some(u32::from(v)),
            Self::U8(v) => Some(u32::from(v)),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U64(v) => usize::try_from(v).ok(),
            Self::U32(v) => Some(v as usize),
            Self::I64(v) if v >= 0 => usize::try_from(v as u64).ok(),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U8(v) => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::Strings(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32s(&self) -> Option<&[f32]> {
        match self {
            Self::F32s(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32s(&self) -> Option<&[i32]> {
        match self {
            Self::I32s(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u32s(&self) -> Option<&[u32]> {
        match self {
            Self::U32s(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bools(&self) -> Option<&[bool]> {
        match self {
            Self::Bools(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            Self::String(s) => Some(s.as_bytes()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions `[ne0, ne1, ne2, ...]`, innermost contiguous dimension first (`ne0`).
    pub dims: Vec<u64>,
    pub dtype: GgmlDType,
    /// Relative offset inside the GGUF tensor data section.
    pub data_rel_offset: u64,
    /// Absolute byte offset from the start of the mmap'd file.
    pub file_offset: usize,
    /// Total byte length of this tensor's raw payload.
    pub byte_len: usize,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims
            .iter()
            .copied()
            .fold(1u64, u64::saturating_mul) as usize
    }

    pub fn ne(&self, idx: usize) -> i32 {
        self.dims.get(idx).copied().unwrap_or(1) as i32
    }
}

/// Memory-mapped GGUF v2/v3 file with zero-copy tensor slice & page-aligned Metal buffer access.
pub struct GgufFile {
    path: PathBuf,
    mmap: Mmap,
    version: u32,
    alignment: usize,
    data_section_offset: usize,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorInfo>,
    tensor_order: Vec<String>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .with_context(|| format!("failed to open GGUF file at {}", path.display()))?;
        // SAFETY: Model weight artifacts are immutable read-only files on disk.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap GGUF file at {}", path.display()))?;

        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            bail!("invalid GGUF magic in {}", path.display());
        }

        let version = cur.read_u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version} in {}", path.display());
        }

        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let val_type = cur.read_u32()?;
            let val = cur.read_value(val_type)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_usize)
            .unwrap_or(DEFAULT_ALIGNMENT)
            .max(1);

        struct RawTensorHeader {
            name: String,
            dims: Vec<u64>,
            dtype: GgmlDType,
            rel_offset: u64,
            byte_len: usize,
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let raw_dtype = cur.read_u32()?;
            let dtype = GgmlDType::from_gguf_id(raw_dtype).with_context(|| {
                format!("unsupported GGUF tensor dtype {raw_dtype} on tensor `{name}`")
            })?;
            let rel_offset = cur.read_u64()?;
            let elems = dims.iter().copied().fold(1u64, u64::saturating_mul);
            let byte_len = dtype.byte_size_for_elements(elems as usize)?;
            raw_tensors.push(RawTensorHeader {
                name,
                dims,
                dtype,
                rel_offset,
                byte_len,
            });
        }

        let data_section_offset = align_up(cur.pos, alignment);
        let audiocpp_names: Option<Vec<String>> = metadata
            .get("audiocpp.tensor_names")
            .and_then(GgufValue::as_strings)
            .filter(|v| v.len() == raw_tensors.len())
            .map(ToOwned::to_owned);

        let mut tensors = HashMap::with_capacity(tensor_count * 2);
        let mut tensor_order = Vec::with_capacity(tensor_count);

        for (idx, rt) in raw_tensors.into_iter().enumerate() {
            let file_offset = data_section_offset
                .checked_add(rt.rel_offset as usize)
                .context("GGUF tensor offset overflow")?;
            let end_offset = file_offset
                .checked_add(rt.byte_len)
                .context("GGUF tensor byte_len overflow")?;
            if end_offset > mmap.len() {
                bail!(
                    "GGUF tensor `{}` [{}..{}] exceeds file length {}",
                    rt.name,
                    file_offset,
                    end_offset,
                    mmap.len()
                );
            }
            let canonical_name = audiocpp_names
                .as_ref()
                .and_then(|names| names.get(idx))
                .cloned()
                .unwrap_or_else(|| rt.name.clone());

            let info = GgufTensorInfo {
                name: canonical_name.clone(),
                dims: rt.dims,
                dtype: rt.dtype,
                data_rel_offset: rt.rel_offset,
                file_offset,
                byte_len: rt.byte_len,
            };

            tensor_order.push(canonical_name.clone());
            if rt.name != canonical_name {
                tensors.insert(rt.name, info.clone());
            }
            tensors.insert(canonical_name, info);
        }

        Ok(Self {
            path,
            mmap,
            version,
            alignment,
            data_section_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn data_section_offset(&self) -> usize {
        self.data_section_offset
    }

    pub fn mmap_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(GgufValue::as_usize)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_order
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    pub fn require_tensor(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing required GGUF tensor `{name}` in {}", self.path.display()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.require_tensor(name)?;
        Ok(&self.mmap[info.file_offset..info.file_offset + info.byte_len])
    }

    /// Reads or dequantizes any supported GGUF tensor (`F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`Q6K`) to host `Vec<f32>`.
    pub fn tensor_to_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.require_tensor(name)?;
        let raw = &self.mmap[info.file_offset..info.file_offset + info.byte_len];
        let n = info.num_elements();
        match info.dtype {
            GgmlDType::F32 => {
                let mut out = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
            GgmlDType::F16 => {
                let mut out = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
                Ok(out)
            }
            GgmlDType::BF16 => {
                let mut out = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    out.push(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
                Ok(out)
            }
            GgmlDType::Q4_0 => Ok(crate::backends::cpu::CpuBackend::dequantize_q4_0(raw)),
            GgmlDType::Q8_0 => Ok(crate::backends::cpu::CpuBackend::dequantize_q8_0(raw)),
            GgmlDType::Q6K => Ok(crate::backends::cpu::CpuBackend::dequantize_q6_k(raw)),
            other => bail!(
                "tensor_to_f32_vec does not support {other:?} for `{name}`"
            ),
        }
    }

    /// Extracts an embedded UTF-8 file stored as a GGUF string or byte array (e.g. `audiocpp.embedded_files.*`).
    pub fn embedded_utf8(&self, key: &str) -> Result<Option<String>> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };
        let Some(bytes) = val.as_bytes() else {
            bail!("metadata key `{key}` is neither string nor byte array");
        };
        let text = std::str::from_utf8(bytes)
            .with_context(|| format!("embedded file `{key}` is not valid UTF-8"))?;
        Ok(Some(text.to_owned()))
    }
}

const fn align_up(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .context("GGUF cursor offset overflow")?;
        if end > self.buf.len() {
            bail!("unexpected EOF at byte {} reading {n} bytes", self.pos);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, val_type: u32) -> Result<GgufValue> {
        match val_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_bool()?)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                match elem_type {
                    0 | 1 => Ok(GgufValue::Bytes(self.read_bytes(len)?.to_vec())),
                    4 => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_u32()?);
                        }
                        Ok(GgufValue::U32s(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_i32()?);
                        }
                        Ok(GgufValue::I32s(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_f32()?);
                        }
                        Ok(GgufValue::F32s(v))
                    }
                    7 => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_bool()?);
                        }
                        Ok(GgufValue::Bools(v))
                    }
                    8 => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_string()?);
                        }
                        Ok(GgufValue::Strings(v))
                    }
                    _ => {
                        let mut v = Vec::with_capacity(len);
                        for _ in 0..len {
                            v.push(self.read_value(elem_type)?);
                        }
                        Ok(GgufValue::Values(v))
                    }
                }
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => bail!("unknown GGUF metadata value type {other}"),
        }
    }
}
