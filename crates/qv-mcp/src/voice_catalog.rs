use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use futures_util::StreamExt;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use qv_core::{BuiltinVoiceDescriptor, builtin_tts_voices};
use qv_models::resolve_models_cache_dir;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const LAION_6K_HF_DATASET: &str = "laion/6k-diverse-reference-voices";
pub const LAION_6K_BASE_RESOLVE_URL: &str =
    "https://huggingface.co/datasets/laion/6k-diverse-reference-voices/resolve/main";
const MAX_VOICE_DOWNLOAD_BYTES: usize = 50 * 1024 * 1024; // 50 MiB safety cap for direct URLs
const TARGET_REF_SAMPLE_RATE_HZ: u32 = 16_000;

/// Compact, agent-friendly summary of a voice from `laion/6k-diverse-reference-voices`
/// (omitting raw 99-float `dims_raw` / `dims_enh` vectors so MCP tool responses stay crisp).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaionVoiceSummary {
    pub cid: String,
    pub voice_ref: String,
    pub name: String,
    pub gender: Option<String>,
    pub age: Option<String>,
    pub language: Option<String>,
    pub accent: Option<String>,
    pub tagline: Option<String>,
    pub tags: Vec<String>,
    pub source: String,
    pub shard: String,
    pub dnsmos_orig: Option<f32>,
    pub dnsmos_sidon: Option<f32>,
    pub dnsmos_cbx: Option<f32>,
    pub best_version: Option<String>,
    #[serde(skip_serializing_if = "HashMap::is_empty", default)]
    pub key_dims: HashMap<String, f32>,
}

/// Richer per-voice record extracted from `<cid>.json` inside the WebDataset shard when a voice is fetched.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedVoiceRef {
    /// `"file"`, `"url"`, or `"laion_6k_cbx"`.
    pub source_kind: String,
    /// Original specifier passed by caller (path, URL, or `laion:<cid>`).
    pub source_spec: String,
    /// Local 16 kHz mono PCM16 RIFF `.wav` path ready for `Ming3TtsSynthesizer`.
    pub resolved_wav_path: PathBuf,
    /// Human-readable voice label.
    pub label: String,
    /// Duration of the decoded reference clip in seconds.
    pub duration_sec: f32,
    /// Populated when resolved from `laion/6k-diverse-reference-voices` (`cbx` audio variant).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laion_voice: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimCatalogEntry {
    pub i: usize,
    pub code: String,
    pub name: String,
    pub group: String,
    #[serde(default)]
    pub desc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimFilterCondition {
    pub dim: String,
    /// `"ge"` (`>=`) or `"le"` (`<=`).
    pub op: String,
    pub value: f32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LaionVoiceSearchQuery {
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub gender: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub accent: Option<String>,
    #[serde(default)]
    pub age: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub min_dnsmos_cbx: Option<f32>,
    #[serde(default)]
    pub dim_filters: Vec<DimFilterCondition>,
    /// `"enhanced"` (SIDON-scored `dims_enh.npy`, default) or `"raw"` (`dims.npy`).
    #[serde(default)]
    pub dims_version: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct ShardOffsetEntry {
    scanned_up_to: u64,
    complete: bool,
    /// Maps member name (e.g. `"k34_age2_bg1.cbx.mp3"` or `"k34_age2_bg1.json"`) -> `(byte_offset, byte_len)`.
    members: HashMap<String, (u64, u64)>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct TarRangeIndex {
    shards: HashMap<String, ShardOffsetEntry>,
}

struct CachedLaionIndex {
    rows: Vec<LaionVoiceSummary>,
    by_cid: HashMap<String, usize>,
    dim_catalog: Vec<DimCatalogEntry>,
    code_to_idx: HashMap<String, usize>,
    dims_raw: Option<Vec<f32>>, // [n_rows * 99]
    dims_enh: Option<Vec<f32>>, // [n_rows * 99]
}

static LAION_INDEX_CACHE: OnceLock<tokio::sync::Mutex<Option<CachedLaionIndex>>> = OnceLock::new();
static TAR_INDEX_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn laion_cache_mutex() -> &'static tokio::sync::Mutex<Option<CachedLaionIndex>> {
    LAION_INDEX_CACHE.get_or_init(|| tokio::sync::Mutex::new(None))
}

fn tar_index_mutex() -> &'static Mutex<()> {
    TAR_INDEX_LOCK.get_or_init(|| Mutex::new(()))
}

pub fn voices_cache_dir() -> Result<PathBuf, String> {
    let models_dir = resolve_models_cache_dir(None).map_err(|e| e.to_string())?;
    let root = models_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(models_dir);
    let dir = root.join("voices");
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create voices cache dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent("quixivoice-mcp/0.1")
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| format!("failed to initialize HTTP client: {e}"))
}

/// Full MCP voice catalog payload returned by `voice.list` and `quixivoice://voices/catalog`.
pub fn build_voices_catalog_payload(active_default: &qv_core::VoiceSessionConfig) -> Value {
    let builtin: Vec<BuiltinVoiceDescriptor> = builtin_tts_voices();
    json!({
        "tts_model": "Ming-3.0-TTS-0.5B-Q8_0",
        "builtin_voices": builtin,
        "active_default_voice": active_default,
        "zero_shot_voice_ref": {
            "description": "Pass `voice_ref` (or `laion_key`) to `voice.configure` to clone any speaker timbre via Ming 3.0 TTS's embedded 192-dim CAM++ speaker encoder.",
            "accepted_formats": [
                {
                    "kind": "filesystem_path",
                    "examples": ["/Users/me/voices/narrator.wav", "~/samples/mentor.mp3", "file:///tmp/ref.flac"],
                    "notes": "Supports .wav, .mp3, .flac, .ogg, and .m4a/.aac; automatically normalized to 16 kHz mono WAV."
                },
                {
                    "kind": "http_url",
                    "examples": ["https://example.com/voices/sample.wav", "https://example.com/voices/sample.mp3"],
                    "notes": "Downloaded once, decoded in pure Rust, and cached locally under the QuixiVoice voices cache."
                },
                {
                    "kind": "laion_6k_diverse_reference_voices",
                    "dataset_url": "https://huggingface.co/datasets/laion/6k-diverse-reference-voices",
                    "variant_used": "cbx (Chatterbox artifact-cleaned self-conversion clip, decoded & cached as 16 kHz mono .cbx.wav)",
                    "examples": ["k34_age2_bg1", "laion:k34_age2_bg1"],
                    "notes": "Use `voice.search` to filter the 6,064 permissively licensed (CC-BY-4.0) voices by query, gender, language, accent, tags, DNSMOS quality, or any of the 99 VoiceNet/EmoNet dimensions, then pass the chosen `cid` (`__key__`) to `voice.configure`."
                }
            ]
        }
    })
}

/// Resolves a `voice_ref` input (filesystem path, `http(s)://` URL, or `laion/6k-diverse-reference-voices`
/// `__key__` / `laion:<cid>`) into a verified local 16 kHz mono PCM16 `.wav` file ready for CAM++.
pub async fn resolve_voice_ref_input(
    voice_ref: Option<&str>,
    laion_key: Option<&str>,
) -> Result<ResolvedVoiceRef, String> {
    if let Some(cid_raw) = laion_key.map(str::trim).filter(|s| !s.is_empty()) {
        let cid = strip_laion_prefix(cid_raw);
        return resolve_laion_cbx_voice(cid).await;
    }

    let raw = voice_ref
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "empty `voice_ref`".to_string())?;

    // 1. Explicit `laion:<cid>` or `laion/6k-diverse-reference-voices:<cid>` prefix
    if let Some(cid) = try_strip_explicit_laion_prefix(raw) {
        return resolve_laion_cbx_voice(cid).await;
    }

    // 2. HTTP / HTTPS URL
    if raw.starts_with("http://") || raw.starts_with("https://") {
        return resolve_http_url_voice(raw).await;
    }

    // 3. Local filesystem path (`file://`, `~/`, `/...`, `./...`, or existing relative path)
    let expanded_path = expand_local_path(raw);
    if expanded_path.exists() {
        return resolve_local_file_voice(raw, &expanded_path);
    }

    // If it clearly looks like a filesystem path (contains `/` or `\` or `.wav`/`.mp3`), return a clear file-not-found error
    let looks_like_path = raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with("~/")
        || raw.starts_with("file://")
        || raw.contains('\\')
        || has_audio_extension(raw);
    if looks_like_path {
        return Err(format!(
            "voice_ref file does not exist: `{}`",
            expanded_path.display()
        ));
    }

    // 4. Otherwise treat bare identifier (e.g. `"k34_age2_bg1"`, `"emolia_c..."`, `"refvoice_..."`)
    // as a `__key__` (`cid`) in `laion/6k-diverse-reference-voices`!
    resolve_laion_cbx_voice(raw).await
}

fn strip_laion_prefix(s: &str) -> &str {
    try_strip_explicit_laion_prefix(s).unwrap_or(s).trim()
}

fn try_strip_explicit_laion_prefix(s: &str) -> Option<&str> {
    let trimmed = s.trim();
    for prefix in [
        "laion/6k-diverse-reference-voices:",
        "laion/6k-diverse-reference-voices/",
        "hf://datasets/laion/6k-diverse-reference-voices:",
        "laion:",
    ] {
        if trimmed.len() > prefix.len() && trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
            return Some(trimmed[prefix.len()..].trim());
        }
    }
    None
}

fn expand_local_path(raw: &str) -> PathBuf {
    let stripped = raw.strip_prefix("file://").unwrap_or(raw);
    if let Some(rest) = stripped.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(stripped)
}

fn has_audio_extension(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn sha256_hex(input: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(input);
    format!("{:x}", h.finalize())
}

fn resolve_local_file_voice(raw_spec: &str, path: &Path) -> Result<ResolvedVoiceRef, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("failed to read voice_ref file `{}`: {e}", path.display()))?;
    let ext_hint = path.extension().and_then(|e| e.to_str());
    let mono_16k = decode_bytes_to_mono_16k(&bytes, ext_hint)?;
    let duration_sec = (mono_16k.len() as f32) / (TARGET_REF_SAMPLE_RATE_HZ as f32);

    let is_riff_wav = bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    let resolved_wav_path = if is_riff_wav {
        path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
    } else {
        let out_dir = voices_cache_dir()?.join("local_wav");
        fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let digest = &sha256_hex(&bytes)[..24];
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("voice_ref");
        let wav_path = out_dir.join(format!("{}_{}.wav", sanitize_filename(stem), digest));
        if !wav_path.exists() {
            write_pcm16_wav(&wav_path, TARGET_REF_SAMPLE_RATE_HZ, &mono_16k)?;
        }
        wav_path
    };

    let label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Custom File Voice")
        .to_string();

    Ok(ResolvedVoiceRef {
        source_kind: "file".to_string(),
        source_spec: raw_spec.to_string(),
        resolved_wav_path,
        label,
        duration_sec,
        laion_voice: None,
    })
}

async fn resolve_http_url_voice(url: &str) -> Result<ResolvedVoiceRef, String> {
    let out_dir = voices_cache_dir()?.join("url_wav");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let url_hash = &sha256_hex(url.as_bytes())[..24];
    let cached_wav = out_dir.join(format!("url_{url_hash}.wav"));

    if cached_wav.exists()
        && let Ok(bytes) = fs::read(&cached_wav)
        && let Ok(mono_16k) = decode_bytes_to_mono_16k(&bytes, Some("wav"))
    {
        let duration_sec = (mono_16k.len() as f32) / (TARGET_REF_SAMPLE_RATE_HZ as f32);
        return Ok(ResolvedVoiceRef {
            source_kind: "url".to_string(),
            source_spec: url.to_string(),
            resolved_wav_path: cached_wav,
            label: url_basename_label(url),
            duration_sec,
            laion_voice: None,
        });
    }

    let client = http_client()?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("failed to download voice_ref URL `{url}`: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "voice_ref URL `{url}` returned HTTP {}",
            resp.status()
        ));
    }

    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("error reading `{url}` body: {e}"))?;
        if buf.len().saturating_add(chunk.len()) > MAX_VOICE_DOWNLOAD_BYTES {
            return Err(format!(
                "voice_ref URL `{url}` exceeds {} MiB download limit",
                MAX_VOICE_DOWNLOAD_BYTES / (1024 * 1024)
            ));
        }
        buf.extend_from_slice(&chunk);
    }

    let ext_hint = url_extension_hint(url);
    let mono_16k = decode_bytes_to_mono_16k(&buf, ext_hint.as_deref())?;
    let duration_sec = (mono_16k.len() as f32) / (TARGET_REF_SAMPLE_RATE_HZ as f32);
    write_pcm16_wav(&cached_wav, TARGET_REF_SAMPLE_RATE_HZ, &mono_16k)?;

    Ok(ResolvedVoiceRef {
        source_kind: "url".to_string(),
        source_spec: url.to_string(),
        resolved_wav_path: cached_wav,
        label: url_basename_label(url),
        duration_sec,
        laion_voice: None,
    })
}

async fn resolve_laion_cbx_voice(cid_raw: &str) -> Result<ResolvedVoiceRef, String> {
    let cid = cid_raw
        .trim()
        .trim_end_matches(".cbx.mp3")
        .trim_end_matches(".cbx.wav")
        .trim_end_matches(".orig.mp3")
        .trim_end_matches(".sidon.mp3");
    if cid.is_empty() {
        return Err("empty laion/6k-diverse-reference-voices `__key__` (`cid`)".to_string());
    }

    let laion_dir = voices_cache_dir()?.join("laion-6k");
    let cbx_wav_dir = laion_dir.join("cbx_wav");
    let meta_json_dir = laion_dir.join("meta_json");
    fs::create_dir_all(&cbx_wav_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&meta_json_dir).map_err(|e| e.to_string())?;

    let safe_cid = sanitize_filename(cid);
    let cached_wav = cbx_wav_dir.join(format!("{safe_cid}.cbx.wav"));
    let cached_meta = meta_json_dir.join(format!("{safe_cid}.json"));

    // Fast path: already extracted & converted `<cid>.cbx.wav` on disk!
    if cached_wav.exists()
        && let Ok(wav_bytes) = fs::read(&cached_wav)
        && let Ok(mono_16k) = decode_bytes_to_mono_16k(&wav_bytes, Some("wav"))
    {
        let meta_val: Option<Value> = fs::read_to_string(&cached_meta)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .map(strip_raw_dim_arrays);
        let label = meta_val
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(Value::as_str)
            .map(|n| format!("{n} ({cid})"))
            .unwrap_or_else(|| format!("LAION {cid}"));
        let duration_sec = (mono_16k.len() as f32) / (TARGET_REF_SAMPLE_RATE_HZ as f32);
        return Ok(ResolvedVoiceRef {
            source_kind: "laion_6k_cbx".to_string(),
            source_spec: format!("laion:{cid}"),
            resolved_wav_path: cached_wav,
            label,
            duration_sec,
            laion_voice: meta_val,
        });
    }

    // Look up `cid` in `metadata.parquet` (1.2 MB, cached locally) to find its exact WebDataset `.tar` shard!
    let summary = lookup_laion_summary_by_cid(cid).await?;
    let shard_name = summary.shard.clone();

    let (cbx_mp3_bytes, raw_json_opt) =
        fetch_laion_cbx_from_shard(&laion_dir, &shard_name, &summary.cid).await?;

    let mono_16k = decode_bytes_to_mono_16k(&cbx_mp3_bytes, Some("mp3"))?;
    let duration_sec = (mono_16k.len() as f32) / (TARGET_REF_SAMPLE_RATE_HZ as f32);
    write_pcm16_wav(&cached_wav, TARGET_REF_SAMPLE_RATE_HZ, &mono_16k)?;

    let meta_val = if let Some(jb) = raw_json_opt {
        let _ = fs::write(&cached_meta, &jb);
        serde_json::from_slice::<Value>(&jb)
            .ok()
            .map(strip_raw_dim_arrays)
    } else {
        serde_json::to_value(&summary).ok()
    };

    let label = format!("{} ({})", summary.name, summary.cid);
    Ok(ResolvedVoiceRef {
        source_kind: "laion_6k_cbx".to_string(),
        source_spec: format!("laion:{}", summary.cid),
        resolved_wav_path: cached_wav,
        label,
        duration_sec,
        laion_voice: meta_val,
    })
}

fn strip_raw_dim_arrays(mut v: Value) -> Value {
    if let Value::Object(ref mut map) = v {
        map.remove("dims_raw");
        map.remove("dims_enh");
    }
    v
}

async fn lookup_laion_summary_by_cid(cid: &str) -> Result<LaionVoiceSummary, String> {
    ensure_laion_parquet_loaded(false).await?;
    let guard = laion_cache_mutex().lock().await;
    let idx = guard
        .as_ref()
        .ok_or_else(|| "LAION metadata index unavailable".to_string())?;
    let row_i = idx.by_cid.get(cid).copied().or_else(|| {
        idx.rows
            .iter()
            .position(|r| r.cid.eq_ignore_ascii_case(cid))
    });
    match row_i {
        Some(i) => Ok(idx.rows[i].clone()),
        None => Err(format!(
            "unknown `__key__` (`cid`) `{cid}` in `{LAION_6K_HF_DATASET}`; call `voice.search` to browse valid keys"
        )),
    }
}

/// Fetches `<cid>.cbx.mp3` (and `<cid>.json` when contiguous) from `data/{shard_name}` using:
/// 1. Exact HTTP `Range: bytes=start-end` (~50 KB) when already indexed in `tar_index.json`, OR
/// 2. Resumed streaming scan from `scanned_up_to` that records all passed 512-byte POSIX tar headers
///    into `tar_index.json` and aborts the HTTP stream immediately once `<cid>.cbx.mp3` + `<cid>.json` arrive!
async fn fetch_laion_cbx_from_shard(
    laion_dir: &Path,
    shard_name: &str,
    cid: &str,
) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
    let index_path = laion_dir.join("tar_index.json");
    let target_cbx = format!("{cid}.cbx.mp3");
    let target_json = format!("{cid}.json");
    let shard_url = format!("{LAION_6K_BASE_RESOLVE_URL}/data/{shard_name}");
    let client = http_client()?;

    let existing_ranges = {
        let _lk = tar_index_mutex().lock().unwrap();
        let idx = load_tar_index(&index_path);
        idx.shards.get(shard_name).cloned()
    };

    if let Some(entry) = &existing_ranges
        && let Some(&(cbx_off, cbx_len)) = entry.members.get(&target_cbx)
    {
        let cbx_bytes = fetch_exact_range(&client, &shard_url, cbx_off, cbx_len).await?;
        let json_bytes = if let Some(&(j_off, j_len)) = entry.members.get(&target_json) {
            fetch_exact_range(&client, &shard_url, j_off, j_len)
                .await
                .ok()
        } else {
            None
        };
        return Ok((cbx_bytes, json_bytes));
    }

    let resume_offset = existing_ranges
        .as_ref()
        .map(|e| e.scanned_up_to)
        .unwrap_or(0);
    let mut req = client.get(&shard_url);
    if resume_offset > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={resume_offset}-"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("failed to stream LAION shard `{shard_name}`: {e}"))?;
    let status = resp.status();
    if !(status.is_success() || status == reqwest::StatusCode::PARTIAL_CONTENT) {
        return Err(format!(
            "HuggingFace shard `{shard_name}` returned HTTP {status}"
        ));
    }

    // If server ignored Range (200 instead of 206), start from byte 0
    let mut stream_pos: u64 = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        resume_offset
    } else {
        0
    };

    let mut newly_indexed: Vec<(String, u64, u64)> = Vec::new();
    let mut found_cbx: Option<Vec<u8>> = None;
    let mut found_json: Option<Vec<u8>> = None;
    let mut pending_long_name: Option<String> = None;

    let mut buf: Vec<u8> = Vec::with_capacity(256 * 1024);
    let mut read_cursor: usize = 0;
    let mut stream = resp.bytes_stream();

    // Helper macro-like closure via async loop: ensure at least `need` unread bytes in `buf[read_cursor..]`
    'tar_scan: loop {
        while buf.len() - read_cursor < 512 {
            match stream.next().await {
                Some(Ok(chunk)) => {
                    if read_cursor > 1024 * 1024 {
                        buf.drain(..read_cursor);
                        read_cursor = 0;
                    }
                    buf.extend_from_slice(&chunk);
                }
                Some(Err(e)) => {
                    return Err(format!("stream error scanning `{shard_name}`: {e}"));
                }
                None => break 'tar_scan,
            }
        }

        let hdr = &buf[read_cursor..read_cursor + 512];
        if hdr.iter().all(|&b| b == 0) {
            stream_pos += 512;
            break;
        }

        let size = parse_tar_octal_or_bin(&hdr[124..136])?;
        let typeflag = hdr[156];
        let raw_name = parse_tar_header_name(hdr);
        let member_name = pending_long_name.take().unwrap_or(raw_name);

        let data_offset = stream_pos + 512;
        let padded_size = size.div_ceil(512) * 512;
        let total_advance = 512usize
            .checked_add(padded_size as usize)
            .ok_or_else(|| "tar member size overflow".to_string())?;

        // Ensure the entire member payload is buffered if we need its contents (or skip past it)
        let need_payload = typeflag == b'L'
            || typeflag == b'x'
            || member_name == target_cbx
            || member_name == target_json;

        if need_payload {
            while buf.len() - read_cursor < total_advance {
                match stream.next().await {
                    Some(Ok(chunk)) => {
                        if read_cursor > 1024 * 1024 {
                            buf.drain(..read_cursor);
                            read_cursor = 0;
                        }
                        buf.extend_from_slice(&chunk);
                    }
                    Some(Err(e)) => {
                        return Err(format!("stream error reading `{member_name}`: {e}"));
                    }
                    None => {
                        return Err(format!(
                            "unexpected EOF reading `{member_name}` in `{shard_name}`"
                        ));
                    }
                }
            }
            let payload = &buf[read_cursor + 512..read_cursor + 512 + (size as usize)];
            if typeflag == b'L' {
                let end = payload
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(payload.len());
                pending_long_name = Some(String::from_utf8_lossy(&payload[..end]).into_owned());
            } else if typeflag == b'x' {
                if let Some(pax_path) = parse_pax_path(payload) {
                    pending_long_name = Some(pax_path);
                }
            } else {
                newly_indexed.push((member_name.clone(), data_offset, size));
                if member_name == target_cbx {
                    found_cbx = Some(payload.to_vec());
                } else if member_name == target_json {
                    found_json = Some(payload.to_vec());
                }
            }
            read_cursor += total_advance;
            stream_pos += total_advance as u64;
        } else {
            if typeflag == 0 || typeflag == b'0' {
                newly_indexed.push((member_name.clone(), data_offset, size));
            }
            // Advance `total_advance` bytes through `buf` + `stream` without retaining payload
            let mut remaining = total_advance;
            let avail = buf.len() - read_cursor;
            if avail >= remaining {
                read_cursor += remaining;
            } else {
                remaining -= avail;
                buf.clear();
                read_cursor = 0;
                while remaining > 0 {
                    match stream.next().await {
                        Some(Ok(chunk)) => {
                            if chunk.len() <= remaining {
                                remaining -= chunk.len();
                            } else {
                                buf.extend_from_slice(&chunk[remaining..]);
                                remaining = 0;
                            }
                        }
                        Some(Err(e)) => {
                            return Err(format!("stream error skipping tar entry: {e}"));
                        }
                        None => {
                            return Err(format!("unexpected EOF skipping `{member_name}`"));
                        }
                    }
                }
            }
            stream_pos += total_advance as u64;

            // Notice WebDataset groups `<cid>.orig.mp3`, `<cid>.sidon.mp3`, `<cid>.cbx.mp3`, `<cid>.json`
            // contiguously: if we already captured `found_cbx` and just moved onto a DIFFERENT `cid`, stop immediately!
            if found_cbx.is_some() && !member_name.starts_with(cid) {
                break;
            }
        }

        if found_cbx.is_some() && found_json.is_some() {
            break;
        }
    }

    // Persist newly discovered member byte offsets so future requests in this shard take <80ms!
    {
        let _lk = tar_index_mutex().lock().unwrap();
        let mut idx = load_tar_index(&index_path);
        let shard_entry = idx.shards.entry(shard_name.to_string()).or_default();
        if stream_pos > shard_entry.scanned_up_to {
            shard_entry.scanned_up_to = stream_pos;
        }
        for (m_name, off, sz) in newly_indexed {
            shard_entry.members.insert(m_name, (off, sz));
        }
        save_tar_index(&index_path, &idx);
    }

    let cbx = found_cbx.ok_or_else(|| {
        format!("`{target_cbx}` not found inside `{shard_name}` in `{LAION_6K_HF_DATASET}`")
    })?;
    Ok((cbx, found_json))
}

async fn fetch_exact_range(
    client: &reqwest::Client,
    url: &str,
    offset: u64,
    size: u64,
) -> Result<Vec<u8>, String> {
    if size == 0 {
        return Err("zero-byte tar member".to_string());
    }
    let end_incl = offset + size - 1;
    let resp = client
        .get(url)
        .header(reqwest::header::RANGE, format!("bytes={offset}-{end_incl}"))
        .send()
        .await
        .map_err(|e| format!("HTTP Range fetch failed: {e}"))?;
    if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT && !resp.status().is_success() {
        return Err(format!("HTTP Range returned {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("HTTP Range body read failed: {e}"))?;
    if bytes.len() < size as usize {
        return Err(format!(
            "short Range read: expected {size} bytes, got {}",
            bytes.len()
        ));
    }
    Ok(bytes[..size as usize].to_vec())
}

fn load_tar_index(path: &Path) -> TarRangeIndex {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_tar_index(path: &Path, idx: &TarRangeIndex) {
    if let Ok(raw) = serde_json::to_string(idx) {
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, raw).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
}

fn parse_tar_header_name(hdr: &[u8]) -> String {
    let name_end = hdr[0..100].iter().position(|&b| b == 0).unwrap_or(100);
    let name = String::from_utf8_lossy(&hdr[0..name_end]);
    let is_ustar = &hdr[257..262] == b"ustar";
    if is_ustar && hdr[345] != 0 {
        let p_end = hdr[345..500].iter().position(|&b| b == 0).unwrap_or(155);
        let prefix = String::from_utf8_lossy(&hdr[345..345 + p_end]);
        format!("{prefix}/{name}")
            .trim_start_matches("./")
            .to_string()
    } else {
        name.trim_start_matches("./").to_string()
    }
}

fn parse_tar_octal_or_bin(field: &[u8]) -> Result<u64, String> {
    if field.is_empty() {
        return Ok(0);
    }
    if (field[0] & 0x80) != 0 {
        let mut acc = 0u64;
        for &b in &field[4..12.min(field.len())] {
            acc = (acc << 8) | (b as u64);
        }
        return Ok(acc);
    }
    let s = std::str::from_utf8(field)
        .unwrap_or("")
        .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|e| format!("invalid octal tar size `{s}`: {e}"))
}

fn parse_pax_path(payload: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(payload).ok()?;
    for line in text.lines() {
        if let Some((_len, rest)) = line.split_once(' ')
            && let Some(path) = rest.strip_prefix("path=")
        {
            return Some(path.trim_start_matches("./").to_string());
        }
    }
    None
}

async fn ensure_cached_file(local_path: &Path, url: &str) -> Result<(), String> {
    if local_path.exists()
        && fs::metadata(local_path)
            .map(|m| m.len() > 0)
            .unwrap_or(false)
    {
        return Ok(());
    }
    if let Some(parent) = local_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let client = http_client()?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("failed to download `{url}`: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("`{url}` returned HTTP {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("failed reading `{url}`: {e}"))?;
    let tmp = local_path.with_extension("part");
    fs::write(&tmp, &bytes).map_err(|e| format!("failed writing `{}`: {e}", tmp.display()))?;
    fs::rename(&tmp, local_path)
        .map_err(|e| format!("failed renaming `{}`: {e}", local_path.display()))?;
    Ok(())
}

async fn ensure_laion_parquet_loaded(need_full_99_dims: bool) -> Result<(), String> {
    let laion_dir = voices_cache_dir()?.join("laion-6k");
    fs::create_dir_all(&laion_dir).map_err(|e| e.to_string())?;

    let parquet_path = laion_dir.join("metadata.parquet");
    let catalog_path = laion_dir.join("dim_catalog.json");
    let dims_raw_path = laion_dir.join("dims.npy");
    let dims_enh_path = laion_dir.join("dims_enh.npy");

    {
        let guard = laion_cache_mutex().lock().await;
        if let Some(cached) = guard.as_ref()
            && (!need_full_99_dims || (cached.dims_raw.is_some() && cached.dims_enh.is_some()))
        {
            return Ok(());
        }
    }

    ensure_cached_file(
        &parquet_path,
        &format!("{LAION_6K_BASE_RESOLVE_URL}/metadata.parquet"),
    )
    .await?;
    ensure_cached_file(
        &catalog_path,
        &format!("{LAION_6K_BASE_RESOLVE_URL}/annotations/dim_catalog.json"),
    )
    .await?;

    if need_full_99_dims {
        ensure_cached_file(
            &dims_raw_path,
            &format!("{LAION_6K_BASE_RESOLVE_URL}/annotations/dims.npy"),
        )
        .await?;
        ensure_cached_file(
            &dims_enh_path,
            &format!("{LAION_6K_BASE_RESOLVE_URL}/annotations/dims_enh.npy"),
        )
        .await?;
    }

    let mut guard = laion_cache_mutex().lock().await;
    if guard.is_none() {
        let rows = parse_laion_metadata_parquet(&parquet_path)?;
        let mut by_cid = HashMap::with_capacity(rows.len());
        for (i, r) in rows.iter().enumerate() {
            by_cid.insert(r.cid.clone(), i);
        }
        let cat_raw = fs::read_to_string(&catalog_path)
            .map_err(|e| format!("failed reading dim_catalog.json: {e}"))?;
        let dim_catalog: Vec<DimCatalogEntry> = serde_json::from_str(&cat_raw)
            .map_err(|e| format!("invalid dim_catalog.json: {e}"))?;
        let mut code_to_idx = HashMap::with_capacity(dim_catalog.len());
        for c in &dim_catalog {
            code_to_idx.insert(c.code.to_ascii_uppercase(), c.i);
        }
        *guard = Some(CachedLaionIndex {
            rows,
            by_cid,
            dim_catalog,
            code_to_idx,
            dims_raw: None,
            dims_enh: None,
        });
    }

    if need_full_99_dims
        && let Some(cached) = guard.as_mut()
        && (cached.dims_raw.is_none() || cached.dims_enh.is_none())
    {
        let n_rows = cached.rows.len();
        cached.dims_raw = Some(parse_f32_npy_2d(&dims_raw_path, n_rows, 99)?);
        cached.dims_enh = Some(parse_f32_npy_2d(&dims_enh_path, n_rows, 99)?);
    }

    Ok(())
}

fn parse_laion_metadata_parquet(path: &Path) -> Result<Vec<LaionVoiceSummary>, String> {
    let file =
        fs::File::open(path).map_err(|e| format!("failed opening {}: {e}", path.display()))?;
    let reader =
        SerializedFileReader::new(file).map_err(|e| format!("parquet reader error: {e}"))?;
    let iter = reader
        .get_row_iter(None)
        .map_err(|e| format!("parquet row iter error: {e}"))?;

    let mut out = Vec::with_capacity(6_064);
    for row_res in iter {
        let row = row_res.map_err(|e| format!("parquet row decode error: {e}"))?;
        let mut cid = String::new();
        let mut name = String::new();
        let mut gender = None;
        let mut age = None;
        let mut language = None;
        let mut accent = None;
        let mut tagline = None;
        let mut tags = Vec::new();
        let mut source = String::new();
        let mut shard = String::new();
        let mut dnsmos_orig = None;
        let mut dnsmos_sidon = None;
        let mut dnsmos_cbx = None;
        let mut best_version = None;
        let mut key_dims = HashMap::new();

        for (col_name, field) in row.get_column_iter() {
            match col_name.as_str() {
                "cid" => {
                    if let Some(s) = field_as_string(field) {
                        cid = s;
                    }
                }
                "name" => {
                    if let Some(s) = field_as_string(field) {
                        name = s;
                    }
                }
                "gender" => gender = field_as_string(field),
                "age" => age = field_as_string(field),
                "language" => language = field_as_string(field),
                "accent" => accent = field_as_string(field),
                "tagline" => tagline = field_as_string(field),
                "source" => {
                    if let Some(s) = field_as_string(field) {
                        source = s;
                    }
                }
                "shard" => {
                    if let Some(s) = field_as_shard_filename(field) {
                        shard = s;
                    }
                }
                "best_version" => best_version = field_as_string(field),
                "dnsmos_orig" => dnsmos_orig = field_as_f32(field),
                "dnsmos_sidon" => dnsmos_sidon = field_as_f32(field),
                "dnsmos_cbx" => dnsmos_cbx = field_as_f32(field),
                "tags" => {
                    extract_string_list(field, &mut tags);
                }
                other if other.starts_with("dim_") && !other.ends_with("_enh") => {
                    if let Some(v) = field_as_f32(field) {
                        let code = other.trim_start_matches("dim_").to_string();
                        key_dims.insert(code, (v * 100.0).round() / 100.0);
                    }
                }
                _ => {}
            }
        }

        if !cid.is_empty() && !shard.is_empty() {
            let voice_ref = format!("laion:{cid}");
            out.push(LaionVoiceSummary {
                cid,
                voice_ref,
                name,
                gender,
                age,
                language,
                accent,
                tagline,
                tags,
                source,
                shard,
                dnsmos_orig,
                dnsmos_sidon,
                dnsmos_cbx,
                best_version,
                key_dims,
            });
        }
    }
    Ok(out)
}

fn field_as_string(f: &Field) -> Option<String> {
    match f {
        Field::Str(s) => Some(s.clone()),
        Field::Bytes(b) => std::str::from_utf8(b.data()).ok().map(ToOwned::to_owned),
        _ => None,
    }
}

fn field_as_shard_filename(f: &Field) -> Option<String> {
    match f {
        Field::Int(v) if *v >= 0 => Some(format!("voices-{v:04}.tar")),
        Field::Long(v) if *v >= 0 => Some(format!("voices-{v:04}.tar")),
        Field::Short(v) if *v >= 0 => Some(format!("voices-{v:04}.tar")),
        Field::Byte(v) if *v >= 0 => Some(format!("voices-{v:04}.tar")),
        Field::UInt(v) => Some(format!("voices-{v:04}.tar")),
        Field::ULong(v) => Some(format!("voices-{v:04}.tar")),
        Field::UShort(v) => Some(format!("voices-{v:04}.tar")),
        Field::UByte(v) => Some(format!("voices-{v:04}.tar")),
        Field::Str(s) => normalize_shard_str(s),
        Field::Bytes(b) => std::str::from_utf8(b.data()).ok().and_then(normalize_shard_str),
        _ => None,
    }
}

fn normalize_shard_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches("data/");
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.ends_with(".tar") {
        Some(trimmed.to_string())
    } else if let Ok(idx) = trimmed.parse::<u32>() {
        Some(format!("voices-{idx:04}.tar"))
    } else {
        Some(format!("{trimmed}.tar"))
    }
}

fn extract_string_list(f: &Field, out: &mut Vec<String>) {
    match f {
        Field::ListInternal(list) => {
            for elem in list.elements() {
                extract_string_list(elem, out);
            }
        }
        Field::Group(row) => {
            for (_k, sub) in row.get_column_iter() {
                extract_string_list(sub, out);
            }
        }
        other => {
            if let Some(s) = field_as_string(other) {
                out.push(s);
            }
        }
    }
}

fn field_as_f32(f: &Field) -> Option<f32> {
    match f {
        Field::Float(v) => Some(*v),
        Field::Double(v) => Some(*v as f32),
        Field::Int(v) => Some(*v as f32),
        Field::Long(v) => Some(*v as f32),
        _ => None,
    }
}

fn parse_f32_npy_2d(path: &Path, expected_rows: usize, expected_cols: usize) -> Result<Vec<f32>, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(format!("invalid .npy magic in {}", path.display()));
    }
    let major = bytes[6];
    let (hdr_len, data_start) = if major == 1 {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (len, 10 + len)
    } else {
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (len, 12 + len)
    };
    let _ = hdr_len;
    let expected_floats = expected_rows * expected_cols;
    let expected_bytes = expected_floats * 4;
    if bytes.len() < data_start + expected_bytes {
        return Err(format!(
            ".npy payload too small in {}: expected {} bytes, got {}",
            path.display(),
            data_start + expected_bytes,
            bytes.len()
        ));
    }
    let payload = &bytes[data_start..data_start + expected_bytes];
    let mut out = Vec::with_capacity(expected_floats);
    for c in payload.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

/// Searches and filters the 6,064 reference voices in `laion/6k-diverse-reference-voices`
/// over structured metadata (`gender`, `language`, `accent`, `age`, `source`, `tags`, `min_dnsmos_cbx`),
/// free-text keyword scoring, and optional AND filters over any of the 99 VoiceNet / EmoNet / Quality dimensions.
pub async fn search_laion_voices(req: LaionVoiceSearchQuery) -> Result<Value, String> {
    let need_99_dims = !req.dim_filters.is_empty();
    ensure_laion_parquet_loaded(need_99_dims).await?;

    let guard = laion_cache_mutex().lock().await;
    let idx = guard
        .as_ref()
        .ok_or_else(|| "LAION index unavailable".to_string())?;

    let use_raw_dims = req
        .dims_version
        .as_deref()
        .is_some_and(|v| v.eq_ignore_ascii_case("raw"));
    let dims_matrix = if use_raw_dims {
        idx.dims_raw.as_deref()
    } else {
        idx.dims_enh.as_deref()
    };

    // Validate requested dimension codes up front so typos produce helpful feedback
    let mut resolved_dim_filters: Vec<(usize, String, bool, f32)> = Vec::new();
    for cond in &req.dim_filters {
        let code_up = cond.dim.trim().to_ascii_uppercase();
        let Some(&col_i) = idx.code_to_idx.get(&code_up) else {
            return Err(format!(
                "unknown dimension code `{}`; call `voice.list` with `include_dim_catalog: true` to view all 99 VoiceNet/EmoNet codes",
                cond.dim
            ));
        };
        let is_ge = match cond.op.trim().to_ascii_lowercase().as_str() {
            "ge" | ">=" | "gte" => true,
            "le" | "<=" | "lte" => false,
            other => {
                return Err(format!(
                    "invalid `op` `{other}` for dim `{}`; expected `\"ge\"` or `\"le\"`",
                    cond.dim
                ));
            }
        };
        resolved_dim_filters.push((col_i, code_up, is_ge, cond.value));
    }

    let query_tokens: Vec<String> = req
        .query
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(ToOwned::to_owned)
        .collect();

    let gender_f = req.gender.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let lang_f = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let accent_f = req
        .accent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let age_f = req
        .age
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let source_f = req
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let min_cbx = req.min_dnsmos_cbx;

    let mut matched_scored: Vec<(f32, usize)> = Vec::new();
    for (row_i, row) in idx.rows.iter().enumerate() {
        if let Some(gf) = gender_f
            && !row
                .gender
                .as_deref()
                .is_some_and(|g| g.eq_ignore_ascii_case(gf))
        {
            continue;
        }
        if let Some(lf) = &lang_f
            && !row
                .language
                .as_deref()
                .is_some_and(|l| l.to_ascii_lowercase().contains(lf))
        {
            continue;
        }
        if let Some(af) = &accent_f
            && !row
                .accent
                .as_deref()
                .is_some_and(|a| a.to_ascii_lowercase().contains(af))
        {
            continue;
        }
        if let Some(agf) = &age_f
            && !row
                .age
                .as_deref()
                .is_some_and(|a| a.to_ascii_lowercase().contains(agf))
        {
            continue;
        }
        if let Some(sf) = source_f && !row.source.eq_ignore_ascii_case(sf) {
            continue;
        }
        if let Some(min_mos) = min_cbx
            && row.dnsmos_cbx.unwrap_or(0.0) < min_mos
        {
            continue;
        }
        if !req.tags.is_empty() {
            let all_tags_present = req.tags.iter().all(|want| {
                let w = want.trim().to_ascii_lowercase();
                w.is_empty()
                    || row
                        .tags
                        .iter()
                        .any(|have| have.to_ascii_lowercase().contains(&w))
            });
            if !all_tags_present {
                continue;
            }
        }
        if !resolved_dim_filters.is_empty() {
            let Some(mat) = dims_matrix else {
                continue;
            };
            let base = row_i * 99;
            let dims_ok = resolved_dim_filters
                .iter()
                .all(|&(col_i, _, is_ge, thresh)| {
                    let v = mat[base + col_i];
                    if is_ge { v >= thresh } else { v <= thresh }
                });
            if !dims_ok {
                continue;
            }
        }

        let mut score = row.dnsmos_cbx.unwrap_or(3.0) * 0.25
            + row.key_dims.get("GENU").copied().unwrap_or(0.0) * 0.15;
        if !query_tokens.is_empty() {
            let name_l = row.name.to_ascii_lowercase();
            let tag_l = row.tagline.as_deref().unwrap_or("").to_ascii_lowercase();
            let accent_l = row.accent.as_deref().unwrap_or("").to_ascii_lowercase();
            let age_l = row.age.as_deref().unwrap_or("").to_ascii_lowercase();
            let gender_l = row.gender.as_deref().unwrap_or("").to_ascii_lowercase();
            let mut kw_hits = 0usize;
            for qt in &query_tokens {
                let mut tok_score = 0.0f32;
                if row.cid.eq_ignore_ascii_case(qt) {
                    tok_score += 8.0;
                }
                if name_l.contains(qt) {
                    tok_score += 3.0;
                }
                if row.tags.iter().any(|t| t.to_ascii_lowercase().contains(qt)) {
                    tok_score += 2.5;
                }
                if tag_l.contains(qt) {
                    tok_score += 1.8;
                }
                if accent_l.contains(qt) || age_l.contains(qt) || gender_l.contains(qt) {
                    tok_score += 1.5;
                }
                if tok_score > 0.0 {
                    kw_hits += 1;
                    score += tok_score;
                }
            }
            if kw_hits == 0 {
                continue;
            }
        }
        matched_scored.push((score, row_i));
    }

    matched_scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let total_matched = matched_scored.len();
    let limit = req.limit.unwrap_or(10).clamp(1, 50);

    let results: Vec<Value> = matched_scored
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(rank, (score, row_i))| {
            let mut item = idx.rows[row_i].clone();
            if let Some(mat) = dims_matrix {
                let base = row_i * 99;
                for &(col_i, ref code, _, _) in &resolved_dim_filters {
                    let v = (mat[base + col_i] * 100.0).round() / 100.0;
                    item.key_dims.insert(code.clone(), v);
                }
            }
            let mut obj = serde_json::to_value(&item).unwrap_or_default();
            if let Value::Object(ref mut m) = obj {
                m.insert("rank".to_string(), json!(rank + 1));
                m.insert("score".to_string(), json!((score * 1000.0).round() / 1000.0));
            }
            obj
        })
        .collect();

    Ok(json!({
        "dataset": LAION_6K_HF_DATASET,
        "variant_used_by_voice_configure": "cbx",
        "total_matched": total_matched,
        "returned": results.len(),
        "how_to_apply": "Pass any result's `cid` (or `voice_ref`, e.g. `\"laion:k34_age2_bg1\"`) as `voice_ref` in `voice.configure`.",
        "results": results,
    }))
}

pub async fn get_laion_dim_catalog() -> Result<Vec<DimCatalogEntry>, String> {
    ensure_laion_parquet_loaded(false).await?;
    let guard = laion_cache_mutex().lock().await;
    Ok(guard
        .as_ref()
        .map(|c| c.dim_catalog.clone())
        .unwrap_or_default())
}

fn sanitize_filename(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn url_extension_hint(url: &str) -> Option<String> {
    let path_part = url.split('?').next().unwrap_or(url);
    Path::new(path_part)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

fn url_basename_label(url: &str) -> String {
    let path_part = url.split('?').next().unwrap_or(url);
    Path::new(path_part)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Remote URL Voice")
        .to_string()
}

/// Decodes `.wav`, `.mp3`, `.flac`, `.ogg`, or `.m4a`/`.aac` bytes into mono 16,000 Hz `f32` PCM.
pub fn decode_bytes_to_mono_16k(bytes: &[u8], ext_hint: Option<&str>) -> Result<Vec<f32>, String> {
    let (mono, sr) = decode_riff_wav_fast(bytes)
        .or_else(|_| decode_symphonia_mono(bytes, ext_hint))?;
    resample_linear_or_sinc(&mono, sr, TARGET_REF_SAMPLE_RATE_HZ)
}

fn decode_riff_wav_fast(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF WAVE header".to_string());
    }
    let mut fmt_tag = 0u16;
    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let cid = &bytes[pos..pos + 4];
        let csize = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let bstart = pos + 8;
        let bend = bstart.saturating_add(csize).min(bytes.len());
        let body = &bytes[bstart..bend];
        if cid == b"fmt " && body.len() >= 16 {
            let raw_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
            fmt_tag = if raw_tag == 0xFFFE && body.len() >= 26 {
                u16::from_le_bytes([body[24], body[25]])
            } else {
                raw_tag
            };
        } else if cid == b"data" {
            data_slice = Some(body);
            break;
        }
        pos = bend + (csize & 1);
    }
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid WAV fmt chunk".to_string());
    }
    let interleaved: Vec<f32> = match (fmt_tag, bits) {
        (1, 16) => data
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
            .collect(),
        _ => return Err("defer non-PCM16/F32 WAV to symphonia".to_string()),
    };
    if interleaved.is_empty() {
        return Err("empty WAV audio".to_string());
    }
    if channels == 1 {
        return Ok((interleaved, sample_rate));
    }
    let inv = 1.0f32 / (channels as f32);
    let mono = interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().copied().sum::<f32>() * inv)
        .collect();
    Ok((mono, sample_rate))
}

fn decode_symphonia_mono(bytes: &[u8], ext_hint: Option<&str>) -> Result<(Vec<f32>, u32), String> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("audio format probe failed: {e}"))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "no audio track in file".to_string())?;
    let track_id = track.id;
    let mut sr = track.codec_params.sample_rate.unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("codec init failed: {e}"))?;

    let mut mono = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => return Err(format!("audio packet read error: {err}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(format!("audio decode error: {err}")),
        };
        let spec = *decoded.spec();
        if sr == 0 {
            sr = spec.rate;
        }
        let ch = spec.channels.count().max(1);
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let mut sbuf = SampleBuffer::<f32>::new(frames as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let raw = sbuf.samples();
        if ch == 1 {
            mono.extend_from_slice(raw);
        } else {
            let inv = 1.0f32 / (ch as f32);
            for f in raw.chunks_exact(ch) {
                mono.push(f.iter().copied().sum::<f32>() * inv);
            }
        }
    }
    if mono.is_empty() || sr == 0 {
        return Err("decoded zero audio samples".to_string());
    }
    Ok((mono, sr))
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn resample_linear_or_sinc(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>, String> {
    if in_rate == 0 || out_rate == 0 {
        return Err("sample rate must be > 0".to_string());
    }
    if input.is_empty() || in_rate == out_rate {
        return Ok(input.to_vec());
    }
    let gcd = gcd_u32(in_rate, out_rate);
    let orig_freq = (in_rate / gcd) as isize;
    let new_freq = (out_rate / gcd) as isize;
    let lowpass_filter_width = 6isize;
    let rolloff = 0.99f64;
    let base_freq = (orig_freq.min(new_freq) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64) * (orig_freq as f64) / base_freq).ceil() as isize;

    let out_len = ((input.len() as u64) * (new_freq as u64)).div_ceil(orig_freq as u64) as usize;
    let mut output = vec![0.0f32; out_len];
    let kernel_len = (2 * width + 1) as usize;
    let mut kernels = vec![0.0f32; (new_freq as usize) * kernel_len];
    let scale = base_freq / (orig_freq as f64);

    for phase in 0..new_freq {
        let row = &mut kernels[(phase as usize) * kernel_len..(phase as usize + 1) * kernel_len];
        for (idx, k) in (-width..=width).enumerate() {
            let t_scaled = (-(phase as f64) / (new_freq as f64) + (k as f64)) * base_freq
                / (orig_freq as f64);
            let win_pos = t_scaled / (lowpass_filter_width as f64);
            if win_pos.abs() >= 1.0 {
                row[idx] = 0.0;
            } else {
                let window = 0.5 * (1.0 + (std::f64::consts::PI * win_pos).cos());
                let sinc = if t_scaled.abs() < 1e-12 {
                    1.0
                } else {
                    let x = std::f64::consts::PI * t_scaled;
                    x.sin() / x
                };
                row[idx] = (window * sinc * scale) as f32;
            }
        }
    }

    let n_in = input.len() as isize;
    for (out_idx, out_slot) in output.iter_mut().enumerate() {
        let num = (out_idx as isize) * orig_freq;
        let center = num / new_freq;
        let phase = (num % new_freq) as usize;
        let row = &kernels[phase * kernel_len..(phase + 1) * kernel_len];
        let mut acc = 0.0f32;
        for (idx, k) in (-width..=width).enumerate() {
            let src_i = center + k;
            if src_i >= 0 && src_i < n_in {
                acc += input[src_i as usize] * row[idx];
            }
        }
        *out_slot = acc;
    }
    Ok(output)
}

pub fn write_pcm16_wav(path: &Path, sample_rate: u32, mono: &[f32]) -> Result<(), String> {
    let data_bytes = (mono.len() as u32) * 2;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in mono {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    let tmp = path.with_extension("wav.part");
    fs::write(&tmp, &out).map_err(|e| format!("failed writing {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("failed renaming {}: {e}", path.display()))
}
