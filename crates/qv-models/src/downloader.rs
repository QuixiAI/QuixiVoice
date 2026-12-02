use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use indicatif::{HumanBytes, ProgressBar, ProgressStyle};
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, RANGE, USER_AGENT};
use sha2::{Digest, Sha256};

use crate::manifest::{ModelEntry, load_embedded_manifest};

#[derive(Debug, Clone, Default)]
pub struct DownloadOptions {
    /// Re-compute full SHA-256 from disk even if a valid `.sha256` receipt already exists.
    pub deep_verify_existing: bool,
    /// Allow downloading Stage 2/3 unapproved-license checkpoints (local research only).
    pub allow_unapproved_license: bool,
}

#[derive(Debug, Clone)]
pub struct ResolvedMvpModels {
    pub cache_root: PathBuf,
    pub vad_model: PathBuf,
    pub asr_model: PathBuf,
    pub tts_model: PathBuf,
    pub dialogue_model: PathBuf,
}

pub fn compute_file_sha256(path: &Path) -> Result<(String, u64)> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut total_bytes = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes += n as u64;
    }
    Ok((format!("{:x}", hasher.finalize()), total_bytes))
}

fn expected_receipt_string(sha256: &str, size_bytes: u64) -> String {
    format!("{}:{size_bytes}\n", sha256.trim().to_ascii_lowercase())
}

fn write_receipt(receipt_path: &Path, sha256: &str, size_bytes: u64) -> Result<()> {
    fs::write(receipt_path, expected_receipt_string(sha256, size_bytes))
        .with_context(|| format!("failed to write receipt {}", receipt_path.display()))
}

/// Checks whether a model artifact is already present and verified in `cache_root`.
/// Fast startups check file length + sidecar `.sha256` receipt; if receipt is missing,
/// computes the full SHA-256 once and writes the receipt.
pub fn verify_cached_entry(
    cache_root: &Path,
    entry: &ModelEntry,
    deep_verify: bool,
) -> Result<bool> {
    let dest = entry.cached_file_path(cache_root);
    if !dest.exists() {
        return Ok(false);
    }

    let meta = fs::metadata(&dest)?;
    let actual_len = meta.len();
    let expected_hash = entry.sha256.trim().to_ascii_lowercase();
    let receipt_path = entry.receipt_file_path(cache_root);

    if !deep_verify
        && !expected_hash.is_empty()
        && let Ok(receipt) = fs::read_to_string(&receipt_path)
        && receipt == expected_receipt_string(&expected_hash, actual_len)
    {
        return Ok(true);
    }

    let (actual_hash, hashed_len) = compute_file_sha256(&dest)?;
    if expected_hash.is_empty() {
        return Ok(hashed_len > 0);
    }
    if actual_hash != expected_hash {
        return Ok(false);
    }

    let _ = write_receipt(&receipt_path, &actual_hash, hashed_len);
    Ok(true)
}

async fn download_single_model(
    client: &reqwest::Client,
    cache_root: &Path,
    entry: &ModelEntry,
    index: usize,
    total: usize,
    allow_unapproved: bool,
) -> Result<PathBuf> {
    if !entry.license_approved && !allow_unapproved {
        bail!(
            "Refusing to download `{}`: license `{}` is marked license_approved = false.",
            entry.id,
            entry.license
        );
    }

    let dest = entry.cached_file_path(cache_root);
    let part_path = entry.part_file_path(cache_root);
    let receipt_path = entry.receipt_file_path(cache_root);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create cache dir {}", parent.display()))?;
    }

    let resume_offset = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let url = entry.download_url();

    let mut req = client.get(&url).header(USER_AGENT, "QuixiVoice/0.1.0");
    if let Ok(token) = std::env::var("HF_TOKEN")
        && !token.trim().is_empty()
    {
        req = req.header(AUTHORIZATION, format!("Bearer {}", token.trim()));
    }
    if resume_offset > 0 {
        req = req.header(RANGE, format!("bytes={resume_offset}-"));
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("network error requesting {url}"))?;

    let status = resp.status();
    if status == StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = fs::remove_file(&part_path);
        return Box::pin(download_single_model(
            client,
            cache_root,
            entry,
            index,
            total,
            allow_unapproved,
        ))
        .await;
    }
    if !status.is_success() {
        bail!("HTTP {status} while downloading `{}` from {url}", entry.id);
    }

    let is_resumed = resume_offset > 0 && status == StatusCode::PARTIAL_CONTENT;
    let total_bytes = if is_resumed {
        resp.content_length()
            .map(|rem| resume_offset + rem)
            .unwrap_or(entry.size_bytes)
    } else {
        resp.content_length().unwrap_or(entry.size_bytes)
    };

    let pb = ProgressBar::new(total_bytes);
    let style = ProgressStyle::with_template(
        "  [{prefix}] {msg:<42} [{bar:28.cyan/blue}] {bytes:>10}/{total_bytes:<10} ({bytes_per_sec}, ETA {eta})",
    )
    .expect("valid progress bar template")
    .progress_chars("█▓░");
    pb.set_style(style);
    pb.set_prefix(format!("{index}/{total}"));
    pb.set_message(entry.target_filename().to_string());

    let mut hasher = Sha256::new();
    let mut written_bytes = 0u64;

    let mut file = if is_resumed {
        // Feed already-downloaded `.part` prefix into SHA-256 so final verification is exact.
        let existing = File::open(&part_path)?;
        let mut reader = BufReader::with_capacity(1024 * 1024, existing);
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            written_bytes += n as u64;
        }
        pb.set_position(written_bytes);
        OpenOptions::new().append(true).open(&part_path)?
    } else {
        File::create(&part_path)
            .with_context(|| format!("failed to create {}", part_path.display()))?
    };

    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.with_context(|| format!("stream interrupted for `{}`", entry.id))?;
        file.write_all(&chunk)?;
        hasher.update(&chunk);
        written_bytes += chunk.len() as u64;
        pb.set_position(written_bytes);
    }
    file.flush()?;
    drop(file);

    pb.finish_and_clear();

    let actual_sha256 = format!("{:x}", hasher.finalize());
    let expected_sha256 = entry.sha256.trim().to_ascii_lowercase();
    if !expected_sha256.is_empty() && actual_sha256 != expected_sha256 {
        let _ = fs::remove_file(&part_path);
        bail!(
            "SHA-256 verification failed for `{}`!\n  expected: {}\n  actual:   {}\n  Removed corrupt partial file.",
            entry.id,
            expected_sha256,
            actual_sha256
        );
    }

    if dest.exists() {
        let _ = fs::remove_file(&dest);
    }
    fs::rename(&part_path, &dest).with_context(|| {
        format!(
            "failed to finalize {} -> {}",
            part_path.display(),
            dest.display()
        )
    })?;

    if !expected_sha256.is_empty() {
        write_receipt(&receipt_path, &actual_sha256, written_bytes)?;
    }

    eprintln!(
        "  [OK] [{index}/{total}] {} ({}, sha256 verified)",
        entry.target_filename(),
        HumanBytes(written_bytes)
    );

    Ok(dest)
}

/// Ensures the requested slice of `ModelEntry` items exists in `cache_root`, displaying
/// a `"One-time model download"` banner and live progress bars if any are missing.
pub async fn ensure_models(
    cache_root: &Path,
    entries: &[ModelEntry],
    opts: DownloadOptions,
) -> Result<Vec<PathBuf>> {
    let mut missing: Vec<&ModelEntry> = Vec::new();
    for entry in entries {
        if !verify_cached_entry(cache_root, entry, opts.deep_verify_existing)? {
            missing.push(entry);
        }
    }

    if !missing.is_empty() {
        let bytes_to_fetch: u64 = missing.iter().map(|m| m.size_bytes).sum();
        eprintln!();
        eprintln!("======================================================================");
        eprintln!(
            "  QuixiVoice — One-time model download ({} {}, ~{})",
            missing.len(),
            if missing.len() == 1 { "model" } else { "models" },
            HumanBytes(bytes_to_fetch)
        );
        eprintln!("  Cache directory: {}", cache_root.display());
        eprintln!("======================================================================");

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(120))
            .build()
            .context("failed to initialize HTTPS download client")?;

        let total = missing.len();
        for (idx, entry) in missing.into_iter().enumerate() {
            download_single_model(
                &client,
                cache_root,
                entry,
                idx + 1,
                total,
                opts.allow_unapproved_license,
            )
            .await?;
        }
        eprintln!("  All required models are cached and verified.\n");
    }

    Ok(entries
        .iter()
        .map(|e| e.cached_file_path(cache_root))
        .collect())
}

/// Ensures all 4 MVP models (Silero VAD, Nemotron 3.5 ASR, Ming 3.0 TTS, Gemma 4 E2B)
/// are present and verified in `cache_root`, downloading any missing ones automatically.
pub async fn ensure_mvp_models(
    cache_root: &Path,
    deep_verify_existing: bool,
) -> Result<ResolvedMvpModels> {
    let manifest = load_embedded_manifest()?;
    let mvp_entries: Vec<ModelEntry> = manifest
        .models
        .into_iter()
        .filter(|m| m.mvp_required)
        .collect();

    ensure_models(
        cache_root,
        &mvp_entries,
        DownloadOptions {
            deep_verify_existing,
            allow_unapproved_license: false,
        },
    )
    .await?;

    let find_role = |role: &str| -> Result<PathBuf> {
        mvp_entries
            .iter()
            .find(|m| m.role == role)
            .map(|m| m.cached_file_path(cache_root))
            .with_context(|| format!("missing MVP model with role `{role}` in models.toml"))
    };

    Ok(ResolvedMvpModels {
        cache_root: cache_root.to_path_buf(),
        vad_model: find_role("vad")?,
        asr_model: find_role("asr")?,
        tts_model: find_role("tts")?,
        dialogue_model: find_role("dialogue")?,
    })
}
