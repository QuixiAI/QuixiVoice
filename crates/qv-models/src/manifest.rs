use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// Embedded compile-time copy of `models.toml` so standalone `quixivoice` / `quixivoice.exe`
/// runs anywhere with zero external config or git checkout required.
pub const EMBEDDED_MANIFEST_TOML: &str = include_str!("../../../models.toml");

#[derive(Debug, Clone, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub models: Vec<ModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub role: String,
    pub stage: String,
    pub mvp_required: bool,
    pub hf_repo: String,
    pub hf_revision: String,
    #[serde(default)]
    pub pinned_commit: String,
    pub filename: String,
    #[serde(default)]
    pub local_filename: Option<String>,
    pub size_bytes: u64,
    #[serde(default)]
    pub sha256: String,
    pub license: String,
    pub license_approved: bool,
    #[serde(default)]
    pub notes: String,
}

impl ModelEntry {
    pub fn target_filename(&self) -> &str {
        self.local_filename.as_deref().unwrap_or(&self.filename)
    }

    pub fn effective_revision(&self) -> &str {
        if self.pinned_commit.trim().is_empty() {
            &self.hf_revision
        } else {
            &self.pinned_commit
        }
    }

    /// Namespaced path inside the OS cache: `<cache_root>/<model_id>/<target_filename>`.
    pub fn cached_file_path(&self, cache_root: &Path) -> PathBuf {
        cache_root.join(&self.id).join(self.target_filename())
    }

    pub fn part_file_path(&self, cache_root: &Path) -> PathBuf {
        cache_root
            .join(&self.id)
            .join(format!("{}.part", self.target_filename()))
    }

    pub fn receipt_file_path(&self, cache_root: &Path) -> PathBuf {
        cache_root
            .join(&self.id)
            .join(format!("{}.sha256", self.target_filename()))
    }

    pub fn download_url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.hf_repo,
            self.effective_revision(),
            self.filename
        )
    }
}

pub fn load_embedded_manifest() -> Result<ModelManifest> {
    let manifest: ModelManifest =
        toml::from_str(EMBEDDED_MANIFEST_TOML).context("failed to parse embedded models.toml")?;
    if manifest.schema_version != 1 {
        bail!(
            "unsupported embedded manifest schema_version {}",
            manifest.schema_version
        );
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_parses_and_pins_all_mvp_hashes() {
        let manifest = load_embedded_manifest().unwrap();
        let mvp: Vec<_> = manifest.models.iter().filter(|m| m.mvp_required).collect();
        assert_eq!(mvp.len(), 4);
        for entry in mvp {
            assert!(
                entry.license_approved,
                "MVP model {} must have approved license",
                entry.id
            );
            assert_eq!(
                entry.sha256.len(),
                64,
                "MVP model {} must have 64-hex-char SHA-256",
                entry.id
            );
            assert!(
                !entry.pinned_commit.is_empty(),
                "MVP model {} must have pinned HF commit",
                entry.id
            );
        }
    }
}
