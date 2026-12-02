use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use indicatif::HumanBytes;
use qv_models::{
    DownloadOptions, ModelEntry, ModelManifest, ensure_models, load_embedded_manifest,
    resolve_models_cache_dir, verify_cached_entry,
};

#[derive(Parser)]
#[command(name = "xtask", about = "QuixiVoice workspace automation")]
struct Cli {
    /// Override OS model cache directory
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect, download, and checksum-verify model artifacts in the OS model cache
    Models {
        #[command(subcommand)]
        action: ModelCommand,
    },
}

#[derive(Subcommand)]
enum ModelCommand {
    /// Print the resolved cross-platform OS cache directory
    Path,
    /// List declared model artifacts, sizes, licenses, and OS cache status
    List,
    /// Download artifacts into the OS cache with live progress bars and SHA-256 verification
    Fetch {
        /// Fetch a specific model by manifest `id`
        #[arg(long)]
        id: Option<String>,
        /// Fetch all approved MVP-required artifacts
        #[arg(long)]
        mvp: bool,
        /// Override the license gate for unapproved Stage 2/3 artifacts (local research only)
        #[arg(long, default_value_t = false)]
        allow_unapproved_license: bool,
    },
    /// Deep-verify SHA-256 checksums of cached artifacts byte-for-byte
    Verify {
        /// Fail if any `mvp_required = true` artifact is missing from the OS cache
        #[arg(long, default_value_t = false)]
        require_mvp: bool,
    },
}

fn cmd_list(cache_dir: &Path, manifest: &ModelManifest) -> Result<()> {
    println!("Cache directory: {}\n", cache_dir.display());
    println!(
        "{:<40} {:<12} {:<10} {:<26} {:<9} STATUS",
        "ID", "ROLE", "SIZE", "LICENSE", "APPROVED"
    );
    println!("{}", "-".repeat(114));
    for m in &manifest.models {
        let cached = verify_cached_entry(cache_dir, m, false)?;
        let status = if cached { "cached" } else { "missing" };
        println!(
            "{:<40} {:<12} {:<10} {:<26} {:<9} {}",
            m.id,
            m.role,
            HumanBytes(m.size_bytes).to_string(),
            m.license,
            if m.license_approved { "yes" } else { "BLOCKED" },
            status
        );
        if !m.notes.is_empty() {
            println!("  └─ {}", m.notes);
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cache_dir = resolve_models_cache_dir(cli.models_dir.as_deref())?;
    let manifest = load_embedded_manifest()?;

    match cli.command {
        Commands::Models { action } => match action {
            ModelCommand::Path => {
                println!("{}", cache_dir.display());
            }
            ModelCommand::List => {
                cmd_list(&cache_dir, &manifest)?;
            }
            ModelCommand::Fetch {
                id,
                mvp,
                allow_unapproved_license,
            } => {
                let selected: Vec<ModelEntry> = match (id.as_deref(), mvp) {
                    (Some(target_id), _) => {
                        let found = manifest
                            .models
                            .iter()
                            .find(|m| m.id == target_id)
                            .cloned()
                            .with_context(|| format!("unknown model id `{target_id}`"))?;
                        vec![found]
                    }
                    (None, true) => manifest
                        .models
                        .into_iter()
                        .filter(|m| m.mvp_required)
                        .collect(),
                    (None, false) => {
                        bail!("Pass either `--id <model-id>` or `--mvp` (run `cargo xtask models list` to inspect).")
                    }
                };

                ensure_models(
                    &cache_dir,
                    &selected,
                    DownloadOptions {
                        deep_verify_existing: false,
                        allow_unapproved_license,
                    },
                )
                .await?;
            }
            ModelCommand::Verify { require_mvp } => {
                for entry in &manifest.models {
                    let path = entry.cached_file_path(&cache_dir);
                    if !path.exists() {
                        if require_mvp && entry.mvp_required {
                            bail!(
                                "Missing required MVP model `{}` at {}",
                                entry.id,
                                path.display()
                            );
                        }
                        continue;
                    }
                    println!("Deep-verifying {} ({})...", entry.id, path.display());
                    if !verify_cached_entry(&cache_dir, entry, true)? {
                        bail!("SHA-256 verification failed for `{}`!", entry.id);
                    }
                    println!("  [OK] verified");
                }
            }
        },
    }

    Ok(())
}
