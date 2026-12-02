pub mod cache;
pub mod downloader;
pub mod manifest;

pub use cache::{MODELS_DIR_ENV, resolve_models_cache_dir};
pub use downloader::{
    DownloadOptions, ResolvedMvpModels, compute_file_sha256, ensure_models, ensure_mvp_models,
    verify_cached_entry,
};
pub use manifest::{EMBEDDED_MANIFEST_TOML, ModelEntry, ModelManifest, load_embedded_manifest};
