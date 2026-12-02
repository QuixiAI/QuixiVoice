use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

pub const MODELS_DIR_ENV: &str = "QUIXIVOICE_MODELS_DIR";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetPlatform {
    Windows,
    MacOs,
    LinuxOrUnix,
}

impl TargetPlatform {
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::LinuxOrUnix
        }
    }
}

/// Resolves the cross-platform QuixiVoice model cache directory using the 4-tier precedence order:
/// 1. Explicit `--models-dir` CLI override
/// 2. `QUIXIVOICE_MODELS_DIR` environment variable
/// 3. `XDG_CACHE_HOME/quixivoice/models` (when explicitly set on macOS/Linux)
/// 4. OS-native user cache default:
///    - Windows: `%LOCALAPPDATA%\QuixiVoice\cache\models`
///    - macOS:   `$HOME/Library/Caches/quixivoice/models`
///    - Linux:   `$HOME/.cache/quixivoice/models`
pub fn resolve_models_cache_dir(cli_override: Option<&Path>) -> Result<PathBuf> {
    resolve_with_env(cli_override, TargetPlatform::current(), |key| {
        std::env::var(key).ok()
    })
}

fn non_empty_var<F>(get_env: &F, key: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    get_env(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn resolve_with_env<F>(
    cli_override: Option<&Path>,
    platform: TargetPlatform,
    get_env: F,
) -> Result<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(cli_path) = cli_override
        && !cli_path.as_os_str().is_empty()
    {
        return Ok(cli_path.to_path_buf());
    }

    if let Some(env_dir) = non_empty_var(&get_env, MODELS_DIR_ENV) {
        return Ok(PathBuf::from(env_dir));
    }

    match platform {
        TargetPlatform::Windows => {
            if let Some(local_app_data) = non_empty_var(&get_env, "LOCALAPPDATA") {
                return Ok(PathBuf::from(local_app_data)
                    .join("QuixiVoice")
                    .join("cache")
                    .join("models"));
            }
            if let Some(user_profile) = non_empty_var(&get_env, "USERPROFILE") {
                return Ok(PathBuf::from(user_profile)
                    .join("AppData")
                    .join("Local")
                    .join("QuixiVoice")
                    .join("cache")
                    .join("models"));
            }
            bail!(
                "Unable to determine Windows local cache directory (neither LOCALAPPDATA nor USERPROFILE is set). \
                 Pass --models-dir or set {MODELS_DIR_ENV}."
            );
        }
        TargetPlatform::MacOs => {
            if let Some(xdg) = non_empty_var(&get_env, "XDG_CACHE_HOME") {
                return Ok(PathBuf::from(xdg).join("quixivoice").join("models"));
            }
            if let Some(home) = non_empty_var(&get_env, "HOME") {
                return Ok(PathBuf::from(home)
                    .join("Library")
                    .join("Caches")
                    .join("quixivoice")
                    .join("models"));
            }
            bail!(
                "Unable to determine macOS cache directory (HOME is not set). \
                 Pass --models-dir or set {MODELS_DIR_ENV}."
            );
        }
        TargetPlatform::LinuxOrUnix => {
            if let Some(xdg) = non_empty_var(&get_env, "XDG_CACHE_HOME") {
                return Ok(PathBuf::from(xdg).join("quixivoice").join("models"));
            }
            if let Some(home) = non_empty_var(&get_env, "HOME") {
                return Ok(PathBuf::from(home)
                    .join(".cache")
                    .join("quixivoice")
                    .join("models"));
            }
            bail!(
                "Unable to determine cache directory (neither XDG_CACHE_HOME nor HOME is set). \
                 Pass --models-dir or set {MODELS_DIR_ENV}."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn cli_and_env_override_take_top_precedence() {
        let vars = HashMap::from([
            (MODELS_DIR_ENV, "/env/models"),
            ("HOME", "/Users/alice"),
            ("LOCALAPPDATA", "C:\\Users\\alice\\AppData\\Local"),
        ]);

        let cli = resolve_with_env(
            Some(Path::new("/custom/cli/models")),
            TargetPlatform::MacOs,
            |k| vars.get(k).map(|s| (*s).to_string()),
        )
        .unwrap();
        assert_eq!(cli, PathBuf::from("/custom/cli/models"));

        let env_chosen = resolve_with_env(None, TargetPlatform::Windows, |k| {
            vars.get(k).map(|s| (*s).to_string())
        })
        .unwrap();
        assert_eq!(env_chosen, PathBuf::from("/env/models"));
    }

    #[test]
    fn resolves_windows_localappdata_never_roaming() {
        let vars = HashMap::from([
            ("LOCALAPPDATA", "C:\\Users\\alice\\AppData\\Local"),
            ("APPDATA", "C:\\Users\\alice\\AppData\\Roaming"),
        ]);
        let resolved = resolve_with_env(None, TargetPlatform::Windows, |k| {
            vars.get(k).map(|s| (*s).to_string())
        })
        .unwrap();
        assert_eq!(
            resolved,
            PathBuf::from("C:\\Users\\alice\\AppData\\Local")
                .join("QuixiVoice")
                .join("cache")
                .join("models")
        );
    }

    #[test]
    fn resolves_macos_library_caches_and_xdg_override() {
        let mac_default = resolve_with_env(None, TargetPlatform::MacOs, |k| match k {
            "HOME" => Some("/Users/eric".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            mac_default,
            PathBuf::from("/Users/eric/Library/Caches/quixivoice/models")
        );

        let mac_xdg = resolve_with_env(None, TargetPlatform::MacOs, |k| match k {
            "HOME" => Some("/Users/eric".to_string()),
            "XDG_CACHE_HOME" => Some("/Volumes/FastSSD/cache".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            mac_xdg,
            PathBuf::from("/Volumes/FastSSD/cache/quixivoice/models")
        );
    }

    #[test]
    fn resolves_linux_xdg_and_dot_cache() {
        let linux_default = resolve_with_env(None, TargetPlatform::LinuxOrUnix, |k| match k {
            "HOME" => Some("/home/eric".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            linux_default,
            PathBuf::from("/home/eric/.cache/quixivoice/models")
        );
    }
}
