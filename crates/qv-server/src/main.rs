mod session;
mod web;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use qv_core::{
    DEFAULT_HARD_TIMEOUT_MS, DEFAULT_SOFT_TIMEOUT_MS, SpeculationTimeoutConfig,
    SpeculationTimeoutPatch,
};
use qv_mcp::{McpServerConfig, McpSessionStore, build_mcp_router};
use qv_models::{ensure_mvp_models, load_embedded_manifest, resolve_models_cache_dir};
use qv_runtime::RuntimeConfig;
use qv_transport::{LiveKitTransportConfig, spawn_livekit_room_worker};
use tokio::net::TcpListener;
use tracing::info;

use crate::session::{SharedVoiceEngine, run_livekit_voice_session};
use crate::web::{WebUiState, build_web_router};

#[derive(Parser, Debug)]
#[command(
    name = "quixivoice",
    about = "QuixiVoice single-process real-time conversational voice engine"
)]
struct ServerArgs {
    /// Override OS model cache directory (defaults to %LOCALAPPDATA%\QuixiVoice\cache\models on Windows,
    /// ~/Library/Caches/quixivoice/models on macOS, ~/.cache/quixivoice/models on Linux, or $QUIXIVOICE_MODELS_DIR)
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Re-hash cached model files byte-for-byte on startup instead of trusting .sha256 receipts
    #[arg(long, default_value_t = false)]
    verify_models: bool,

    /// Skip automatic first-run model download/check and run with synthetic stub executors
    #[arg(long, default_value_t = false)]
    skip_model_check: bool,

    /// Built-in Ming 3.0 TTS English voice (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`).
    /// Omit to preserve the persisted MCP voice selection (defaults to `US_Emma` on first run).
    #[arg(long)]
    voice: Option<String>,

    /// Optional reference WAV file (any sample rate) for zero-shot CAM++ speaker voice cloning
    #[arg(long)]
    voice_ref_wav: Option<PathBuf>,

    /// Default per-conversation soft speculation timeout in milliseconds (`SPECULATING -> WINDING_DOWN`)
    #[arg(long, default_value_t = DEFAULT_SOFT_TIMEOUT_MS)]
    soft_timeout_ms: u64,

    /// Default per-conversation hard speculation timeout in milliseconds (`WINDING_DOWN -> TIMED_OUT`)
    #[arg(long, default_value_t = DEFAULT_HARD_TIMEOUT_MS)]
    hard_timeout_ms: u64,

    /// Static browser UI directory (falls back to embedded HTML/ESM assets when absent)
    #[arg(long, default_value = "web/browser-demo")]
    web_dir: PathBuf,

    /// Bind address for the zero-build static HTML/ESM browser console & full-duplex audio endpoint
    #[arg(long, default_value = "127.0.0.1:17880")]
    http_bind: SocketAddr,

    /// Loopback bind address for the embedded Streamable HTTP MCP server (§6 security policy)
    #[arg(long, default_value = "127.0.0.1:17887")]
    mcp_bind: SocketAddr,

    /// Optional Bearer token required by the embedded Streamable HTTP MCP server
    #[arg(long)]
    mcp_bearer_token: Option<String>,

    /// LiveKit WebRTC server URL
    #[arg(long, default_value = "ws://127.0.0.1:7880")]
    livekit_url: String,

    /// LiveKit API key for dev participant JWT minting
    #[arg(long, default_value = "devkey")]
    livekit_api_key: String,

    /// LiveKit API secret for dev participant JWT minting
    #[arg(long, default_value = "secret")]
    livekit_api_secret: String,

    /// Spawn an embedded LiveKit SFU room participant worker connecting directly to `--livekit-url`
    #[arg(long, default_value_t = false)]
    enable_livekit_worker: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = ServerArgs::parse();
    let default_speculation = SpeculationTimeoutConfig::default()
        .with_overrides(&SpeculationTimeoutPatch {
            soft_timeout_ms: Some(args.soft_timeout_ms),
            hard_timeout_ms: Some(args.hard_timeout_ms),
            ..Default::default()
        })
        .map_err(anyhow::Error::msg)?;

    let models_cache_dir = resolve_models_cache_dir(args.models_dir.as_deref())?;
    let state_file = models_cache_dir
        .parent()
        .unwrap_or(&models_cache_dir)
        .join("state")
        .join("mcp_session_state.json");

    let engine_voice_fallback = args
        .voice
        .clone()
        .unwrap_or_else(|| "US_Emma".to_string());

    let engine = if !args.skip_model_check {
        let resolved_models = ensure_mvp_models(&models_cache_dir, args.verify_models).await?;
        info!(
            cache_dir = %resolved_models.cache_root.display(),
            asr = %resolved_models.asr_model.display(),
            tts = %resolved_models.tts_model.display(),
            dialogue = %resolved_models.dialogue_model.display(),
            vad = %resolved_models.vad_model.display(),
            voice_ref = ?args.voice_ref_wav,
            "All MVP voice models verified"
        );
        #[cfg(target_os = "macos")]
        {
            SharedVoiceEngine::load_neural(
                &resolved_models,
                engine_voice_fallback,
                args.voice_ref_wav.clone(),
                default_speculation.clone(),
            )?
        }
        #[cfg(not(target_os = "macos"))]
        {
            SharedVoiceEngine::load_synthetic(
                Some(&resolved_models.vad_model),
                default_speculation.clone(),
            )?
        }
    } else {
        info!(
            cache_dir = %models_cache_dir.display(),
            "Skipped model check (--skip-model-check); starting in synthetic stub mode"
        );
        let manifest = load_embedded_manifest()?;
        let vad_path = manifest
            .models
            .iter()
            .find(|m| m.id == "silero-vad-v5")
            .map(|e| e.cached_file_path(&models_cache_dir));
        SharedVoiceEngine::load_synthetic(vad_path.as_deref(), default_speculation.clone())?
    };

    let runtime_cfg = RuntimeConfig::default();
    let mcp_cfg = McpServerConfig {
        bind_addr: args.mcp_bind,
        bearer_token: args.mcp_bearer_token,
        ..McpServerConfig::default()
    };
    let transport_cfg = LiveKitTransportConfig {
        url: args.livekit_url,
        api_key: args.livekit_api_key,
        api_secret: args.livekit_api_secret,
        ..LiveKitTransportConfig::default()
    };

    let mcp_store = McpSessionStore::new_persistent(mcp_cfg.max_event_backlog, &state_file);
    if args.voice.is_some() || args.voice_ref_wav.is_some() {
        let _ = mcp_store.configure_voice(
            None,
            qv_core::VoiceConfigPatch {
                voice_id: args.voice.as_ref().map(|v| Some(v.clone())),
                voice_ref_wav: args
                    .voice_ref_wav
                    .as_ref()
                    .map(|p| Some(p.display().to_string())),
                ..Default::default()
            },
        );
    }

    if args.enable_livekit_worker {
        let lk_handle = spawn_livekit_room_worker(transport_cfg.clone());
        let lk_engine = Arc::clone(&engine);
        let lk_store = Arc::clone(&mcp_store);
        tokio::spawn(async move {
            run_livekit_voice_session(lk_handle, lk_engine, lk_store, "session_livekit".into())
                .await;
        });
    }

    let mcp_router = build_mcp_router(Arc::clone(&mcp_store), mcp_cfg.clone());
    let mcp_listener = TcpListener::bind(mcp_cfg.bind_addr)
        .with_context_future("MCP HTTP", mcp_cfg.bind_addr)
        .await?;

    let web_state = Arc::new(WebUiState {
        web_dir: args.web_dir,
        http_bind_ip: args.http_bind.ip(),
        transport_cfg: transport_cfg.clone(),
        mcp_bind: mcp_cfg.bind_addr,
        engine,
        mcp_store,
    });
    let web_router = build_web_router(web_state);
    let http_listener = TcpListener::bind(args.http_bind)
        .with_context_future("browser HTTP", args.http_bind)
        .await?;
    // When bound to IPv4 loopback (127.0.0.1:<port>), also bind IPv6 loopback ([::1]:<port>)
    // so `http://localhost:<port>` on macOS/Windows resolves directly to QuixiVoice too.
    let ipv6_http_listener = if args.http_bind.ip() == std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST) {
        let v6_addr = SocketAddr::new(
            std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
            args.http_bind.port(),
        );
        TcpListener::bind(v6_addr).await.ok()
    } else {
        None
    };

    info!(
        backend = ?runtime_cfg.backend,
        web_ui = %format!("http://{}", args.http_bind),
        webrtc_offer_api = %format!("http://{}/api/webrtc/offer", args.http_bind),
        mcp_endpoint = %format!("http://{}/mcp", mcp_cfg.bind_addr),
        soft_timeout_ms = default_speculation.soft_timeout_ms,
        hard_timeout_ms = default_speculation.hard_timeout_ms,
        livekit_url = %transport_cfg.url,
        room = %transport_cfg.room_name,
        "QuixiVoice running (press Ctrl-C to stop)"
    );

    let (shutdown_tx, _) = tokio::sync::broadcast::channel::<()>(1);
    let mut mcp_shutdown_rx = shutdown_tx.subscribe();
    let mut web_shutdown_rx = shutdown_tx.subscribe();
    let web_router_v6 = web_router.clone();
    let mut web_v6_shutdown_rx = shutdown_tx.subscribe();

    let mcp_task = tokio::spawn(async move {
        axum::serve(mcp_listener, mcp_router)
            .with_graceful_shutdown(async move {
                let _ = mcp_shutdown_rx.recv().await;
            })
            .await
            .context("Embedded MCP server exited with error")
    });

    let web_task = tokio::spawn(async move {
        axum::serve(http_listener, web_router)
            .with_graceful_shutdown(async move {
                let _ = web_shutdown_rx.recv().await;
            })
            .await
            .context("Browser HTTP server exited with error")
    });

    let web_v6_task = ipv6_http_listener.map(|listener_v6| {
        tokio::spawn(async move {
            let _ = axum::serve(listener_v6, web_router_v6)
                .with_graceful_shutdown(async move {
                    let _ = web_v6_shutdown_rx.recv().await;
                })
                .await;
        })
    });

    let _ = tokio::signal::ctrl_c().await;
    info!("Shutting down QuixiVoice");
    let _ = shutdown_tx.send(());

    let _ = mcp_task.await?;
    let _ = web_task.await?;
    if let Some(t) = web_v6_task {
        let _ = t.await;
    }
    Ok(())
}

trait BindContextExt {
    async fn with_context_future(self, label: &str, addr: SocketAddr) -> Result<TcpListener>;
}

impl<F> BindContextExt for F
where
    F: std::future::Future<Output = std::io::Result<TcpListener>>,
{
    async fn with_context_future(self, label: &str, addr: SocketAddr) -> Result<TcpListener> {
        self.await
            .with_context(|| format!("failed to bind {label} listener on {addr}"))
    }
}
