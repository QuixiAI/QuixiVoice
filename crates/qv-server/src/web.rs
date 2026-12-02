use std::collections::HashMap;
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::ws::WebSocketUpgrade;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use qv_core::{ContextInjection, InjectedFact};
use qv_mcp::McpSessionStore;
use qv_transport::{LiveKitTransportConfig, WebRtcOfferRequest, accept_webrtc_offer};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::session::{SharedVoiceEngine, run_webrtc_voice_session, run_ws_voice_session};

const EMBEDDED_INDEX_HTML: &str = include_str!("../../../web/browser-demo/index.html");
const EMBEDDED_APP_JS: &str = include_str!("../../../web/browser-demo/app.js");
const EMBEDDED_STYLES_CSS: &str = include_str!("../../../web/browser-demo/styles.css");

pub struct WebUiState {
    pub web_dir: PathBuf,
    pub http_bind_ip: IpAddr,
    pub transport_cfg: LiveKitTransportConfig,
    pub mcp_bind: SocketAddr,
    pub engine: Arc<SharedVoiceEngine>,
    pub mcp_store: Arc<McpSessionStore>,
}

#[derive(Serialize)]
struct ClientConfigResponse {
    livekit_url: String,
    room_name: String,
    mcp_endpoint: String,
    engine_mode: String,
    soft_timeout_ms: u64,
    hard_timeout_ms: u64,
}

#[derive(Deserialize, Default)]
struct DevTokenRequest {
    identity: Option<String>,
    room_name: Option<String>,
}

#[derive(Serialize)]
struct DevTokenResponse {
    identity: String,
    room_name: String,
    token: String,
}

#[derive(Deserialize)]
struct SimulateInjectRequest {
    session_id: Option<String>,
    delay_ms: Option<u64>,
    fact: Option<String>,
    response_text: Option<String>,
}

pub fn build_web_router(state: Arc<WebUiState>) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/index.html", get(serve_index))
        .route("/app.js", get(serve_app_js))
        .route("/styles.css", get(serve_styles_css))
        .route("/sw.js", get(serve_kill_service_worker))
        .route("/service-worker.js", get(serve_kill_service_worker))
        .route("/props", get(serve_evict_stale_origin_pwa))
        .route("/clear-cache", get(serve_evict_stale_origin_pwa))
        .route("/api/client-config", get(serve_client_config))
        .route("/api/dev-token", post(serve_dev_token))
        .route("/api/webrtc/offer", post(serve_webrtc_offer))
        .route("/api/simulate-mcp-inject", post(serve_simulate_mcp_inject))
        .route("/ws/audio", get(upgrade_ws_audio))
        .route("/healthz", get(serve_healthz))
        .with_state(state)
}

fn load_or_embedded(dir: &std::path::Path, file_name: &str, embedded: &'static str) -> String {
    let candidate = dir.join(file_name);
    fs::read_to_string(candidate).unwrap_or_else(|_| embedded.to_string())
}

async fn serve_index(State(state): State<Arc<WebUiState>>) -> Response {
    let body = load_or_embedded(&state.web_dir, "index.html", EMBEDDED_INDEX_HTML);
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store, no-cache, must-revalidate"),
        ],
        body,
    )
        .into_response()
}

async fn serve_app_js(State(state): State<Arc<WebUiState>>) -> Response {
    let body = load_or_embedded(&state.web_dir, "app.js", EMBEDDED_APP_JS);
    (
        [
            (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store, no-cache, must-revalidate"),
        ],
        body,
    )
        .into_response()
}

async fn serve_styles_css(State(state): State<Arc<WebUiState>>) -> Response {
    let body = load_or_embedded(&state.web_dir, "styles.css", EMBEDDED_STYLES_CSS);
    (
        [
            (header::CONTENT_TYPE, "text/css; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store, no-cache, must-revalidate"),
        ],
        body,
    )
        .into_response()
}

/// Evicts any stale third-party PWA Service Worker (e.g. `llama-server` previously hosted on `localhost:8080`).
async fn serve_kill_service_worker() -> Response {
    const KILL_SW: &str = r#"self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    if (typeof caches !== "undefined") {
      const keys = await caches.keys();
      await Promise.all(keys.map((k) => caches.delete(k)));
    }
    await self.registration.unregister();
    const clients = await self.clients.matchAll({ type: "window" });
    for (const client of clients) {
      client.navigate(client.url);
    }
  })());
});
"#;
    (
        [
            (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store, no-cache, must-revalidate"),
        ],
        KILL_SW,
    )
        .into_response()
}

/// Sends `Clear-Site-Data: "cache", "storage"` on localhost to evict any cached offline PWA
/// (such as an old `llama-server` Service Worker stored in the browser for `localhost:8080`).
async fn serve_evict_stale_origin_pwa() -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
            (
                header::HeaderName::from_static("clear-site-data"),
                "\"cache\", \"storage\"",
            ),
        ],
        "{\"evicted_stale_pwa\":true}",
    )
        .into_response()
}

async fn serve_client_config(State(state): State<Arc<WebUiState>>) -> impl IntoResponse {
    let spec = state.engine.default_speculation();
    Json(ClientConfigResponse {
        livekit_url: state.transport_cfg.url.clone(),
        room_name: state.transport_cfg.room_name.clone(),
        mcp_endpoint: format!("http://{}/mcp", state.mcp_bind),
        engine_mode: state.engine.mode_label().to_string(),
        soft_timeout_ms: spec.soft_timeout_ms,
        hard_timeout_ms: spec.hard_timeout_ms,
    })
}

async fn serve_dev_token(
    State(state): State<Arc<WebUiState>>,
    Json(req): Json<DevTokenRequest>,
) -> impl IntoResponse {
    let identity = req.identity.unwrap_or_else(|| {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_millis())
            .unwrap_or(1);
        format!("browser-user-{suffix:03}")
    });
    let mut cfg = state.transport_cfg.clone();
    if let Some(room) = req.room_name.filter(|r| !r.trim().is_empty()) {
        cfg.room_name = room;
    }
    let token = cfg.mint_participant_token(&identity);
    Json(DevTokenResponse {
        identity,
        room_name: cfg.room_name,
        token,
    })
}

async fn serve_webrtc_offer(
    State(state): State<Arc<WebUiState>>,
    Json(req): Json<WebRtcOfferRequest>,
) -> Response {
    match accept_webrtc_offer(req, state.http_bind_ip).await {
        Ok((answer, peer_handle)) => {
            let engine = Arc::clone(&state.engine);
            let store = Arc::clone(&state.mcp_store);
            tokio::spawn(async move {
                run_webrtc_voice_session(peer_handle, engine, store).await;
            });
            (StatusCode::OK, Json(answer)).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn serve_simulate_mcp_inject(
    State(state): State<Arc<WebUiState>>,
    Json(req): Json<SimulateInjectRequest>,
) -> impl IntoResponse {
    let sid = req.session_id.unwrap_or_else(|| "session_001".to_string());
    let delay_ms = req.delay_ms.unwrap_or(650);
    let fact_text = req.fact.unwrap_or_else(|| {
        "Order #4821 cleared the local hub and arrives tomorrow by 2 PM.".to_string()
    });
    let response_text = req.response_text;
    let store = Arc::clone(&state.mcp_store);

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        if let Some(detail) = store.get_session(&sid) {
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let _ = store.inject_context(
                ContextInjection {
                    session_id: sid,
                    turn_id: detail.active_turn_id,
                    revision_id: detail.speech_plan.applied_revision_id + 1,
                    facts: vec![InjectedFact {
                        text: fact_text,
                        source: "order_lookup".to_string(),
                    }],
                    response_text,
                    guidance: Some(
                        "Continue naturally right after the already spoken words.".to_string(),
                    ),
                    expires_at_ms: None,
                    silent: false,
                    deliver_if_stale: false,
                },
                now_ms,
            );
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({ "status": "scheduled", "delay_ms": delay_ms })),
    )
}

async fn upgrade_ws_audio(
    ws: WebSocketUpgrade,
    Query(params): Query<HashMap<String, String>>,
    State(state): State<Arc<WebUiState>>,
) -> Response {
    let session_id = params
        .get("session_id")
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "session_001".to_string());
    let engine = Arc::clone(&state.engine);
    let store = Arc::clone(&state.mcp_store);
    ws.on_upgrade(move |socket| run_ws_voice_session(socket, engine, store, session_id))
}

async fn serve_healthz(State(state): State<Arc<WebUiState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "engine_mode": state.engine.mode_label(),
            "active_sessions": state.mcp_store.list_sessions().len()
        })),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_assets_are_non_empty() {
        assert!(EMBEDDED_INDEX_HTML.contains("importmap"));
        assert!(EMBEDDED_APP_JS.contains("livekit-client"));
        assert!(!EMBEDDED_STYLES_CSS.is_empty());
    }
}
