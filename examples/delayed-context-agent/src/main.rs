use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::Parser;
use reqwest::Client;
use serde_json::{Value, json};

const RANDOMIZED_DEMO_FACTS: &[(&str, &str)] = &[
    (
        "order_lookup",
        "Order #4821 is out for delivery with courier Maya and arrives tomorrow by 2 PM.",
    ),
    (
        "order_lookup",
        "Your package cleared the local hub 12 minutes ago and will be delivered tonight before 7 PM.",
    ),
    (
        "flight_ops",
        "Flight 42 was just moved to Gate B14 and begins priority boarding in 15 minutes.",
    ),
    (
        "inventory_db",
        "Two units just came back in stock at the downtown warehouse and are reserved under your name.",
    ),
];

#[derive(Parser, Debug)]
#[command(
    name = "delayed-context-agent",
    about = "External Streamable HTTP MCP test agent that injects delayed verified facts into QuixiVoice mid-utterance"
)]
struct Args {
    /// QuixiVoice Streamable HTTP MCP endpoint
    #[arg(long, default_value = "http://127.0.0.1:17887/mcp")]
    mcp_url: String,

    /// Optional Bearer token when QuixiVoice MCP auth is enabled
    #[arg(long)]
    bearer_token: Option<String>,

    /// Target session ID (defaults to first active session returned by `sessions.list`)
    #[arg(long)]
    session_id: Option<String>,

    /// Simulated external tool lookup delay before calling `context.inject`
    #[arg(long, default_value_t = 650)]
    delay_ms: u64,

    /// Explicit fact text to inject (if omitted, selects a randomized live lookup outcome per Design Doc §8)
    #[arg(long)]
    fact: Option<String>,

    /// Optional authoritative spoken response text produced by the MCP client (Hermes) to bridge into directly
    #[arg(long)]
    response_text: Option<String>,

    /// Optional per-conversation soft speculation timeout (ms) to configure via `speculation.configure`
    #[arg(long)]
    soft_timeout_ms: Option<u64>,

    /// Optional per-conversation hard speculation timeout (ms) to configure via `speculation.configure`
    #[arg(long)]
    hard_timeout_ms: Option<u64>,

    /// Source label attached to the injected fact
    #[arg(long, default_value = "delayed_context_agent")]
    source: String,

    /// Inject immediately into the current active turn and exit instead of watching continuously
    #[arg(long, default_value_t = false)]
    once: bool,
}

async fn rpc_call(
    client: &Client,
    url: &str,
    bearer: Option<&str>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    let mut req = client.post(url).json(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    }));
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to POST {method} to {url}"))?;
    let status = resp.status();
    let val: Value = resp.json().await.context("invalid JSON-RPC response")?;
    if !status.is_success() {
        bail!("HTTP {status}: {val}");
    }
    if let Some(err) = val.get("error") {
        bail!("MCP RPC error on `{method}`: {err}");
    }
    Ok(val["result"].clone())
}

fn pick_fact(args: &Args) -> (String, String) {
    if let Some(f) = &args.fact {
        return (args.source.clone(), f.clone());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as usize)
        .unwrap_or(0);
    let (src, text) = RANDOMIZED_DEMO_FACTS[nanos % RANDOMIZED_DEMO_FACTS.len()];
    (src.to_string(), text.to_string())
}

async fn resolve_target_session(
    client: &Client,
    args: &Args,
    rpc_id: &mut u64,
) -> Result<Option<(String, String, u64)>> {
    *rpc_id += 1;
    let list_res = rpc_call(
        client,
        &args.mcp_url,
        args.bearer_token.as_deref(),
        *rpc_id,
        "tools/call",
        json!({ "name": "sessions.list", "arguments": {} }),
    )
    .await?;

    let sessions = list_res["structuredContent"]["sessions"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let chosen = if let Some(target) = &args.session_id {
        sessions
            .into_iter()
            .find(|s| s["session_id"].as_str() == Some(target.as_str()))
    } else {
        sessions.into_iter().next()
    };

    Ok(chosen.map(|s| {
        (
            s["session_id"].as_str().unwrap_or("session_001").to_string(),
            s["active_turn_id"].as_str().unwrap_or("turn_001").to_string(),
            s["applied_revision_id"].as_u64().unwrap_or(0),
        )
    }))
}

async fn inject_for_turn(
    client: &Client,
    args: &Args,
    rpc_id: &mut u64,
    session_id: &str,
    turn_id: &str,
    next_rev_id: u64,
) -> Result<()> {
    let (source, text) = pick_fact(args);
    println!(
        "[agent] Injecting rev #{next_rev_id} into {session_id}/{turn_id}: [{source}] \"{text}\""
    );
    *rpc_id += 1;
    let res = rpc_call(
        client,
        &args.mcp_url,
        args.bearer_token.as_deref(),
        *rpc_id,
        "tools/call",
        json!({
            "name": "context.inject",
            "arguments": {
                "session_id": session_id,
                "turn_id": turn_id,
                "revision_id": next_rev_id,
                "facts": [{ "source": source, "text": text }],
                "response_text": args.response_text,
                "guidance": "Incorporate this verified update seamlessly without repeating words already spoken."
            }
        }),
    )
    .await?;

    println!("[agent] MCP response: {}", res["structuredContent"]);
    Ok(())
}

async fn maybe_configure_timeouts(
    client: &Client,
    args: &Args,
    rpc_id: &mut u64,
    session_id: &str,
) -> Result<()> {
    if args.soft_timeout_ms.is_none() && args.hard_timeout_ms.is_none() {
        return Ok(());
    }
    *rpc_id += 1;
    let res = rpc_call(
        client,
        &args.mcp_url,
        args.bearer_token.as_deref(),
        *rpc_id,
        "tools/call",
        json!({
            "name": "speculation.configure",
            "arguments": {
                "session_id": session_id,
                "soft_timeout_ms": args.soft_timeout_ms,
                "hard_timeout_ms": args.hard_timeout_ms
            }
        }),
    )
    .await?;
    println!(
        "[agent] Configured speculation timeouts for `{session_id}`: {}",
        res["structuredContent"]
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let client = Client::builder()
        .timeout(Duration::from_secs(10))
        .build()?;
    let mut rpc_id = 1u64;

    let init = rpc_call(
        &client,
        &args.mcp_url,
        args.bearer_token.as_deref(),
        rpc_id,
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "delayed-context-agent", "version": "0.1.0" }
        }),
    )
    .await?;
    println!(
        "[agent] Connected to {} (protocol {})",
        init["serverInfo"]["name"].as_str().unwrap_or("quixivoice-mcp"),
        init["protocolVersion"].as_str().unwrap_or("unknown")
    );

    if args.once {
        let Some((sid, tid, rev)) = resolve_target_session(&client, &args, &mut rpc_id).await?
        else {
            bail!("No active QuixiVoice sessions found at {}", args.mcp_url);
        };
        maybe_configure_timeouts(&client, &args, &mut rpc_id, &sid).await?;
        tokio::time::sleep(Duration::from_millis(args.delay_ms)).await;
        inject_for_turn(&client, &args, &mut rpc_id, &sid, &tid, rev + 1).await?;
        return Ok(());
    }

    println!(
        "[agent] Watching for `speech.final` events (lookup delay = {} ms)... Press Ctrl-C to stop.",
        args.delay_ms
    );
    let mut cursor = 0u64;
    let mut last_injected_turn = String::new();
    let mut configured_session = false;

    loop {
        if let Some((sid, _tid, _rev)) = resolve_target_session(&client, &args, &mut rpc_id).await?
        {
            if !configured_session {
                maybe_configure_timeouts(&client, &args, &mut rpc_id, &sid).await?;
                configured_session = true;
            }
            rpc_id += 1;
            let uri = format!("quixivoice://sessions/{sid}/events?after_cursor={cursor}");
            let read_res = rpc_call(
                &client,
                &args.mcp_url,
                args.bearer_token.as_deref(),
                rpc_id,
                "resources/read",
                json!({ "uri": uri }),
            )
            .await?;

            if let Some(txt) = read_res["contents"][0]["text"].as_str() {
                let parsed: Value = serde_json::from_str(txt)?;
                cursor = parsed["next_cursor"].as_u64().unwrap_or(cursor);
                if let Some(events) = parsed["events"].as_array() {
                    for ev in events {
                        if ev["event_type"].as_str() == Some("speech.final") {
                            let spoken = ev["payload"]["text"].as_str().unwrap_or("");
                            println!("[agent] Observed user utterance: \"{spoken}\"");
                            tokio::time::sleep(Duration::from_millis(args.delay_ms)).await;

                            if let Some((cur_sid, cur_tid, cur_rev)) =
                                resolve_target_session(&client, &args, &mut rpc_id).await?
                                && cur_tid != last_injected_turn
                            {
                                inject_for_turn(
                                    &client,
                                    &args,
                                    &mut rpc_id,
                                    &cur_sid,
                                    &cur_tid,
                                    cur_rev + 1,
                                )
                                .await?;
                                last_injected_turn = cur_tid;
                            }
                        }
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(80)).await;
    }
}
