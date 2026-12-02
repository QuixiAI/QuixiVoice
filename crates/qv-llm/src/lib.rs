pub mod tokenizer;

#[cfg(target_os = "macos")]
pub mod engine;

use qv_core::{
    DialoguePlanner, InitialTurnPlan, InjectedFact, RoutingMode, ScenarioConfig, TurnRouteMode,
};

#[cfg(target_os = "macos")]
use std::path::Path;
#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use anyhow::Result;
#[cfg(target_os = "macos")]
use qv_kernels::backends::metal::MetalBackend;
#[cfg(target_os = "macos")]
use tracing::info;

#[cfg(target_os = "macos")]
pub use engine::{Gemma4HParams, Gemma4Model, Gemma4Session, GenerationStats, SamplingConfig};
pub use tokenizer::{
    Gemma4Tokenizer, IncrementalClauseSplitter, StreamingDetokenizer, sanitize_for_speech,
    split_into_spoken_clauses,
};

pub const DEFAULT_GEMMA_REPO: &str = "google/gemma-4-E2B-it-qat-q4_0-gguf";
pub const DEFAULT_GEMMA_FILENAME: &str = "gemma-4-E2B_q4_0-it.gguf";

/// Builds the scenario-aware Gemma 4 E2B system prompt for instant `[DIRECT]` vs `[HOLD]` turn routing.
pub fn build_voice_system_prompt(scenario: &ScenarioConfig) -> String {
    let name = if scenario.agent_name.trim().is_empty() {
        "QuixiVoice"
    } else {
        scenario.agent_name.trim()
    };

    let mut ctx = String::new();
    ctx.push_str(&format!(
        "You are {name}, a fast, natural spoken voice assistant connected to an external MCP agent.\n"
    ));
    if let Some(purpose) = scenario.purpose.as_deref().filter(|s| !s.trim().is_empty()) {
        ctx.push_str(&format!("Purpose: {}\n", purpose.trim()));
    }
    if !scenario.capabilities.is_empty() {
        ctx.push_str(&format!(
            "Capabilities (via your MCP agent): {}\n",
            scenario.capabilities.join("; ")
        ));
    }
    if !scenario.limitations.is_empty() {
        ctx.push_str(&format!(
            "Limitations: {}\n",
            scenario.limitations.join("; ")
        ));
    }
    if let Some(tone) = scenario.tone.as_deref().filter(|s| !s.trim().is_empty()) {
        ctx.push_str(&format!("Speaking tone: {}\n", tone.trim()));
    }
    if !scenario.pinned_facts.is_empty() {
        ctx.push_str("Known Pinned Session Facts:\n");
        for f in &scenario.pinned_facts {
            ctx.push_str(&format!("- {}: {}\n", f.key, f.value));
        }
    }

    match scenario.routing_mode {
        RoutingMode::AlwaysHold => {
            ctx.push_str(
                "ROUTING RULES (STRICTLY AGENT-CONTROLLED MODE — YOU ARE ONLY A VOICE RELAY, NEVER ANSWER OR JOKE YOURSELF):\n\
                 Every single user message is answered by your external MCP agent in ~1.5 seconds. Choose ONLY ONE of:\n\
                 1) [PASSTHROUGH] Output ONLY [PASSTHROUGH] (with ZERO words after it) for ALL normal conversation, replies, \
                    confirmations (e.g. \"Okay\", \"Do whatever you like\", \"Yes\", \"Thanks\"), comments, feedback, stories, or quick questions \
                    so the MCP agent speaks directly without you saying filler first.\n\
                 2) [HOLD] Output [HOLD] followed by ONLY a 3 to 7 word neutral lookup acknowledgment (e.g. \"[HOLD] One sec, let me check that.\" \
                    or \"[HOLD] Checking on that now.\") ONLY when the user asks to search the web, check live weather/system info, or run a tool. \
                 CRITICAL: NEVER answer questions yourself, NEVER tell jokes or stories, and NEVER output more than 7 words.",
            );
        }
        RoutingMode::LocalOnly => {
            ctx.push_str(
                "ROUTING RULE: Start EVERY initial reply with [DIRECT] followed by a natural, concise 1 to 2 sentence spoken answer \
                 with no markdown or bullet lists, using ONLY your identity, capabilities, and Known Pinned Session Facts above. \
                 If asked for live external data not listed above, say briefly in one sentence that you don't have live lookup access right now.",
            );
        }
        RoutingMode::Auto => {
            ctx.push_str(
                "ROUTING RULES — Begin EVERY initial reply with EXACTLY ONE of these tags:\n\
                 1) [DIRECT] Use [DIRECT] ONLY for simple standalone greetings/thanks, making up a short generic story or riddle yourself, \
                    conversational follow-ups resolved by [Recent Conversation] (like checking an answer to a riddle you just asked), \
                    or questions explicitly answered word-for-word by your name, purpose, capabilities, limitations, or Known Pinned Session Facts above. \
                    CRITICAL FORBIDDEN BEHAVIOR: NEVER use [DIRECT] when the user asks about an order, delivery, flight, weather, status, or external lookup, \
                    and NEVER use [DIRECT] to say \"I don't know\", \"I don't have specific information\", or \"please provide your order number\"! \
                    Your external MCP agent has full world knowledge, account/order context, web search, and workspace tools — use [HOLD] instead!\n\
                 2) [PASSTHROUGH] Use [PASSTHROUGH] (with NO words after it) whenever the listener directly addresses your external \
                    MCP agent (for example saying \"Antigravity, ...\") or gives feedback/instructions about fixing or changing how the voice agent works.\n\
                 3) [HOLD] Use [HOLD] for ALL orders, deliveries, flights, account/system status, real-world, cultural, factual, technical, or external questions — \
                    including songs, artists, movies, books, people, science, history, live weather, news, code/files, calculations, or ANY topic not listed in Known Pinned Session Facts. \
                    After [HOLD], ALWAYS output ONLY ONE short 5 to 10 word casual hold sentence \
                    (for example: \"[HOLD] Just a sec, let me look that up.\" or \"[HOLD] One moment, let me check on that.\") \
                    and stop immediately so the line stays silent while the MCP agent answers. \
                    CRITICAL: Never guess, invent, or fabricate facts, and NEVER claim your MCP agent doesn't know something.",
            );
        }
    }
    ctx
}

pub fn default_voice_system_prompt() -> String {
    build_voice_system_prompt(&ScenarioConfig::default())
}

/// Formats a Gemma 4 canonical chat prompt (`enable_thinking = false`) for initial speech planning.
pub fn format_gemma4_initial_prompt(user_utterance: &str) -> String {
    format_gemma4_initial_prompt_with_system(&default_voice_system_prompt(), user_utterance)
}

pub fn format_gemma4_initial_prompt_with_system(
    system_prompt: &str,
    user_utterance: &str,
) -> String {
    format!(
        "<bos><|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n",
        user_utterance.trim()
    )
}

/// Formats a Gemma 4 prompt to sustain conversational improvisation (`SPECULATING`, `0 .. soft_timeout_ms`)
/// when queued speech runs low and the external MCP client has not finished computing the real dialogue yet.
/// Preserves the `<bos><|turn>system...<turn|>\n<|turn>user\n{utterance}` KV-cache prefix.
pub fn format_gemma4_speculative_extension_prompt(
    user_utterance: &str,
    spoken_so_far: &str,
    round: u32,
) -> String {
    format_gemma4_speculative_extension_prompt_with_system(
        &default_voice_system_prompt(),
        user_utterance,
        spoken_so_far,
        round,
    )
}

pub fn format_gemma4_speculative_extension_prompt_with_system(
    system_prompt: &str,
    user_utterance: &str,
    spoken_so_far: &str,
    round: u32,
) -> String {
    let mut user_block = String::new();
    user_block.push_str(user_utterance.trim());
    user_block.push_str(&format!(
        "\n\n[SPECULATIVE_TIME_FILL_ROUND_{round}]\n\
         - External MCP agent status: still working on the real answer.\n\
         Instruction: You have ALREADY spoken the words in the model turn below aloud. \
         Continue filling conversational time naturally right after those words with 1 to 2 short, thoughtful, non-repetitive spoken clauses relevant to the user's question while we wait. \
         Do NOT invent any facts or answers, and do NOT repeat phrases you already used."
    ));
    let prefix_trimmed = spoken_so_far.trim();
    let model_prefix = if prefix_trimmed.is_empty() {
        String::new()
    } else {
        format!("{prefix_trimmed} ")
    };
    format!(
        "<bos><|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{user_block}<turn|>\n<|turn>model\n{model_prefix}"
    )
}

/// Formats a Gemma 4 prompt for the `WINDING_DOWN` transition (`soft_timeout_ms .. hard_timeout_ms`),
/// cleanly wrapping up speculative improvisation with one brief holding clause before the final deadline window.
pub fn format_gemma4_wind_down_prompt(user_utterance: &str, spoken_so_far: &str) -> String {
    format_gemma4_wind_down_prompt_with_system(
        &default_voice_system_prompt(),
        user_utterance,
        spoken_so_far,
    )
}

pub fn format_gemma4_wind_down_prompt_with_system(
    system_prompt: &str,
    user_utterance: &str,
    spoken_so_far: &str,
) -> String {
    let mut user_block = String::new();
    user_block.push_str(user_utterance.trim());
    user_block.push_str(
        "\n\n[SPECULATION_WIND_DOWN]\n\
         - Soft timeout reached; stop improvising and wrap up your current thought in ONE brief spoken clause \
           letting the user know you are giving the lookup one last moment.\n\
         Instruction: Continue seamlessly right after the words already spoken below without repeating them.",
    );
    let prefix_trimmed = spoken_so_far.trim();
    let model_prefix = if prefix_trimmed.is_empty() {
        String::new()
    } else {
        format!("{prefix_trimmed} ")
    };
    format!(
        "<bos><|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{user_block}<turn|>\n<|turn>model\n{model_prefix}"
    )
}

/// Formats a Gemma 4 canonical chat prompt for mid-utterance revised continuation (`HYDRATED`).
///
/// Deliberately preserves the exact `<bos><|turn>system\n...<turn|>\n<|turn>user\n{utterance}`
/// token prefix from [`format_gemma4_initial_prompt_with_system`] so [`Gemma4Session`] reuses the KV cache
/// across the system + user prefix without recomputation.
pub fn format_gemma4_revision_prompt(
    user_utterance: &str,
    committed_prefix: &str,
    facts: &[InjectedFact],
    guidance: Option<&str>,
) -> String {
    format_gemma4_revision_prompt_with_system(
        &default_voice_system_prompt(),
        user_utterance,
        committed_prefix,
        facts,
        guidance,
    )
}

pub fn format_gemma4_revision_prompt_with_system(
    system_prompt: &str,
    user_utterance: &str,
    committed_prefix: &str,
    facts: &[InjectedFact],
    guidance: Option<&str>,
) -> String {
    let mut user_block = String::new();
    user_block.push_str(user_utterance.trim());
    user_block.push_str("\n\n[LIVE_VERIFIED_UPDATE]\n");
    let mut authoritative_dialogue: Option<&str> = None;
    if facts.is_empty() {
        user_block.push_str("- No verified update arrived yet.\n");
    } else {
        for f in facts {
            if f.source == "mcp_authoritative_dialogue" {
                authoritative_dialogue = Some(f.text.as_str());
                user_block.push_str(&format!("- [AUTHORITATIVE_DIALOGUE] {}\n", f.text));
            } else {
                user_block.push_str(&format!("- [{}] {}\n", f.source, f.text));
            }
        }
    }
    if let Some(g) = guidance {
        user_block.push_str(&format!("Guidance: {g}\n"));
    }
    if authoritative_dialogue.is_some() {
        user_block.push_str(
            "Instruction: You have ALREADY spoken the opening words in the model turn below aloud while filling time. \
             Bridge seamlessly right after those exact words into delivering the AUTHORITATIVE_DIALOGUE naturally in 1 to 3 short spoken clauses. \
             Do NOT emit [DIRECT] or [HOLD] tags, and do NOT restart the sentence or repeat words already spoken.",
        );
    } else {
        user_block.push_str(
            "Instruction: You have ALREADY spoken the opening words in the model turn below aloud to the listener. \
             Continue speaking seamlessly right after those exact words using the verified update in 1 to 2 short spoken clauses. \
             Do NOT emit [DIRECT] or [HOLD] tags, and do NOT repeat the words already spoken.",
        );
    }

    let prefix_trimmed = committed_prefix.trim();
    let model_prefix = if prefix_trimmed.is_empty() {
        String::new()
    } else {
        format!("{prefix_trimmed} ")
    };

    format!(
        "<bos><|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{user_block}<turn|>\n<|turn>model\n{model_prefix}"
    )
}

/// Detects when the small local 2B model attempts an epistemic "I don't have information in my knowledge base"
/// refusal under `[DIRECT]` instead of delegating to the frontier MCP agent via `[HOLD]`.
pub fn is_local_epistemic_refusal(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "i don't have specific",
        "i do not have specific",
        "i don't have information",
        "i do not have information",
        "i don't have details",
        "i don't have access",
        "i don't know",
        "i do not know",
        "knowledge base",
        "in my current knowledge",
        "not familiar with",
        "i'm not familiar",
        "i am not familiar",
        "i'm not sure",
        "i am not sure",
        "no information on",
        "no information about",
        "beyond my knowledge",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Parses and strips a leading `[DIRECT]` or `[HOLD]` tag from raw Gemma output.
pub fn parse_leading_route_tag(raw: &str, routing_mode: RoutingMode) -> (TurnRouteMode, &str) {
    let default_route = match routing_mode {
        RoutingMode::LocalOnly => TurnRouteMode::Direct,
        RoutingMode::Auto | RoutingMode::AlwaysHold => TurnRouteMode::Hold,
    };

    let mut trimmed = raw.trim_start();
    let mut parsed_route = None;
    while trimmed.starts_with('[')
        && let Some(close_idx) = trimmed.find(']')
    {
        if close_idx <= 20 {
            let tag = trimmed[1..close_idx].trim();
            if tag.eq_ignore_ascii_case("DIRECT") {
                parsed_route = Some(TurnRouteMode::Direct);
            } else if tag.eq_ignore_ascii_case("HOLD") {
                parsed_route = Some(TurnRouteMode::Hold);
            } else if tag.eq_ignore_ascii_case("PASSTHROUGH")
                || tag.eq_ignore_ascii_case("SILENT")
                || tag.eq_ignore_ascii_case("SILENT_HOLD")
            {
                parsed_route = Some(TurnRouteMode::SilentHold);
            }
            trimmed = trimmed[close_idx + 1..].trim_start();
        } else {
            break;
        }
    }

    let final_route = match routing_mode {
        RoutingMode::AlwaysHold => match parsed_route {
            Some(TurnRouteMode::SilentHold) => TurnRouteMode::SilentHold,
            _ => TurnRouteMode::Hold,
        },
        RoutingMode::LocalOnly => TurnRouteMode::Direct,
        RoutingMode::Auto => parsed_route.unwrap_or(default_route),
    };
    (final_route, trimmed)
}

/// Builds a human-readable continuation prompt summary (used by diagnostics & stub tests).
pub fn build_continuation_prompt(
    user_utterance: &str,
    committed_prefix: &str,
    facts: &[InjectedFact],
    guidance: Option<&str>,
) -> String {
    format_gemma4_revision_prompt(user_utterance, committed_prefix, facts, guidance)
}

/// Real Metal-accelerated Gemma 4 E2B QAT Q4_0 conversational planner with KV prefix reuse.
#[cfg(target_os = "macos")]
pub struct GemmaDialoguePlanner {
    session: Gemma4Session,
    scenario: ScenarioConfig,
    system_prompt: String,
    initial_sampling: SamplingConfig,
    revision_sampling: SamplingConfig,
    last_initial_stats: Option<GenerationStats>,
    last_revision_stats: Option<GenerationStats>,
}

#[cfg(target_os = "macos")]
impl GemmaDialoguePlanner {
    pub fn from_gguf_path(gguf_path: impl AsRef<Path>) -> Result<Self> {
        let backend = MetalBackend::new()?;
        let model = Gemma4Model::load(backend, gguf_path)?;
        Self::from_model(model)
    }

    pub fn from_model(model: Arc<Gemma4Model>) -> Result<Self> {
        Self::from_model_with_scenario(model, ScenarioConfig::default())
    }

    pub fn from_model_with_scenario(
        model: Arc<Gemma4Model>,
        scenario: ScenarioConfig,
    ) -> Result<Self> {
        let session = Gemma4Session::new(model, 2048, 256)?;
        let system_prompt = build_voice_system_prompt(&scenario);
        let mut planner = Self {
            session,
            scenario,
            system_prompt,
            initial_sampling: SamplingConfig {
                max_new_tokens: 56,
                temperature: 0.0,
                repeat_penalty: 1.08,
                repeat_last_n: 48,
            },
            revision_sampling: SamplingConfig {
                max_new_tokens: 64,
                temperature: 0.0,
                repeat_penalty: 1.08,
                repeat_last_n: 48,
            },
            last_initial_stats: None,
            last_revision_stats: None,
        };
        planner.warm_system_prefix()?;
        Ok(planner)
    }

    pub fn scenario(&self) -> &ScenarioConfig {
        &self.scenario
    }

    /// Pre-compiles Metal PSOs for both batch prefill and single-token decode while pre-populating
    /// the shared `<bos><|turn>system...<turn|>\n<|turn>user\n` prefix in the KV cache so even Turn 1
    /// achieves ~15–25 ms TTFT.
    pub fn warm_system_prefix(&mut self) -> Result<()> {
        let sys_prefix = format!(
            "<bos><|turn>system\n{}<turn|>\n<|turn>user\n",
            self.system_prompt
        );
        let tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&sys_prefix, false, true)?;
        let _ = self.session.generate(
            &tokens,
            &SamplingConfig {
                max_new_tokens: 2,
                temperature: 0.0,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
            },
        )?;
        Ok(())
    }

    pub fn model(&self) -> &Arc<Gemma4Model> {
        self.session.model()
    }

    pub fn last_initial_stats(&self) -> Option<&GenerationStats> {
        self.last_initial_stats.as_ref()
    }

    pub fn last_revision_stats(&self) -> Option<&GenerationStats> {
        self.last_revision_stats.as_ref()
    }

    pub fn reset_turn_cache(&mut self) {
        self.session.clear_kv_cache();
    }
}

#[cfg(target_os = "macos")]
impl DialoguePlanner for GemmaDialoguePlanner {
    fn set_scenario(&mut self, scenario: ScenarioConfig) -> std::result::Result<(), String> {
        let next_prompt = build_voice_system_prompt(&scenario);
        let changed = next_prompt != self.system_prompt;
        self.scenario = scenario;
        self.system_prompt = next_prompt;
        if changed {
            self.session.clear_kv_cache();
            self.warm_system_prefix().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn plan_initial_turn(
        &mut self,
        user_utterance: &str,
    ) -> std::result::Result<InitialTurnPlan, String> {
        let prompt = format_gemma4_initial_prompt_with_system(&self.system_prompt, user_utterance);
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let (raw_text, stats) = self
            .session
            .generate(&prompt_tokens, &self.initial_sampling)
            .map_err(|e| e.to_string())?;

        let (mut route, clean_body) = parse_leading_route_tag(&raw_text, self.scenario.routing_mode);
        let mut clauses = split_into_spoken_clauses(clean_body);
        if self.scenario.routing_mode == RoutingMode::Auto
            && route == TurnRouteMode::Direct
            && clauses.iter().any(|c| is_local_epistemic_refusal(c))
        {
            route = TurnRouteMode::Hold;
            clauses = vec!["Just a sec, let me look that up.".to_string()];
        }
        match route {
            TurnRouteMode::SilentHold => {
                clauses.clear();
            }
            TurnRouteMode::Hold => {
                if let Some(pos) = clauses
                    .iter()
                    .position(|c| c.trim_end().ends_with(['.', '!', '?']))
                {
                    clauses.truncate(pos + 1);
                } else {
                    clauses.truncate(1);
                }
            }
            TurnRouteMode::Direct => {
                let mut sent_count = 0usize;
                let mut keep = clauses.len();
                for (i, c) in clauses.iter().enumerate() {
                    if c.trim_end().ends_with(['.', '!', '?']) {
                        sent_count += 1;
                        if sent_count >= 2 {
                            keep = i + 1;
                            break;
                        }
                    }
                }
                clauses.truncate(keep.min(4));
            }
        }
        if clauses.is_empty() && route != TurnRouteMode::SilentHold {
            clauses.push("Just a sec, let me look that up.".to_string());
        }

        info!(
            route = ?route,
            prompt_tokens = stats.prompt_tokens,
            reused_prefix = stats.reused_prefix_tokens,
            gen_tokens = stats.generated_tokens,
            ttft_ms = format!("{:.1}", stats.ttft_ms),
            total_ms = format!("{:.1}", stats.total_ms),
            "Gemma 4 E2B initial turn plan complete"
        );
        self.last_initial_stats = Some(stats);
        Ok(InitialTurnPlan { route, clauses })
    }

    fn plan_initial_clauses(
        &mut self,
        user_utterance: &str,
    ) -> std::result::Result<Vec<String>, String> {
        Ok(self.plan_initial_turn(user_utterance)?.clauses)
    }

    fn plan_revised_continuation(
        &mut self,
        user_utterance: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
    ) -> std::result::Result<Vec<String>, String> {
        let prompt = format_gemma4_revision_prompt_with_system(
            &self.system_prompt,
            user_utterance,
            committed_prefix,
            facts,
            guidance,
        );
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let (raw_text, stats) = self
            .session
            .generate(&prompt_tokens, &self.revision_sampling)
            .map_err(|e| e.to_string())?;

        info!(
            prompt_tokens = stats.prompt_tokens,
            reused_prefix = stats.reused_prefix_tokens,
            gen_tokens = stats.generated_tokens,
            ttft_ms = format!("{:.1}", stats.ttft_ms),
            total_ms = format!("{:.1}", stats.total_ms),
            "Gemma 4 E2B revised continuation complete"
        );
        self.last_revision_stats = Some(stats);

        let deduped = strip_repeated_committed_prefix(&raw_text, committed_prefix);
        let clauses = split_into_spoken_clauses(&deduped);
        if clauses.is_empty() {
            if let Some(first) = facts.first() {
                Ok(vec![format!("I just got the update—{}.", first.text)])
            } else {
                Ok(vec!["I still don't have a confirmed update yet.".to_string()])
            }
        } else {
            Ok(clauses)
        }
    }

    fn plan_initial_turn_streaming(
        &mut self,
        user_utterance: &str,
        on_clause: &mut dyn FnMut(
            TurnRouteMode,
            usize,
            &str,
        ) -> std::result::Result<bool, String>,
    ) -> std::result::Result<InitialTurnPlan, String> {
        let prompt = format_gemma4_initial_prompt_with_system(&self.system_prompt, user_utterance);
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let sampling = self.initial_sampling.clone();
        let routing_mode = self.scenario.routing_mode;
        let mut route_decided: Option<TurnRouteMode> = None;
        let mut tag_acc = String::new();
        let mut splitter = IncrementalClauseSplitter::new();
        let mut clauses = Vec::new();
        let mut sentence_count = 0usize;
        let mut aborted = false;
        let mut cb_err: Option<String> = None;

        let (_raw_text, stats) = self
            .session
            .generate_streaming(&prompt_tokens, &sampling, |delta| {
                let effective_delta = if let Some(_r) = route_decided {
                    delta.to_owned()
                } else {
                    tag_acc.push_str(delta);
                    let trimmed = tag_acc.trim_start();
                    if trimmed.is_empty() {
                        return Ok(true);
                    }
                    if trimmed.starts_with('[') {
                        if let Some(_close_idx) = trimmed.find(']') {
                            let (r, rest) = parse_leading_route_tag(trimmed, routing_mode);
                            route_decided = Some(r);
                            let out = rest.to_owned();
                            tag_acc.clear();
                            out
                        } else if trimmed.len() < 18 {
                            return Ok(true);
                        } else {
                            let (r, rest) = parse_leading_route_tag(trimmed, routing_mode);
                            route_decided = Some(r);
                            let out = rest.to_owned();
                            tag_acc.clear();
                            out
                        }
                    } else {
                        let (r, rest) = parse_leading_route_tag(trimmed, routing_mode);
                        route_decided = Some(r);
                        let out = rest.to_owned();
                        tag_acc.clear();
                        out
                    }
                };

                let route = route_decided.unwrap_or(match routing_mode {
                    RoutingMode::LocalOnly => TurnRouteMode::Direct,
                    RoutingMode::Auto | RoutingMode::AlwaysHold => TurnRouteMode::Hold,
                });
                if route == TurnRouteMode::SilentHold {
                    aborted = true;
                    return Ok(false);
                }

                for clause in splitter.push_delta(&effective_delta) {
                    let idx = clauses.len();
                    if idx == 0
                        && routing_mode == RoutingMode::Auto
                        && route == TurnRouteMode::Direct
                        && is_local_epistemic_refusal(&clause)
                    {
                        route_decided = Some(TurnRouteMode::Hold);
                        let hold_clause = "Just a sec, let me look that up.".to_string();
                        clauses.push(hold_clause.clone());
                        match on_clause(TurnRouteMode::Hold, 0, &hold_clause) {
                            Ok(_) => {}
                            Err(e) => cb_err = Some(e),
                        }
                        aborted = true;
                        return Ok(false);
                    }
                    clauses.push(clause.clone());
                    if clause.trim_end().ends_with(['.', '!', '?']) {
                        sentence_count += 1;
                    }
                    match on_clause(route, idx, &clause) {
                        Ok(true) => {
                            let stop_now = match route {
                                TurnRouteMode::SilentHold => true,
                                TurnRouteMode::Hold => sentence_count >= 1,
                                TurnRouteMode::Direct => sentence_count >= 2 || clauses.len() >= 4,
                            };
                            if stop_now {
                                aborted = true;
                                return Ok(false);
                            }
                        }
                        Ok(false) => {
                            aborted = true;
                            return Ok(false);
                        }
                        Err(e) => {
                            cb_err = Some(e);
                            aborted = true;
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            })
            .map_err(|e| e.to_string())?;

        if let Some(e) = cb_err {
            return Err(e);
        }

        let final_route = route_decided.unwrap_or_else(|| {
            let (r, rest) = parse_leading_route_tag(&tag_acc, routing_mode);
            for clause in splitter.push_delta(rest) {
                clauses.push(clause);
            }
            r
        });

        if !aborted && let Some(tail) = splitter.finish() {
            let idx = clauses.len();
            clauses.push(tail.clone());
            let _ = on_clause(final_route, idx, &tail)?;
        }

        if clauses.is_empty() && !aborted && final_route != TurnRouteMode::SilentHold {
            let fallback = "Just a sec, let me look that up.".to_string();
            let _ = on_clause(final_route, 0, &fallback)?;
            clauses.push(fallback);
        }

        info!(
            route = ?final_route,
            prompt_tokens = stats.prompt_tokens,
            reused_prefix = stats.reused_prefix_tokens,
            gen_tokens = stats.generated_tokens,
            ttft_ms = format!("{:.1}", stats.ttft_ms),
            total_ms = format!("{:.1}", stats.total_ms),
            clauses = clauses.len(),
            "Gemma 4 E2B streaming initial turn plan complete"
        );
        self.last_initial_stats = Some(stats);
        Ok(InitialTurnPlan {
            route: final_route,
            clauses,
        })
    }

    fn plan_initial_clauses_streaming(
        &mut self,
        user_utterance: &str,
        on_clause: &mut dyn FnMut(usize, &str) -> std::result::Result<bool, String>,
    ) -> std::result::Result<Vec<String>, String> {
        let plan =
            self.plan_initial_turn_streaming(user_utterance, &mut |_route, idx, clause| {
                on_clause(idx, clause)
            })?;
        Ok(plan.clauses)
    }

    fn plan_revised_continuation_streaming(
        &mut self,
        user_utterance: &str,
        committed_prefix: &str,
        facts: &[InjectedFact],
        guidance: Option<&str>,
        on_clause: &mut dyn FnMut(usize, &str) -> std::result::Result<bool, String>,
    ) -> std::result::Result<Vec<String>, String> {
        let prompt = format_gemma4_revision_prompt_with_system(
            &self.system_prompt,
            user_utterance,
            committed_prefix,
            facts,
            guidance,
        );
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let sampling = self.revision_sampling.clone();
        let comm_trimmed = committed_prefix.trim();
        let mut prefix_guard = (!comm_trimmed.is_empty()).then(String::new);
        let mut splitter = IncrementalClauseSplitter::new();
        let mut clauses = Vec::new();
        let mut aborted = false;
        let mut cb_err: Option<String> = None;

        let (_raw_text, stats) = self
            .session
            .generate_streaming(&prompt_tokens, &sampling, |delta| {
                let effective_delta = if let Some(acc) = prefix_guard.as_mut() {
                    acc.push_str(delta);
                    if acc.trim_start().len() < comm_trimmed.len() + 2 {
                        return Ok(true);
                    }
                    let stripped = strip_repeated_committed_prefix(acc, comm_trimmed);
                    prefix_guard = None;
                    stripped
                } else {
                    delta.to_owned()
                };

                for clause in splitter.push_delta(&effective_delta) {
                    let idx = clauses.len();
                    clauses.push(clause.clone());
                    match on_clause(idx, &clause) {
                        Ok(true) => {}
                        Ok(false) => {
                            aborted = true;
                            return Ok(false);
                        }
                        Err(e) => {
                            cb_err = Some(e);
                            aborted = true;
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            })
            .map_err(|e| e.to_string())?;

        if let Some(e) = cb_err {
            return Err(e);
        }

        if !aborted {
            if let Some(rem) = prefix_guard.take() {
                let stripped = strip_repeated_committed_prefix(&rem, comm_trimmed);
                for clause in splitter.push_delta(&stripped) {
                    let idx = clauses.len();
                    clauses.push(clause.clone());
                    if !on_clause(idx, &clause)? {
                        aborted = true;
                        break;
                    }
                }
            }
            if !aborted && let Some(tail) = splitter.finish() {
                let idx = clauses.len();
                clauses.push(tail.clone());
                let _ = on_clause(idx, &tail)?;
            }
        }

        if clauses.is_empty() && !aborted {
            let fallback = if let Some(first) = facts.first() {
                format!("I just got the update—{}.", first.text)
            } else {
                "I still don't have a confirmed update yet.".to_string()
            };
            let _ = on_clause(0, &fallback)?;
            clauses.push(fallback);
        }

        info!(
            prompt_tokens = stats.prompt_tokens,
            reused_prefix = stats.reused_prefix_tokens,
            gen_tokens = stats.generated_tokens,
            ttft_ms = format!("{:.1}", stats.ttft_ms),
            total_ms = format!("{:.1}", stats.total_ms),
            clauses = clauses.len(),
            "Gemma 4 E2B streaming revised continuation complete"
        );
        self.last_revision_stats = Some(stats);
        Ok(clauses)
    }

    fn plan_speculative_extension(
        &mut self,
        user_utterance: &str,
        spoken_so_far: &str,
        round: u32,
    ) -> std::result::Result<Vec<String>, String> {
        let prompt = format_gemma4_speculative_extension_prompt_with_system(
            &self.system_prompt,
            user_utterance,
            spoken_so_far,
            round,
        );
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let ext_sampling = SamplingConfig {
            max_new_tokens: 44,
            temperature: 0.35,
            repeat_penalty: 1.14,
            repeat_last_n: 64,
        };
        let (raw_text, stats) = self
            .session
            .generate(&prompt_tokens, &ext_sampling)
            .map_err(|e| e.to_string())?;

        info!(
            round,
            reused_prefix = stats.reused_prefix_tokens,
            gen_tokens = stats.generated_tokens,
            total_ms = format!("{:.1}", stats.total_ms),
            "Gemma 4 E2B speculative time-fill extension complete"
        );
        let deduped = strip_repeated_committed_prefix(&raw_text, spoken_so_far);
        let mut clauses = split_into_spoken_clauses(&deduped);
        clauses.truncate(2);
        if clauses.is_empty() {
            Ok(vec![
                "That lookup is still running in the background, bear with me just a moment."
                    .to_string(),
            ])
        } else {
            Ok(clauses)
        }
    }

    fn plan_wind_down_clause(
        &mut self,
        user_utterance: &str,
        spoken_so_far: &str,
    ) -> std::result::Result<Option<String>, String> {
        let prompt = format_gemma4_wind_down_prompt_with_system(
            &self.system_prompt,
            user_utterance,
            spoken_so_far,
        );
        let prompt_tokens = self
            .session
            .model()
            .tokenizer()
            .encode(&prompt, false, true)
            .map_err(|e| e.to_string())?;

        let wd_sampling = SamplingConfig {
            max_new_tokens: 28,
            temperature: 0.0,
            repeat_penalty: 1.12,
            repeat_last_n: 64,
        };
        let (raw_text, _stats) = self
            .session
            .generate(&prompt_tokens, &wd_sampling)
            .map_err(|e| e.to_string())?;

        let deduped = strip_repeated_committed_prefix(&raw_text, spoken_so_far);
        let clauses = split_into_spoken_clauses(&deduped);
        Ok(Some(clauses.into_iter().next().unwrap_or_else(|| {
            "Let me give that just a few more seconds to see if the answer comes back.".to_string()
        })))
    }
}

/// Removes any echoed bracket control tags (e.g. `[SPECULATION_WIND_DOWN]`) and any accidental
/// repetition if the model echoes the already-committed prefix.
fn strip_repeated_committed_prefix(generated: &str, committed_prefix: &str) -> String {
    let mut gen_trimmed = generated.trim();
    while gen_trimmed.starts_with('[')
        && let Some(close_idx) = gen_trimmed.find(']')
    {
        gen_trimmed = gen_trimmed[close_idx + 1..].trim_start();
    }
    let comm_trimmed = committed_prefix.trim();
    if comm_trimmed.is_empty() || gen_trimmed.is_empty() {
        return gen_trimmed.to_owned();
    }
    let gen_lower = gen_trimmed.to_ascii_lowercase();
    let comm_lower = comm_trimmed.to_ascii_lowercase();
    if gen_lower.starts_with(&comm_lower) {
        return gen_trimmed[comm_trimmed.len()..]
            .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ',' | '-' | '—'))
            .to_owned();
    }
    gen_trimmed.to_owned()
}

/// Deterministic stub planner for lightweight unit tests when model artifacts are absent.
#[derive(Debug, Default)]
pub struct StubGemmaPlanner {
    scenario: ScenarioConfig,
}

impl DialoguePlanner for StubGemmaPlanner {
    fn set_scenario(&mut self, scenario: ScenarioConfig) -> std::result::Result<(), String> {
        self.scenario = scenario;
        Ok(())
    }

    fn plan_initial_turn(
        &mut self,
        user_utterance: &str,
    ) -> std::result::Result<InitialTurnPlan, String> {
        let lower = user_utterance.to_ascii_lowercase();
        let is_identity = lower.contains("your name") || lower.contains("who are you");
        let route = match self.scenario.routing_mode {
            RoutingMode::AlwaysHold => TurnRouteMode::Hold,
            RoutingMode::LocalOnly => TurnRouteMode::Direct,
            RoutingMode::Auto => {
                if is_identity {
                    TurnRouteMode::Direct
                } else {
                    TurnRouteMode::Hold
                }
            }
        };
        let clauses = match route {
            TurnRouteMode::Direct => vec![format!("I'm {}.", self.scenario.agent_name)],
            TurnRouteMode::Hold => vec!["Just a sec, let me look that up.".to_string()],
            TurnRouteMode::SilentHold => Vec::new(),
        };
        Ok(InitialTurnPlan { route, clauses })
    }

    fn plan_initial_clauses(&mut self, user_utterance: &str) -> std::result::Result<Vec<String>, String> {
        Ok(self.plan_initial_turn(user_utterance)?.clauses)
    }

    fn plan_revised_continuation(
        &mut self,
        _user_utterance: &str,
        _committed_prefix: &str,
        facts: &[InjectedFact],
        _guidance: Option<&str>,
    ) -> std::result::Result<Vec<String>, String> {
        if let Some(first) = facts.first() {
            Ok(vec![format!("okay, I have it—{}.", first.text)])
        } else {
            Ok(vec!["I still don't have a confirmed update yet.".to_string()])
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::path::PathBuf;

    use qv_core::PinnedFact;

    use super::*;

    #[test]
    fn clause_splitter_produces_clean_spoken_clauses() {
        let clauses = split_into_spoken_clauses(
            "Let me check on your order right now. I'm pulling up the live tracking details, so give me just one moment.",
        );
        assert_eq!(clauses.len(), 3);
        assert_eq!(clauses[0], "Let me check on your order right now.");
    }

    #[test]
    fn real_gemma4_e2b_metal_generates_initial_and_revised_speech() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = PathBuf::from(home)
            .join("Library/Caches/quixivoice/models/gemma-4-e2b-it-qat-q4_0/gemma-4-E2B_q4_0-it.gguf");
        if !path.exists() {
            return;
        }

        let mut planner = GemmaDialoguePlanner::from_gguf_path(&path).expect("load Gemma 4 E2B");
        assert!(planner.model().is_zero_copy());

        let utterance = "Hello, when is my order arriving?";
        let initial_plan = planner
            .plan_initial_turn(utterance)
            .expect("plan_initial_turn");
        let initial = initial_plan.clauses;
        let init_stats = planner.last_initial_stats().unwrap().clone();
        println!("Initial route  : {:?}", initial_plan.route);
        println!("Initial clauses: {initial:#?}");
        println!("Initial stats  : {init_stats:?}");
        assert_eq!(initial_plan.route, TurnRouteMode::Hold);
        assert!(!initial.is_empty());

        let committed_first = &initial[0];
        let facts = vec![InjectedFact {
            text: "Order #4821 shipped via UPS and arrives tomorrow by 2 PM".to_string(),
            source: "shipping_mcp".to_string(),
        }];
        let revised = planner
            .plan_revised_continuation(
                utterance,
                committed_first,
                &facts,
                Some("Continue naturally from the first spoken clause."),
            )
            .expect("plan_revised_continuation");
        let rev_stats = planner.last_revision_stats().unwrap().clone();
        println!("Committed clause 0 : {committed_first:?}");
        println!("Revised clauses    : {revised:#?}");
        println!("Revision stats     : {rev_stats:?}");

        assert!(!revised.is_empty());
        assert!(
            rev_stats.reused_prefix_tokens > 40,
            "expected KV prefix reuse across system + user prompt, got {}",
            rev_stats.reused_prefix_tokens
        );
        let joined_lower = revised.join(" ").to_ascii_lowercase();
        assert!(
            joined_lower.contains("tomorrow") || joined_lower.contains("2 pm") || joined_lower.contains("ups"),
            "expected revised speech to incorporate injected MCP fact, got: {revised:?}"
        );

        // Verify incremental clause streaming emits Clause #0 well under 250 ms!
        let t_stream = std::time::Instant::now();
        let mut first_clause_ms: Option<f64> = None;
        let streamed_plan = planner
            .plan_initial_turn_streaming(
                "Hello, could you check if flight forty two is on time?",
                &mut |route, idx, clause| {
                    let elapsed = t_stream.elapsed().as_secs_f64() * 1000.0;
                    if idx == 0 {
                        first_clause_ms = Some(elapsed);
                    }
                    println!("Streamed [{route:?}] clause #{idx} @ {elapsed:.1} ms: {clause:?}");
                    Ok(true)
                },
            )
            .expect("plan_initial_turn_streaming");
        assert_eq!(streamed_plan.route, TurnRouteMode::Hold);
        assert!(!streamed_plan.clauses.is_empty());
        let fc_ms = first_clause_ms.expect("received first clause");
        println!("Gemma 4 E2B Clause #0 streaming latency: {fc_ms:.1} ms");
        assert!(
            fc_ms < 250.0,
            "expected Clause #0 in < 250 ms, got {fc_ms:.1} ms"
        );
    }

    #[test]
    fn real_gemma4_e2b_routes_direct_vs_hold_from_scenario() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = PathBuf::from(home)
            .join("Library/Caches/quixivoice/models/gemma-4-e2b-it-qat-q4_0/gemma-4-E2B_q4_0-it.gguf");
        if !path.exists() {
            return;
        }

        let mut planner = GemmaDialoguePlanner::from_gguf_path(&path).expect("load Gemma 4 E2B");
        planner
            .set_scenario(ScenarioConfig {
                agent_name: "Atlas".to_string(),
                purpose: Some("A real-time voice copilot for software engineering and live lookups".to_string()),
                capabilities: vec![
                    "Look up live weather and travel info".to_string(),
                    "Inspect codebases and run tests".to_string(),
                ],
                limitations: vec!["Cannot place paid orders without confirmation".to_string()],
                tone: Some("Warm, crisp, and concise".to_string()),
                routing_mode: RoutingMode::Auto,
                greeting: None,
                pinned_facts: vec![
                    PinnedFact {
                        key: "Active Workspace".to_string(),
                        value: "QuixiVoice pure-Rust voice engine on Apple Metal".to_string(),
                    },
                    PinnedFact {
                        key: "Ports".to_string(),
                        value: "Browser WebRTC UI on port 17880 and Streamable HTTP MCP on port 17887".to_string(),
                    },
                    PinnedFact {
                        key: "Neural Models".to_string(),
                        value: "Silero VAD v5, Nemotron 0.6B ASR, Gemma 4 E2B Q4_0, and Ming 3.0 TTS 0.5B".to_string(),
                    },
                    PinnedFact {
                        key: "Voice Reference".to_string(),
                        value: "Zero-shot CAM++ cloning from LAION 6K diverse reference voices cbx WAV".to_string(),
                    },
                ],
                ..ScenarioConfig::default()
            })
            .expect("set_scenario");

        // 1. Identity question -> DIRECT, mentions "Atlas", no leaked bracket tags!
        let p_name = planner
            .plan_initial_turn_streaming("What's your name?", &mut |r, i, c| {
                println!("[name] {r:?} #{i}: {c:?}");
                Ok(true)
            })
            .expect("name turn");
        assert_eq!(p_name.route, TurnRouteMode::Direct);
        let name_joined = p_name.clauses.join(" ");
        assert!(
            name_joined.to_ascii_lowercase().contains("atlas"),
            "expected Atlas in direct answer, got {name_joined:?}"
        );
        assert!(!name_joined.contains("[DIRECT]") && !name_joined.contains("[HOLD]"));

        // 2. Capability question -> DIRECT
        let p_cap = planner
            .plan_initial_turn_streaming("What can you help me with?", &mut |r, i, c| {
                println!("[caps] {r:?} #{i}: {c:?}");
                Ok(true)
            })
            .expect("caps turn");
        assert_eq!(p_cap.route, TurnRouteMode::Direct);

        // 3. Pinned fact question -> DIRECT
        let p_pin = planner
            .plan_initial_turn_streaming("What workspace are we working in?", &mut |r, i, c| {
                println!("[pin] {r:?} #{i}: {c:?}");
                Ok(true)
            })
            .expect("pinned turn");
        assert_eq!(p_pin.route, TurnRouteMode::Direct);
        assert!(
            p_pin.clauses.join(" ").to_ascii_lowercase().contains("quixivoice"),
            "expected QuixiVoice in pinned answer, got {:?}",
            p_pin.clauses
        );

        // 4. Live lookup question -> HOLD (single brief hold sentence!)
        let p_weather = planner
            .plan_initial_turn_streaming("What's the weather in Charlotte?", &mut |r, i, c| {
                println!("[weather] {r:?} #{i}: {c:?}");
                Ok(true)
            })
            .expect("weather turn");
        assert_eq!(p_weather.route, TurnRouteMode::Hold);
        let weather_joined = p_weather.clauses.join(" ");
        assert!(
            !weather_joined.contains("[HOLD]") && !weather_joined.contains("degrees"),
            "expected clean hold sentence without fabricated weather, got {weather_joined:?}"
        );

        // 5. Cultural / encyclopedic question ("Pancake Robot by Perry Griff") -> HOLD (never "I don't know"!)
        let p_song = planner
            .plan_initial_turn_streaming(
                "Tell me about the song Pancake robot by Perry Griff",
                &mut |r, i, c| {
                    println!("[song] {r:?} #{i}: {c:?}");
                    Ok(true)
                },
            )
            .expect("song turn");
        assert_eq!(p_song.route, TurnRouteMode::Hold);
        let song_joined = p_song.clauses.join(" ");
        assert!(
            !is_local_epistemic_refusal(&song_joined),
            "must never claim ignorance instead of holding for MCP, got {song_joined:?}"
        );
    }
}
